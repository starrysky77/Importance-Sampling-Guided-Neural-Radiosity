import sys
from typing import Any


import tinycudann as tcnn

import drjit as dr
import mitsuba as mi
import torch
import torch.nn as nn


from nerad.mitsuba_wrapper import MitsubaWrapper, wrapper_registry
from nerad.model.tcnn_embedding import TcnnEmbedding
from nerad.model.multires_grid import MutliResGrid
from nerad.utils.mitsuba_utils import vec_to_tens_safe
from math import pi as PI
from math import exp

import os
import time
from pathlib import Path
from functools import partial

m_2PI = 2 * PI
m_4PI = 4 * PI
m_inv_4PI = 1 / m_4PI
m_inv_2PI = 1 / m_2PI

def print_grad(grad):
    print(f"Gradient: {grad}")
    print("grad shape", grad.shape)
    print(f"Gradient arrange: min:{torch.min(grad)}, max:{torch.max(grad)}")

def print_grad_with_params(grad, name):
    # print(f"Gradient: {grad}")
    print("grad shape", grad.shape)
    print(f"Gradient arrange: min:{torch.min(grad)}, max:{torch.max(grad)}")
    print("Scale factor:", name)
    # return grad # 比如可以在此修改梯度?通过钩子修改梯度

def create_embedding_guiding(config):
    if config['otype'] == 'SparseGrid':
        embedding = MutliResGrid(**config)
    # elif config['otype'] == 'DenseGrid':
    #     embedding = MutliResGrid(**config)
    else:
        embedding = TcnnEmbedding(config)
    return embedding

def embed_guiding(input_, embedding):
    embed_type = embedding.embedding_type
    net_in = None
    match embed_type:
        case "identity":
            net_in = input_
        case "SparseGrid":
            net_in = torch.cat([input_, embedding(input_)], dim=-1)
        case "DenseGrid":
            net_in = torch.cat([input_, embedding(input_)], dim=-1)
        case "HashGrid":
            net_in = torch.cat([input_, embedding(input_)], dim=-1)
        case "Grid":
            net_in = torch.cat([input_, embedding((input_-0.5))], dim=-1)
        case "Frequency":
            net_in = embedding(2*input_-1)
        case "SphericalHarmonics":
            net_in = embedding(input_)
        case _:
            raise Exception("Unhandled embedding")
    return net_in

def sdwo(dir):
    return dir*2-1

def wrapdir(sdwo):
    return (sdwo+1)/2

# 用于[batchsize, 8, 2]
def sphericalToCartesian_multivMF(vec2_tensor):
    # print("vec2_tensor shape", vec2_tensor.shape)
    theta = vec2_tensor[:, :, 0] * PI
    phi = vec2_tensor[:, :, 1] * m_2PI
    # print("theta shape", theta.shape)
    # print("phi shape", phi.shape)
    # 计算x, y, z
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)

    # 沿第二维度堆叠，输出形状为(N, 3)
    output = torch.stack([x, y, z], dim=-1)
    return output

def sphericalToCartesian(vec2_tensor):
    theta = vec2_tensor[:, 0] * PI
    phi = vec2_tensor[:, 1] * 2 * PI

    # 计算x, y, z
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)

    # 沿第二维度堆叠，输出形状为(N, 3)
    output = torch.stack([x, y, z], dim=1)
    return output

def sphericalToCartesian_m(vec2_tensor, m):
    theta = vec2_tensor[:, :, 0] * PI
    phi = vec2_tensor[:, :, 1] * 2 * PI

    # 计算x, y, z
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)

    # 沿第二维度堆叠，输出形状为(N, 3)
    output = torch.stack([x, y, z], dim=-1)
    return output

def cartesianToSphericalNormalized(vec3_tensor):
    # 计算theta
    vec3normal = torch.nn.functional.normalize(vec3_tensor, dim=-1)
    z = vec3normal[..., 2]
    y = vec3normal[..., 1]
    x = vec3normal[..., 0]

    eps = 1e-6
    safe_z = torch.clamp(z, -1.0, 1.0)
    # 计算phi
    theta = torch.acos(safe_z)
    atan = torch.atan2(vec3normal[..., 1], vec3normal[..., 0])
    phi = torch.where(atan<0, atan + m_2PI, atan)
    # phi = atan
    # 归一化
    theta /= PI
    phi /= 2 * PI
    # 沿第二维度堆叠，输出形状为(N, 2)
    output = torch.stack([theta, phi], dim=-1)
    return output

VMF_DIFFUSE_LOBE = 2.18853
coskappanorm = VMF_DIFFUSE_LOBE * m_inv_2PI / (1 - exp(-2 * VMF_DIFFUSE_LOBE))
def kappanorm(kappa):
    return torch.where(kappa<0.001, m_inv_4PI, kappa * m_inv_2PI / (1 - torch.exp(-2 * kappa)))
def dkappanorm(kappa):
    eminus2kappa = torch.exp(-2 * kappa)
    kappa_large_1 = (1-eminus2kappa-2* kappa * eminus2kappa)/((1-eminus2kappa)**2) * m_inv_2PI
    kappa_less_1 = (0.5 + kappa / 3.0 - 2.0/45.0 * kappa**3 + 2.0/315.0 * kappa**5) * m_inv_2PI
    return torch.where(kappa>0.5, kappa_large_1, kappa_less_1)


boolApplyCosLobe = True
#这里的labd就是vmf的lambda
def applyCosLobe(labd, kappa, mu, normal, wi):
    # if not boolApplyCosLobe:
    #     return labd, kappa, mu

    normal3 = sphericalToCartesian(normal).detach()

    wi_detach = wi.detach()
    dot_wi_mu3 = torch.sum(wi_detach * normal3, dim=-1)
    nfaceforward = torch.where(dot_wi_mu3.unsqueeze(-1)>0, normal3, -normal3)

    coslabd = 1
    coskappa = VMF_DIFFUSE_LOBE

    mu3 = sphericalToCartesian_multivMF(mu)

    tmp_mu = mu3 * kappa.unsqueeze(-1) + coskappa * nfaceforward.unsqueeze(1)

    tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)

    new_mu3 = torch.where(tmp_kappa > 0.001, tmp_mu/tmp_kappa, mu3)

    new_kappa = torch.where(tmp_kappa > 0.001, tmp_kappa, 0).squeeze(-1)

    new_mu = cartesianToSphericalNormalized(new_mu3)
    e = torch.exp(kappa * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * nfaceforward.unsqueeze(1),dim=-1) - 1))
    s = kappanorm(kappa) * coskappanorm / kappanorm(new_kappa) * e
    tmp_labd = s * labd * coslabd
    sum_weight = torch.sum(tmp_labd, dim=-1)

    new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
    new_labd = tmp_labd / new_labd_weight_total.unsqueeze(-1)

    return new_labd, new_kappa, new_mu

def applyCosLobe_params(labd, kappa, mu, normal, wi):
    # if not boolApplyCosLobe:
    #     return labd, kappa, mu

    normal3 = sphericalToCartesian(normal).detach()

    wi_detach = wi.detach()
    dot_wi_mu3 = torch.sum(wi_detach * normal3, dim=-1)
    nfaceforward = torch.where(dot_wi_mu3.unsqueeze(-1)>0, normal3, -normal3)

    coslabd = 1
    coskappa = VMF_DIFFUSE_LOBE
    #normal vec3
    mu3 = sphericalToCartesian_multivMF(mu)

    tmp_mu = mu3 * kappa.unsqueeze(-1) + coskappa * nfaceforward.unsqueeze(1)

    tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)

    new_mu3 = torch.where(tmp_kappa > 0.001, tmp_mu/tmp_kappa, mu3)

    new_kappa = torch.where(tmp_kappa > 0.001, tmp_kappa, 0).squeeze(-1)

    new_mu = cartesianToSphericalNormalized(new_mu3)

    e = torch.exp(kappa * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * nfaceforward.unsqueeze(1),dim=-1) - 1))

    s = kappanorm(kappa) * coskappanorm / kappanorm(new_kappa) * e

    new_labd = s * labd * coslabd

    return new_labd, new_kappa, new_mu


#labd是weight
def vMFs(wi, labd, kappa, mu):
    mu3 = sphericalToCartesian_multivMF(mu)  # shape: (..., 3)

    wi_expanded = wi.unsqueeze(1)
    dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)
    vMF = kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1)
    sumvMF = torch.where(kappa>0.00001, vMF, m_inv_4PI)
    result = torch.sum(labd * sumvMF, dim=-1)

    return result

def vMF_component(wi, labd, kappa, mu):
    mu3 = sphericalToCartesian_multivMF(mu)  # shape: (..., 3)

    wi_expanded = wi.unsqueeze(1)
    dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)
    vMF = kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1)
    sumvMF = torch.where(kappa>0.00001, vMF, m_inv_4PI)
    result = labd * sumvMF
    return result

#手系问题
def get_perpendicular(u):
    # 绝对值判断
    a = torch.abs(u)

    # 通过比较找到最小分量的索引
    uyx = (a[..., 0] < a[..., 1]).int()
    uzx = (a[..., 0] < a[..., 2]).int()
    uzy = (a[..., 1] < a[..., 2]).int()

    # 选择最稳定的正交方向
    xm = uyx & uzx
    ym = ((1 ^ xm) & uzy).int()
    zm = (1 ^ (xm | ym)).int()  # 等价于 1 ^ (xm & ym)

    # 确保 xm, ym, zm 是浮点数
    xm = xm.float()
    ym = ym.float()
    zm = zm.float()
    # xm = xm.half()
    # ym = ym.half()
    # zm = zm.half()
    # 构造并归一化正交向量
    v = -nn.functional.normalize(torch.linalg.cross(u, torch.stack([xm, ym, zm], dim=-1)), dim=-1)
    return v

class Frame:
    def __init__(self, n: torch.Tensor):
        self.N = torch.nn.functional.normalize(n, dim=-1)                # 法向量归一化
        self.T = get_perpendicular(self.N)             # 获取与 N 正交的单位向量
        self.B = -torch.nn.functional.normalize(torch.linalg.cross(self.N, self.T), dim=-1)  # 第三个正交向量
        # self.B = torch.nn.functional.normalize(torch.cross(self.N, self.T), dim=-1)  # 第三个正交向量

def samplevMFnormal(kappa, uv):
    # print("kappa ", kappa)
    uniform_sampling = (kappa < 1e-5)
    theta_uniform = m_2PI * uv[..., 0]
    phi_uniform = torch.acos(2 * uv[..., 1] - 1)
    sin_phi_uniform = torch.sin(phi_uniform)
    uniform_result = torch.stack([sin_phi_uniform * torch.cos(theta_uniform),
                                sin_phi_uniform * torch.sin(theta_uniform),
                                torch.cos(phi_uniform)], dim=-1)

    # vMF 分布的核心计算
    cosTheta_vmf = 1 + torch.log1p(-uv[..., 0] + torch.exp(-2 * kappa) * uv[..., 0]) / kappa
    sinTheta_vmf = torch.sqrt(torch.clamp(1 - cosTheta_vmf**2, min=0.0))
    phi_vmf = m_2PI * uv[..., 1]
    sinPhi_vmf = torch.sin(phi_vmf)
    cosPhi_vmf = torch.cos(phi_vmf)
    vmf_result = torch.stack([cosPhi_vmf * sinTheta_vmf,
                            sinPhi_vmf * sinTheta_vmf,
                            cosTheta_vmf], dim=-1)

    result = torch.where(uniform_sampling.unsqueeze(-1), uniform_result, vmf_result)
    return result

def samplevMFframe(kappa, mu, uv):
    wi = samplevMFnormal(kappa, uv)

    mu_cartesian = sphericalToCartesian(mu)
    frame = Frame(mu_cartesian)
    wi_transformed = (
        frame.T * wi[..., 0:1] +
        frame.B * wi[..., 1:2] +
        frame.N * wi[..., 2:3]
    )
    return wi_transformed

def samplevMFframe_m(kappa, mu, uv, m):
    wi = samplevMFnormal(kappa, uv)
    mu_cartesian = sphericalToCartesian_m(mu,m)

    frame = Frame(mu_cartesian)
    wi_transformed = (
        frame.T * wi[..., 0:1] +
        frame.B * wi[..., 1:2] +
        frame.N * wi[..., 2:3]
    )
    return wi_transformed

def samplewVMFs(labd, kappa, mu, vMFnum, u,uv):
        vMFrnd = u

        cumsum_labd = torch.cumsum(labd, dim=-1)
        selected_idx_unsafe = torch.sum(vMFrnd> cumsum_labd, dim=-1)
        selected_idx = torch.remainder(selected_idx_unsafe, 8)

        selected_kappa = torch.gather(kappa, 1, selected_idx.unsqueeze(-1)).squeeze(-1)
        selected_mu = torch.gather(mu, 1, selected_idx.unsqueeze(1).unsqueeze(2).expand(-1, -1, 2)).squeeze(1)
        sampled_wi = samplevMFframe(selected_kappa, selected_mu, uv)
        pdf = vMFs(sampled_wi, labd, kappa, mu)
        return torch.cat([sampled_wi, pdf.unsqueeze(-1)], dim=-1)

def vMFs_m(wi, labd, kappa, mu):

    mu3 = sphericalToCartesian_multivMF(mu)  # shape: (..., 3)

    wi_expanded = wi.unsqueeze(2)
    mu3 = mu3.unsqueeze(1)
    labd = labd.unsqueeze(1)
    kappa = kappa.unsqueeze(1)
    dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)
    vMF = kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1)
    sumvMF = torch.where(kappa>0.00001, vMF, m_inv_4PI)
    result = torch.sum(labd * sumvMF, dim=-1)

    return result

def samplewVMFs_m(labd, kappa, mu, vMFnum, u,uv):
        vMFrnd = u

        mu = mu.unsqueeze(1)
        labd = labd.unsqueeze(1)
        kappa = kappa.unsqueeze(1)

        cumsum_labd = torch.cumsum(labd, dim=-1)

        selected_idx_unsafe = torch.sum(vMFrnd> cumsum_labd, dim=-1)

        selected_idx = torch.remainder(selected_idx_unsafe, 8)

        selected_kappa = torch.gather(kappa.squeeze(1), 1, selected_idx).squeeze(-1)

        selected_mu = torch.gather(mu.squeeze(1), 1, selected_idx.unsqueeze(2).expand(-1, -1, 2)).squeeze(2)

        sampled_wi = samplevMFframe_m(selected_kappa, selected_mu, uv, u.shape[1])

        mu.squeeze(2)

        pdf = vMFs_m(sampled_wi, labd.squeeze(1), kappa.squeeze(1), mu.squeeze(1))

        return torch.cat([sampled_wi, pdf.unsqueeze(-1)], dim=-1)

def debugsampleVMFs(labd, kappa, mu, vMFnum, u,uv, pts, dirs):
        vMFrnd = u
        cumsum_labd = torch.cumsum(labd, dim=-1)
        selected_idx_unsafe = torch.sum(vMFrnd> cumsum_labd, dim=-1)
        selected_idx = torch.remainder(selected_idx_unsafe, 8)


        selected_kappa = torch.gather(kappa, 1, selected_idx.unsqueeze(-1)).squeeze(-1)
        print("kappa", kappa)
        print("selected_kappa", selected_kappa)
        # print(f"[DEBUG] samplewVMFs selected_kappa min: {torch.min(selected_kappa)}, max: {torch.max(selected_kappa)}")
        # print(f"[DEBUG] samplewVMFs kappa min: {torch.min(kappa)}, max: {torch.max(kappa)}")
        # print(f"selected_kappa[{idx}]", selected_kappa[idx])
        print("seclected_idx shape", selected_idx.shape)
        print("seclected_idx", selected_idx)
        print("mu seclected_idx shape", selected_idx.unsqueeze(-1).repeat(1, 1, 2).shape)
        print("mu seclected_idx", selected_idx.unsqueeze(-1).repeat(1, 1, 2))
        # selected_mu = torch.gather(mu, 1, selected_idx.unsqueeze(-1).repeat(1, 1, 2)).reshape(-1, 2)
        selected_mu = torch.gather(mu, 1, selected_idx.unsqueeze(1).unsqueeze(2).expand(-1, -1, 2)).squeeze(1)
        # selected_mu = torch.gather(mu, 1, selected_idx.unsqueeze(-1)).squeeze(-1)
        print("mu shape", mu.shape)
        # print("selected_kappa", selected_kappa)
        print("mu", mu)
        print("selected_mu shape", selected_mu.shape)
        print("selected_mu", selected_mu)

        sampled_wi = samplevMFframe(selected_kappa, selected_mu, uv)

        pdf = vMFs(sampled_wi, labd, kappa, mu)
        out_root = Path(os.getcwd())/"plyvMF"
        select_position = pts.cpu()
        outply = partial(out_property_ply, out_root, select_position.numpy())
        select_normal = sphericalToCartesian(selected_mu).cpu()
        select_wo = sdwo(dirs).cpu()
        select_wi = sampled_wi.detach().cpu()
        print(f"Position shape: {pts.shape}, pdf shape: {pdf.shape}")
        outply("normal", ((select_normal + 1) * 0.5).numpy(), select_normal.numpy())
        outply("wo", ((select_wo + 1) * 0.5).numpy(), select_wo.numpy())
        outply("wi", ((select_wi + 1) * 0.5).numpy(), select_wi.numpy())
        print(f"pdf repeat shape: {pdf.unsqueeze(-1).repeat(1,3).shape}")
        outply("pdf", (pdf.unsqueeze(-1).repeat(1,3).cpu().numpy()))
        print("mu shape", mu.shape)
        for i in range(8):
            select_mu_i = sphericalToCartesian(mu[:, i, :]).cpu()
            outply(f"normal_{i}", ((select_mu_i + 1) * 0.5).numpy(), select_mu_i.numpy())

        print(f"Position shape: {pts.shape}, roughness shape: {pdf.shape}")




        return torch.cat([sampled_wi, pdf.unsqueeze(-1)], dim=-1)


class KLDivWithManualGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wi, labd, kappa, mu):


        labd_acti = torch.exp(labd)
        kappa_acti = torch.exp(kappa)
        mu_acti = torch.sigmoid(mu)
        ctx.save_for_backward(wi, labd,labd_acti, kappa, kappa_acti, mu, mu_acti)
        # ctx.save_for_backward(wi, labd_acti, kappa_acti, mu_acti)
        # print("3")
        sum_weight = torch.sum(labd_acti , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_acti = labd_acti / new_labd_weight_total.unsqueeze(-1)
        result = vMFs(wi, weight_acti, kappa_acti, mu_acti)
        return result

    @staticmethod
    def backward(ctx, gradoutput):
        wi, labd_ori,labd, kappa_ori, kappa, mu_ori, mu = ctx.saved_tensors
        theta  = mu[..., 0] * PI
        phi = mu[..., 1] * m_2PI
        total_weight = torch.sum(labd, dim=-1).unsqueeze(-1)
        weight = labd / total_weight
        wx = wi[..., 0].unsqueeze(-1)
        wy = wi[..., 1].unsqueeze(-1)
        wz = wi[..., 2].unsqueeze(-1)
        sintheta = torch.sin(theta)
        costheta = torch.cos(theta)
        sinphi = torch.sin(phi)
        cosphi = torch.cos(phi)

        mu3 = sphericalToCartesian_multivMF(mu)  # shape: (..., 3)
        wi_expanded = wi.unsqueeze(1)
        dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)

        vMF = torch.where(kappa > 0.00001, kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1), m_inv_4PI)


        dF_dlabd = vMF/total_weight - torch.sum(weight * vMF, dim=-1).unsqueeze(-1) / total_weight

        kappa_less_1 = 0.000926 + -0.344883 * kappa + 0.030147 * (kappa**2)
        kappa_greater_1 = 1.0 / kappa - (1 + torch.exp(-2 * kappa)) / (1 - torch.exp(-2 * kappa))

        inv_kappa_minus_inv_tanh_kappa = torch.where(kappa <1, kappa_less_1, kappa_greater_1)

        dF_dkappa = weight * vMF * (wx * cosphi * sintheta + wy * sinphi * sintheta + wz * costheta + inv_kappa_minus_inv_tanh_kappa)

        dF_dtheta = weight * vMF * kappa * (costheta * (wx * cosphi + wy * sinphi) - wz * sintheta) * PI
        dF_dphi = weight * vMF * kappa * (wy * cosphi - wx * sinphi) * sintheta * m_2PI

        dL_dlabd = dF_dlabd
        dL_dkappa = dF_dkappa
        dL_dmu = torch.cat([dF_dtheta.unsqueeze(-1), dF_dphi.unsqueeze(-1)],dim=-1)

        gradoutput_unsqueezed = gradoutput.unsqueeze(-1)
        dlabd_dnn = torch.exp(torch.clamp(labd_ori,min=-10,max=10))
        dkappa_dnn = torch.exp(torch.clamp(kappa_ori,min=-10,max=10))
        mu_sigmoid = torch.sigmoid(mu_ori)
        dmu_dnn = mu_sigmoid * (1 - mu_sigmoid)
        return wi * 0, gradoutput_unsqueezed * dL_dlabd * dlabd_dnn, gradoutput_unsqueezed * dL_dkappa * dkappa_dnn, gradoutput_unsqueezed.unsqueeze(-1) * dL_dmu * dmu_dnn

# RHSnumber = 32
class KLDivWithManualGrad_m(torch.autograd.Function):

    @staticmethod
    def forward(ctx, wi, labd, kappa, mu, m):


        labd_acti = torch.exp(labd)
        kappa_acti = torch.exp(kappa)
        mu_acti = torch.sigmoid(mu)
        ctx.save_for_backward(wi, labd,labd_acti, kappa, kappa_acti, mu, mu_acti)
        ctx.m = m
        sum_weight = torch.sum(labd_acti , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_acti = labd_acti / new_labd_weight_total.unsqueeze(-1)
        result = vMFs_m(wi, weight_acti, kappa_acti, mu_acti)
        return result

    @staticmethod
    def backward(ctx, gradoutput):
        wi, labd_ori,labd, kappa_ori, kappa, mu_ori, mu= ctx.saved_tensors
        m = ctx.m
        wi_expanded = wi.unsqueeze(2)
        labd = labd.unsqueeze(1)
        kappa = kappa.unsqueeze(1)
        theta  = mu.unsqueeze(1)[..., 0] * PI
        phi = mu.unsqueeze(1)[..., 1] * m_2PI

        total_weight = torch.sum(labd, dim=-1).unsqueeze(-1)
        weight = labd / total_weight

        wx = wi_expanded[..., 0]

        wy = wi_expanded[..., 1]

        wz = wi_expanded[..., 2]

        sintheta = torch.sin(theta)

        costheta = torch.cos(theta)
        sinphi = torch.sin(phi)
        cosphi = torch.cos(phi)


        mu3 = sphericalToCartesian_multivMF(mu)
        mu3 = mu3.unsqueeze(1)


        dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)

        vMF = torch.where(kappa > 0.00001, kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1), m_inv_4PI)

        dF_dlabd = vMF/total_weight - torch.sum(weight * vMF, dim=-1).unsqueeze(-1) / total_weight

        kappa_less_1 = 0.000926 + -0.344883 * kappa + 0.030147 * (kappa**2)
        kappa_greater_1 = 1.0 / kappa - (1 + torch.exp(-2 * kappa)) / (1 - torch.exp(-2 * kappa))

        inv_kappa_minus_inv_tanh_kappa = torch.where(kappa <1, kappa_less_1, kappa_greater_1)

        dF_dkappa = weight * vMF * (wx * cosphi * sintheta + wy * sinphi * sintheta + wz * costheta + inv_kappa_minus_inv_tanh_kappa)

        dF_dtheta = weight * vMF * kappa * (costheta * (wx * cosphi + wy * sinphi) - wz * sintheta) * PI
        dF_dphi = weight * vMF * kappa * (wy * cosphi - wx * sinphi) * sintheta * m_2PI

        dL_dlabd = dF_dlabd
        dL_dkappa = dF_dkappa
        dL_dmu = torch.cat([dF_dtheta.unsqueeze(-1), dF_dphi.unsqueeze(-1)],dim=-1)

        gradoutput_unsqueezed = gradoutput.unsqueeze(-1)
        dlabd_dnn = torch.exp(torch.clamp(labd_ori,min=-10,max=15)).unsqueeze(1)
        dkappa_dnn = torch.exp(torch.clamp(kappa_ori,min=-10,max=15)).unsqueeze(1)
        mu_sigmoid = torch.sigmoid(mu_ori).unsqueeze(1)
        dmu_dnn = mu_sigmoid * (1 - mu_sigmoid)
        grad_labd_m = gradoutput_unsqueezed * dL_dlabd * dlabd_dnn
        grad_kappa_m = gradoutput_unsqueezed * dL_dkappa * dkappa_dnn
        grad_mu_m = gradoutput_unsqueezed.unsqueeze(-1) * dL_dmu * dmu_dnn
        sum_grad_labd = torch.mean(grad_labd_m, dim=1)
        sum_grad_kappa = torch.mean(grad_kappa_m, dim=1)
        sum_grad_mu = torch.mean(grad_mu_m, dim=1)

        return wi * 0, sum_grad_labd, sum_grad_kappa, sum_grad_mu, None

class ApplyCosLobeGrad_m(torch.autograd.Function):
    @staticmethod
    def forward(ctx, labd, kappa, mu, normal3):

        labd_acti = torch.exp(labd)
        kappa_acti = torch.exp(kappa)
        mu_acti = torch.sigmoid(mu)
        # ctx.save_for_backward(labd,labd_acti, kappa, kappa_acti, mu, mu_acti, normal3, s * coslabd)
        nfaceforward = normal3
        coslabd = 1
        coskappa = VMF_DIFFUSE_LOBE
        #normal vec3
        mu3 = sphericalToCartesian_multivMF(mu_acti)

        tmp_mu = mu3 * kappa_acti.unsqueeze(-1) + coskappa * nfaceforward.unsqueeze(1)

        tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)

        new_mu3 = torch.where(tmp_kappa >= 0.001, tmp_mu/tmp_kappa, mu3)

        new_kappa = torch.where(tmp_kappa >= 0.001, tmp_kappa, 0.0010001).squeeze(-1)

        new_mu = torch.where(tmp_kappa >= 0.001,cartesianToSphericalNormalized(new_mu3), mu_acti)

        e = torch.exp(kappa_acti * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * nfaceforward.unsqueeze(1),dim=-1) - 1))

        s = kappanorm(kappa_acti) * coskappanorm / kappanorm(new_kappa) * e

        new_labd = s * labd_acti * coslabd
        ctx.save_for_backward(labd, labd_acti, kappa, kappa_acti, mu, mu_acti, normal3, s * coslabd)

        return new_labd, new_kappa, new_mu

    @staticmethod
    def backward(ctx, gradlabd, gradkappa, gradmu):
        labd_ori, labd, kappa_ori, kappa, mu_ori, mu, normal3, labd_coeff = ctx.saved_tensors
        print(f"ApplyCosLobeGrad_m labd_coeff min:{torch.min(labd_coeff)} max:{torch.max(labd_coeff)}")
        theta  = mu[..., 0]
        phi = mu[..., 1]

        coslabd = 1
        coskappa = VMF_DIFFUSE_LOBE
        #normal vec3
        mu3 = sphericalToCartesian_multivMF(mu)

        tmp_mu = mu3 * kappa.unsqueeze(-1) + coskappa * normal3.unsqueeze(1)

        tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)

        new_mu3 = torch.where(tmp_kappa >= 0.001, tmp_mu/tmp_kappa, mu3)

        new_kappa = torch.where(tmp_kappa >= 0.001, tmp_kappa, 0.0010001).squeeze(-1)

        new_mu = torch.where(tmp_kappa >= 0.001,cartesianToSphericalNormalized(new_mu3), mu)

        e = torch.exp(kappa * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * normal3.unsqueeze(1),dim=-1) - 1))

        s = kappanorm(kappa) * coskappanorm / kappanorm(new_kappa) * e

        new_mu3x = new_mu3[...,0]#x1
        new_mu3y = new_mu3[...,1]
        new_mu3z = torch.clamp(new_mu3[...,2], -0.99999, 0.99999)
        tmp_kappa3 = tmp_kappa.squeeze(-1) ** 3
        tmp_kappa2 = tmp_kappa.squeeze(-1) ** 2
        sintheta = torch.sin(PI * theta)
        costheta = torch.cos(PI * theta)
        cosphi = torch.cos(m_2PI* phi)
        sinphi = torch.sin(m_2PI* phi)

        x2 = tmp_mu[...,0]**2
        y2 = tmp_mu[...,1]**2
        z2 = tmp_mu[...,2]**2
        xy = tmp_mu[...,0] * tmp_mu[...,1]
        yz = tmp_mu[...,1] * tmp_mu[...,2]
        zx = tmp_mu[...,2] * tmp_mu[...,0]

        dx1_dx = (tmp_kappa2 -x2)
        dx1_dy = -xy
        dx1_dz = -zx
        dy1_dx = -xy
        dy1_dy = (tmp_kappa2 - y2)
        dy1_dz = -yz
        dz1_dx = -zx
        dz1_dy = -yz
        dz1_dz = (tmp_kappa2 - z2)

        dx_dtheta = costheta * cosphi
        dx_dphi = -sintheta * sinphi
        dy_dtheta = costheta * sinphi
        dy_dphi = sintheta * cosphi
        dz_dtheta = -sintheta

        dx_dkappa = sintheta * cosphi
        dy_dkappa = sintheta * sinphi
        dz_dkappa = costheta

        dx1_dtheta = PI * kappa / tmp_kappa3 * (dx1_dx * dx_dtheta + dx1_dy * dy_dtheta + dx1_dz * dz_dtheta)
        dy1_dtheta = PI * kappa / tmp_kappa3 * (dy1_dx * dx_dtheta + dy1_dy * dy_dtheta + dy1_dz * dz_dtheta)
        dz1_dtheta = PI * kappa / tmp_kappa3 * (dz1_dx * dx_dtheta + dz1_dy * dy_dtheta + dz1_dz * dz_dtheta)

        dx1_dphi = m_2PI * kappa /tmp_kappa3 * (dx1_dx * dx_dphi + dx1_dy * dy_dphi)
        dy1_dphi = m_2PI * kappa /tmp_kappa3 * (dy1_dx * dx_dphi + dy1_dy * dy_dphi)
        dz1_dphi = m_2PI * kappa /tmp_kappa3 * (dz1_dx * dx_dphi + dz1_dy * dy_dphi)

        dx1_dkappa = 1 / tmp_kappa3 * (dx1_dx * dx_dkappa + dx1_dy * dy_dkappa + dx1_dz * dz_dkappa)
        dy1_dkappa = 1 / tmp_kappa3 * (dy1_dx * dx_dkappa + dy1_dy * dy_dkappa + dy1_dz * dz_dkappa)
        dz1_dkappa = 1 / tmp_kappa3 * (dz1_dx * dx_dkappa + dz1_dy * dy_dkappa + dz1_dz * dz_dkappa)

        tmp_mux = tmp_mu[...,0]
        tmp_muy = tmp_mu[...,1]
        tmp_muz = tmp_mu[...,2]
        rcp_tmp_kappa = 1/ tmp_kappa.squeeze(-1)
        dkappa1_dkappa = torch.where(tmp_kappa.squeeze(-1)>0.001, torch.sum(tmp_mu * mu3, dim=-1) * rcp_tmp_kappa, 0)

        dkappa1_dtheta = torch.where(tmp_kappa.squeeze(-1)>0.001, rcp_tmp_kappa * PI * kappa *  (tmp_mux * dx_dtheta + tmp_muy * dy_dtheta +tmp_muz * dz_dtheta), 0)
        dkappa1_dphi = torch.where(tmp_kappa.squeeze(-1)>0.001, rcp_tmp_kappa * m_2PI * kappa * (tmp_mux * dx_dphi + tmp_muy * dy_dphi), 0)

        dtheta1_dtheta = torch.where(tmp_kappa.squeeze(-1)>0.001, -1.0/torch.sqrt(1-new_mu3z**2) * dz1_dtheta / PI, 1)
        dtheta1_dphi = torch.where(tmp_kappa.squeeze(-1)>0.001, -1.0/torch.sqrt(1-new_mu3z**2) * dz1_dphi / PI,0)
        dtheta1_dkappa = torch.where(tmp_kappa.squeeze(-1)>0.001, -1.0/torch.sqrt(1-new_mu3z**2) * dz1_dkappa / PI,0)

        x2py2 = new_mu3x**2 + new_mu3y**2
        datan2x = torch.where(x2py2>0.001, -new_mu3y / x2py2, -new_mu3y)
        datan2y = torch.where(x2py2>0.001, new_mu3x / x2py2, new_mu3x)
        dphi1_dphi = torch.where(tmp_kappa.squeeze(-1)>0.001, (datan2x * dx1_dphi + datan2y * dy1_dphi)/m_2PI,1)
        dphi1_dtheta = torch.where(tmp_kappa.squeeze(-1)>0.001, (datan2x * dx1_dtheta + datan2y * dy1_dtheta)/m_2PI,0)
        dphi1_dkappa = torch.where(tmp_kappa.squeeze(-1)>0.001, (datan2x * dx1_dkappa + datan2y * dy1_dkappa)/m_2PI,0)

        dlabd1_dlabd = labd_coeff

        normal3x = normal3[...,0].unsqueeze(-1)
        normal3y = normal3[...,1].unsqueeze(-1)
        normal3z = normal3[...,2].unsqueeze(-1)
        mu3x= mu3[...,0]
        mu3y= mu3[...,1]
        mu3z= mu3[...,2]

        de_dkappa = (torch.sum(new_mu3*mu3,dim=-1)-1) + kappa * (dx1_dkappa * mu3x + dy1_dkappa * mu3y + dz1_dkappa * mu3z) + \
                    coskappa * (dx1_dkappa * normal3x + dy1_dkappa * normal3y + dz1_dkappa * normal3z)

        de_dtheta = kappa * (mu3x * dx1_dtheta + mu3y * dy1_dtheta + mu3z * dz1_dtheta) + \
                    kappa * PI * (new_mu3x * dx_dtheta + new_mu3y * dy_dtheta + new_mu3z * dz_dtheta) + \
                    coskappa * (normal3x * dx1_dtheta + normal3y * dy1_dtheta + normal3z * dz1_dtheta)
        de_dphi = kappa * (mu3x * dx1_dphi + mu3y * dy1_dphi + mu3z * dz1_dphi) + \
                    kappa * m_2PI * (new_mu3x * dx_dphi + new_mu3y * dy_dphi) + \
                    coskappa * (normal3x * dx1_dphi + normal3y * dy1_dphi + normal3z * dz1_dphi)

        g = kappanorm(kappa)
        gd = kappanorm(new_kappa)
        dg = dkappanorm(kappa)
        dgd = dkappanorm(new_kappa)

        dg_dkappa = dg
        dgd_dkappa = dgd * dkappa1_dkappa
        dgd_dtheta = dgd * dkappa1_dtheta
        dgd_dphi = dgd * dkappa1_dphi
        ds_dkappa = (dg_dkappa * gd - g * dgd_dkappa)/(gd**2)
        ds_dtheta = -g * dgd_dtheta / (gd**2)
        ds_dphi = -g * dgd_dphi / (gd**2)
        es = g / gd


        dlabd1_dkappa = labd * coskappanorm * (ds_dkappa * e + es * e * de_dkappa)
        dlabd1_dtheta = labd * coskappanorm * (ds_dtheta * e + es * e * de_dtheta)
        dlabd1_dphi = labd * coskappanorm * (ds_dphi * e + es * e * de_dphi)

        gradtheta = gradmu[...,0]
        gradphi = gradmu[...,1]
        d_dlabd = gradlabd * dlabd1_dlabd
        d_dkappa = gradlabd * dlabd1_dkappa + gradkappa * dkappa1_dkappa + gradtheta * dtheta1_dkappa + gradphi * dphi1_dkappa
        d_dtheta = gradlabd * dlabd1_dtheta + gradkappa * dkappa1_dtheta + gradtheta * dtheta1_dtheta + gradphi * dphi1_dtheta
        d_dphi = gradlabd * dlabd1_dphi + gradkappa * dkappa1_dphi + gradtheta * dtheta1_dphi + gradphi * dphi1_dphi


        dtheta = d_dtheta
        dphi = d_dphi
        dkappa = d_dkappa
        dlabd = d_dlabd
        dmu = torch.cat([dtheta.unsqueeze(-1), dphi.unsqueeze(-1)],dim=-1)
        dlabd_dnn = torch.exp(torch.clamp(labd_ori,min=-10,max=10))
        dkappa_dnn = torch.exp(torch.clamp(kappa_ori,min=-10,max=10))
        mu_sigmoid = torch.sigmoid(mu_ori)
        dmu_dnn = mu_sigmoid * (1 - mu_sigmoid)
        return dlabd * dlabd_dnn, dkappa * dkappa_dnn, dmu * dmu_dnn, normal3 * 0

class ApplyCosLobeGradRewrite_m(torch.autograd.Function):
    @staticmethod
    def forward(ctx, labd, kappa, mu, normal3):
        labd_acti = torch.exp(labd)
        kappa_acti = torch.exp(kappa)
        mu_acti = torch.sigmoid(mu)
        nfaceforward = normal3
        coslabd = 1
        coskappa = VMF_DIFFUSE_LOBE

        mu3 = sphericalToCartesian_multivMF(mu_acti)

        tmp_mu = mu3 * kappa_acti.unsqueeze(-1) + coskappa * nfaceforward.unsqueeze(1)

        tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)

        new_mu3 = torch.where(tmp_kappa >= 0.001, tmp_mu/tmp_kappa, mu3)

        new_kappa = torch.where(tmp_kappa >= 0.001, tmp_kappa, 0.0010001).squeeze(-1)

        new_mu = torch.where(tmp_kappa >= 0.001,cartesianToSphericalNormalized(new_mu3), mu_acti)

        e = torch.exp(kappa_acti * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * nfaceforward.unsqueeze(1),dim=-1) - 1))

        s = kappanorm(kappa_acti) * coskappanorm / kappanorm(new_kappa) * e

        new_labd = s * labd_acti * coslabd
        ctx.save_for_backward(labd, labd_acti, kappa, kappa_acti, mu, mu_acti, normal3, s * coslabd)

        return new_labd, new_kappa, new_mu

    @staticmethod
    def backward(ctx, gradlabd, gradkappa, gradmu):
        labd_ori, labd, kappa_ori, kappa, mu_ori, mu, normal3, labd_coeff = ctx.saved_tensors
        print(f"ApplyCosLobeGrad_m labd_coeff min:{torch.min(labd_coeff)} max:{torch.max(labd_coeff)}")
        theta  = PI * mu[..., 0]
        phi = m_2PI * mu[..., 1]

        coslabd = 1
        coskappa = VMF_DIFFUSE_LOBE
        #normal vec3
        mu3 = sphericalToCartesian_multivMF(mu)
        tmp_mu = mu3 * kappa.unsqueeze(-1) + coskappa * normal3.unsqueeze(1)
        tmp_kappa = torch.norm(tmp_mu,dim=-1).unsqueeze(-1)
        new_mu3 = torch.where(tmp_kappa >= 0.001, tmp_mu/tmp_kappa, mu3)
        new_kappa = torch.where(tmp_kappa >= 0.001, tmp_kappa, 0.0010001).squeeze(-1)
        new_mu = torch.where(tmp_kappa >= 0.001,cartesianToSphericalNormalized(new_mu3), mu)
        e = torch.exp(kappa * (torch.sum(new_mu3 * mu3, dim=-1) - 1) + coskappa * (torch.sum(new_mu3 * normal3.unsqueeze(1),dim=-1) - 1))
        s = kappanorm(kappa) * coskappanorm / kappanorm(new_kappa) * e

        sintheta = torch.sin(theta)
        costheta = torch.cos(theta)
        sinphi = torch.sin(phi)
        cosphi = torch.cos(phi)

        mu3x = mu3[...,0]
        mu3y = mu3[...,1]
        mu3z = mu3[...,2]

        dmu3x_dtheta = costheta * cosphi * PI
        dmu3y_dtheta = costheta * sinphi * PI
        dmu3z_dtheta = -sintheta * PI
        dmu3x_dphi = -sintheta * sinphi * m_2PI
        dmu3y_dphi = sintheta * cosphi * m_2PI
        dmu3z_dphi = 0

        dtmpmux_dtheta = kappa * dmu3x_dtheta
        dtmpmuy_dtheta = kappa * dmu3y_dtheta
        dtmpmuz_dtheta = kappa * dmu3z_dtheta
        dtmpmux_dphi = kappa * dmu3x_dphi
        dtmpmuy_dphi = kappa * dmu3y_dphi
        dtmpmuz_dphi = 0
        dtmpmux_dkappa = mu3x
        dtmpmuy_dkappa = mu3y
        dtmpmuz_dkappa = mu3z

        tmpmux = tmp_mu[...,0]
        tmpmuy = tmp_mu[...,1]
        tmpmuz = tmp_mu[...,2]
        tmp_kappa_squeeze = tmp_kappa.squeeze(-1)
        rcp_tmp_kappa = 1.0 / tmp_kappa_squeeze
        dtmpkappa_dtmpmux = rcp_tmp_kappa * tmpmux
        dtmpkappa_dtmpmuy = rcp_tmp_kappa * tmpmuy
        dtmpkappa_dtmpmuz = rcp_tmp_kappa * tmpmuz

        dtmpkappa_dtheta =dtmpkappa_dtmpmux * dtmpmux_dtheta + dtmpkappa_dtmpmuy * dtmpmuy_dtheta + dtmpkappa_dtmpmuz * dtmpmuz_dtheta
        dtmpkappa_dphi = dtmpkappa_dtmpmux * dtmpmux_dphi + dtmpkappa_dtmpmuy * dtmpmuy_dphi
        dtmpkappa_dkappa = dtmpkappa_dtmpmux * dtmpmux_dkappa + dtmpkappa_dtmpmuy * dtmpmuy_dkappa + dtmpkappa_dtmpmuz * dtmpmuz_dkappa

        dnewkappa_dtheta = torch.where(tmp_kappa_squeeze>=0.001, dtmpkappa_dtheta, 0)
        dnewkappa_dphi = torch.where(tmp_kappa_squeeze>=0.001, dtmpkappa_dphi, 0)
        dnewkappa_dkappa = torch.where(tmp_kappa_squeeze>=0.001, dtmpkappa_dkappa, 0)
        #(x,y,z) tmp_mu     x1,y1,z1 tmp_mu/tmpkappa newmu3

        rcp_tmp_kappa2 = 1.0 / tmp_kappa_squeeze**2
        dx1_dtheta = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmux_dtheta - dtmpkappa_dtheta * tmpmux)
        dy1_dtheta = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuy_dtheta - dtmpkappa_dtheta * tmpmuy)
        dz1_dtheta = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuz_dtheta - dtmpkappa_dtheta * tmpmuz)

        dx1_dphi = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmux_dphi - dtmpkappa_dphi * tmpmux)
        dy1_dphi = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuy_dphi - dtmpkappa_dphi * tmpmuy)
        dz1_dphi = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuz_dphi - dtmpkappa_dphi * tmpmuz)

        dx1_dkappa = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmux_dkappa - dtmpkappa_dkappa * tmpmux)
        dy1_dkappa = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuy_dkappa - dtmpkappa_dkappa * tmpmuy)
        dz1_dkappa = rcp_tmp_kappa2 * (tmp_kappa_squeeze * dtmpmuz_dkappa - dtmpkappa_dkappa * tmpmuz)

        newmu3x = new_mu3[...,0]#x1
        newmu3y = new_mu3[...,1]
        newmu3z = torch.clamp(new_mu3[...,2], -0.99999, 0.99999)

        dnewtheta_dz1 = -1.0 / PI / torch.sqrt(1-newmu3z**2)
        x2py2 = newmu3x**2 + newmu3y**2
        dnewphi_dx1 = torch.where(x2py2>0.001, -newmu3y / x2py2, -newmu3y) * m_inv_2PI
        dnewphi_dy1 = torch.where(x2py2>0.001, newmu3x / x2py2, newmu3x) * m_inv_2PI

        dnewtheta_dtheta = torch.where(tmp_kappa_squeeze>=0.001, dnewtheta_dz1 * dz1_dtheta, 1)
        dnewtheta_dphi = torch.where(tmp_kappa_squeeze>=0.001, dnewtheta_dz1 * dz1_dphi, 0)
        dnewtheta_dkappa = torch.where(tmp_kappa_squeeze>=0.001, dnewtheta_dz1 * dz1_dkappa, 0)

        dnewphi_dtheta = torch.where(tmp_kappa_squeeze>=0.001, dnewphi_dx1 * dx1_dtheta + dnewphi_dy1 * dy1_dtheta, 0)
        dnewphi_dphi = torch.where(tmp_kappa_squeeze>=0.001, dnewphi_dx1 * dx1_dphi + dnewphi_dy1 * dy1_dphi, 1)
        dnewphi_dkappa = torch.where(tmp_kappa_squeeze>=0.001, dnewphi_dx1 * dx1_dkappa + dnewphi_dy1 * dy1_dkappa, 0)


        normal3x = normal3[...,0].unsqueeze(-1)
        normal3y = normal3[...,1].unsqueeze(-1)
        normal3z = normal3[...,2].unsqueeze(-1)
        de_dkappa = e * ((torch.sum(new_mu3 * mu3, dim=-1) - 1) + kappa * (dx1_dkappa * mu3x + dy1_dkappa * mu3y + dz1_dkappa * mu3z) + \
                         coskappa * (dx1_dkappa * normal3x + dy1_dkappa * normal3y + dz1_dkappa * normal3z))

        de_dtheta = e * (kappa * (dx1_dtheta * mu3x + mu3y * dy1_dtheta + mu3z * dz1_dtheta) + \
                         kappa * (newmu3x * dmu3x_dtheta + newmu3y * dmu3y_dtheta + newmu3z * dmu3z_dtheta) +\
                        coskappa * (dx1_dtheta * normal3x + dy1_dtheta * normal3y + dz1_dtheta * normal3z))
        de_dphi = e * (kappa * (dx1_dphi * mu3x + mu3y * dy1_dphi + mu3z * dz1_dphi) + \
                         kappa * (newmu3x * dmu3x_dphi + newmu3y * dmu3y_dphi + newmu3z * dmu3z_dphi) +\
                        coskappa * (dx1_dphi * normal3x + dy1_dphi * normal3y + dz1_dphi * normal3z))

        g = kappanorm(kappa)
        gd = kappanorm(new_kappa)
        dg = dkappanorm(kappa)
        dgd = dkappanorm(new_kappa)

        dg_dkappa = dg
        dgd_dkappa = dgd * dnewkappa_dkappa
        dgd_dtheta = dgd * dnewkappa_dtheta
        dgd_dphi = dgd * dnewkappa_dphi
        ds_dkappa = (dg_dkappa * gd - g * dgd_dkappa)/(gd**2)
        ds_dtheta = -g * dgd_dtheta / (gd**2)
        ds_dphi = -g * dgd_dphi / (gd**2)
        es = g / gd

        dnewlabd_dlabd = s
        dnewlabd_dkappa = labd * coskappanorm * (ds_dkappa * e + es * de_dkappa)
        dnewlabd_dtheta = labd * coskappanorm * (ds_dtheta * e + es * de_dtheta)
        dnewlabd_dphi = labd * coskappanorm * (ds_dphi * e + es * de_dphi)

        gradtheta = gradmu[...,0]
        gradphi = gradmu[...,1]
        d_dlabd = gradlabd * dnewlabd_dlabd
        d_dkappa = gradlabd * dnewlabd_dkappa + gradkappa * dnewkappa_dkappa + gradtheta * dnewtheta_dkappa + gradphi * dnewphi_dkappa
        d_dtheta = gradlabd * dnewlabd_dtheta + gradkappa * dnewkappa_dtheta + gradtheta * dnewtheta_dtheta + gradphi * dnewphi_dtheta
        d_dphi = gradlabd * dnewlabd_dphi + gradkappa * dnewkappa_dphi + gradtheta * dnewtheta_dphi + gradphi * dnewphi_dphi



        dtheta = d_dtheta
        dphi = d_dphi
        dkappa = d_dkappa
        dlabd = d_dlabd
        dmu = torch.cat([dtheta.unsqueeze(-1), dphi.unsqueeze(-1)],dim=-1)

        dlabd_dnn = torch.exp(torch.clamp(labd_ori,min=-10,max=10))
        dkappa_dnn = torch.exp(torch.clamp(kappa_ori,min=-10,max=10))
        mu_sigmoid = torch.sigmoid(mu_ori)
        dmu_dnn = mu_sigmoid * (1 - mu_sigmoid)
        return dlabd * dlabd_dnn, dkappa * dkappa_dnn, dmu * dmu_dnn, normal3 * 0

class KLDivWithManualGradApplyCosLobe_m(torch.autograd.Function):

    @staticmethod
    def forward(ctx, wi, labd_acti, kappa_acti, mu_acti, m):
        ctx.save_for_backward(wi, labd_acti, kappa_acti,mu_acti)
        ctx.m = m
        sum_weight = torch.sum(labd_acti , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_acti = labd_acti / new_labd_weight_total.unsqueeze(-1)
        result = vMFs_m(wi, weight_acti, kappa_acti, mu_acti)
        return result

    @staticmethod
    def backward(ctx, gradoutput):
        wi,labd, kappa, mu= ctx.saved_tensors
        m = ctx.m
        wi_expanded = wi.unsqueeze(2)
        labd = labd.unsqueeze(1)
        kappa = kappa.unsqueeze(1)
        theta  = mu.unsqueeze(1)[..., 0] * PI
        phi = mu.unsqueeze(1)[..., 1] * m_2PI

        total_weight = torch.sum(labd, dim=-1).unsqueeze(-1)
        weight = labd / total_weight

        wx = wi_expanded[..., 0]

        wy = wi_expanded[..., 1]

        wz = wi_expanded[..., 2]

        sintheta = torch.sin(theta)

        costheta = torch.cos(theta)
        sinphi = torch.sin(phi)
        cosphi = torch.cos(phi)


        mu3 = sphericalToCartesian_multivMF(mu)
        mu3 = mu3.unsqueeze(1)

        dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)

        vMF = torch.where(kappa > 0.00001, kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1), m_inv_4PI)

        dF_dlabd = vMF/total_weight - torch.sum(weight * vMF, dim=-1).unsqueeze(-1) / total_weight

        kappa_less_1 = 0.000926 + -0.344883 * kappa + 0.030147 * (kappa**2)
        kappa_greater_1 = 1.0 / kappa - (1 + torch.exp(-2 * kappa)) / (1 - torch.exp(-2 * kappa))

        inv_kappa_minus_inv_tanh_kappa = torch.where(kappa <1, kappa_less_1, kappa_greater_1)

        dF_dkappa = weight * vMF * (wx * cosphi * sintheta + wy * sinphi * sintheta + wz * costheta + inv_kappa_minus_inv_tanh_kappa)

        dF_dtheta = weight * vMF * kappa * (costheta * (wx * cosphi + wy * sinphi) - wz * sintheta) * PI
        dF_dphi = weight * vMF * kappa * (wy * cosphi - wx * sinphi) * sintheta * m_2PI

        dL_dlabd = dF_dlabd
        dL_dkappa = dF_dkappa
        dL_dmu = torch.cat([dF_dtheta.unsqueeze(-1), dF_dphi.unsqueeze(-1)],dim=-1)

        gradoutput_unsqueezed = gradoutput.unsqueeze(-1)
        grad_labd_m = gradoutput_unsqueezed * dL_dlabd
        grad_kappa_m = gradoutput_unsqueezed * dL_dkappa
        grad_mu_m = gradoutput_unsqueezed.unsqueeze(-1) * dL_dmu
        sum_grad_labd = torch.mean(grad_labd_m, dim=1)
        sum_grad_kappa = torch.mean(grad_kappa_m, dim=1)
        sum_grad_mu = torch.mean(grad_mu_m, dim=1)
        return wi * 0, sum_grad_labd, sum_grad_kappa, sum_grad_mu, None

#注意有没有roughness
class GuidingMLP(nn.Module):
    def __init__(
        self,
        width: int,
        hidden: int,
        position_embedding: dict[str, Any],
        direction_embedding: dict[str, Any],
        scene_properties_input: bool, #类似albedo，normal?
        vMFnum: int
    ):
        super().__init__()
        self.scene_properties_input = scene_properties_input


        self.num_functions = 8 #vMFnum

        #ema
        self.ema_enabled = False
        self.ema_decay = 0.95
        self.ema_params = None  # 用于保存 EMA 版本参数

        self.encoding = tcnn.Encoding(3+3+3, {
            "otype": "Composite",
			"nested": [
				{
					"otype": "DenseGrid",
					"n_levels": 8,
					"n_features_per_level": 4,
					"base_resolution": 8,
					"per_level_scale": 1.405,
					"interpolation": "Smoothstep",
					"n_dims_to_encode": 3,
                    "precision": "float32"
				},
				{
					"n_dims_to_encode": 3,
					"otype": "SphericalHarmonics",
					"degree": 2,
                    "precision": "float32"
				},
				{
					"n_dims_to_encode": 3,
					"otype": "OneBlob",
					"n_bins": 4,
                    "precision": "float32"
				}
			]
        },dtype=torch.float32)

        hidden_layers = []
        for _ in range(hidden):
            hidden_layers.append(nn.Linear(width, width))
            hidden_layers.append(nn.ReLU(inplace=True))

        self.network = nn.Sequential(
            nn.Linear(self.encoding.n_output_dims, width),
            nn.ReLU(inplace=True),
            *hidden_layers,
            nn.Linear(width, 4 * self.num_functions),
        )
        print("encoding config-------", self.encoding)
        # print("network config--------", self.networkcfg)
        print("network--------", self.network)
        print("encoding dim-------", self.encoding.n_output_dims)

    def forward(self, points, dirs, normals, roughness=None):
        net_in = torch.cat(
            [
                points,
                dirs
            ],
            dim=-1,
        )
        if self.scene_properties_input:
            if roughness is None:
                net_in = torch.cat(
                    [
                        net_in,
                        normals],
                    dim=-1,
                )
            else:
                net_in = torch.cat(
                    [
                        net_in,
                        normals,
                        # normals,
                        roughness],
                    dim=-1,
                )
        encoded = self.encoding.forward(net_in)
        ret = self.network(encoded)

        return ret

    def enable_ema(self, decay):
            self.ema_enabled = True
            self.ema_decay = decay
            self.ema_params = [p.clone().detach() for p in self.parameters()]

    @torch.no_grad()
    def update_ema(self):
        if not self.ema_enabled:
            return
        for ema_p, p in zip(self.ema_params, self.parameters()):
            ema_p.data.mul_(self.ema_decay).add_(p.data, alpha=1 - self.ema_decay)

    def get_ema_params(self):
        return self.ema_params

    def swap_to_ema(self):
        if not self.ema_enabled:
            return
        for p, ema_p in zip(self.parameters(), self.ema_params):
            tmp = p.data.clone()
            p.data.copy_(ema_p.data)
            ema_p.data.copy_(tmp)


@wrapper_registry.register("guiding_net")
class MitsubaGuidingNetworkWrapper(MitsubaWrapper):
    def __init__(
        self,
        width: int,
        hidden: int,
        position_embedding: dict[str, Any],
        direction_embedding: dict[str, Any],
        scene_min: Any,
        scene_max: Any,
        scene_properties_input,
    ):
        super().__init__(scene_min, scene_max, "guiding_net")
        self.grad_activator_guiding = mi.Vector3f(0)
        self.wi = None
        self.network = GuidingMLP(width, hidden, position_embedding, direction_embedding, scene_properties_input, 8)
        self.labd = None
        self.kappa = None
        self.mu = None
        self.weight = None
        self.networkOutput = None
        self.normal = None
        self.wo = None

    def _eval(self, wi, pts, dirs, norms, albedo = None, roughness=None):
        p_tensor = vec_to_tens_safe(pts + self.grad_activator_guiding)
        d_tensor = vec_to_tens_safe(dirs)
        n_tensor = vec_to_tens_safe(norms)
        if roughness is not None:
            roughness_tensor = mi.TensorXf(dr.ravel(roughness), shape=[dr.shape(roughness)[0], 1])
            torch_out = self.eval_torch(
                p_tensor, d_tensor, n_tensor, roughness=roughness_tensor)
        else:
            torch_out = self.eval_torch(
                p_tensor, d_tensor, n_tensor)
        output = dr.unravel(mi.Vector4f, torch_out.array)
        return output

    def _eval_guiding_pdf(self, wi, pts, dirs, norms, albedo = None, roughness=None):
        wi_tensor = vec_to_tens_safe(wi)
        p_tensor = vec_to_tens_safe(pts + self.grad_activator_guiding)
        d_tensor = vec_to_tens_safe(dirs)
        n_tensor = vec_to_tens_safe(norms)

        if roughness is not None:
            roughness_tensor = mi.TensorXf(dr.ravel(roughness), shape=[dr.shape(roughness)[0], 1])
            torch_out = self._eval_guiding_pdf_torch(
                wi_tensor, p_tensor, d_tensor, n_tensor, roughness_tensor)
        else:
            torch_out = self._eval_guiding_pdf_torch(
                wi_tensor, p_tensor, d_tensor, n_tensor)
        output = dr.unravel(mi.Vector1f, torch_out.array)
        return output

    def _sampling_guiding_pdf(self, u, uv, pts, dirs, norms, albedo = None, roughness=None):
        u_tensor = mi.TensorXf(dr.ravel(u), shape=[dr.shape(u)[0], 1])
        uv_tensor = vec_to_tens_safe(uv)#mi.TensorXf(dr.ravel(uv), shape=[dr.shape(uv)[0], 2])
        p_tensor = vec_to_tens_safe(pts + self.grad_activator_guiding)
        d_tensor = vec_to_tens_safe(dirs)
        n_tensor = vec_to_tens_safe(norms)
        if roughness is not None:
            roughness_tensor = mi.TensorXf(dr.ravel(roughness), shape=[dr.shape(roughness)[0], 1])
            torch_out = self._sampling_guiding_pdf_torch(
                u_tensor, uv_tensor, p_tensor, d_tensor, n_tensor, roughness_tensor)
        else:
            torch_out = self._sampling_guiding_pdf_torch(
                u_tensor, uv_tensor, p_tensor, d_tensor, n_tensor)
        output = dr.unravel(mi.Vector4f, torch_out.array)

        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_torch(self, pts, dirs, norms, albedo=None, roughness=None):
        params = self.network(pts, dirs, norms, roughness)
        return params.contiguous().view(-1, self.network.num_functions, 4)

    @dr.wrap_ad(source='drjit', target='torch')
    def _eval_guiding_pdf_torch(self, wi, pts, dirs, norms, roughness):
        params = self.network(pts, dirs, norms, roughness)
        shape_tensor = params.contiguous().view(-1, self.network.num_functions, 4)
        labd = torch.exp(shape_tensor[..., 0])
        kappa = torch.clamp(torch.exp(shape_tensor[..., 1]), 0.000009, 70.0)
        mu = torch.sigmoid(shape_tensor[..., 2:4])
        wo = sdwo(dirs.detach())

        wi_detach = wi.detach()

        new_labd, new_kappa, new_mu = applyCosLobe(labd, kappa, mu, norms, wo)
        result =vMFs(wi_detach, new_labd, new_kappa, new_mu)

        return result

    @dr.wrap_ad(source='drjit', target='torch')
    def _sampling_guiding_pdf_torch(self, u, uv, pts, dirs, norms, roughness):
        params = self.network(pts, dirs, norms, roughness)
        shape_tensor = params.contiguous().view(-1, self.network.num_functions, 4)
        labd = torch.exp(shape_tensor[..., 0])
        # kappa = torch.exp(shape_tensor[..., 1])
        kappa = torch.clamp(torch.exp(shape_tensor[..., 1]), 0.000009, 70.0)
        mu = torch.sigmoid(shape_tensor[..., 2:4])

        wo = sdwo(dirs)

        new_labd, new_kappa, new_mu = applyCosLobe(labd, kappa, mu, norms, wo)
        u_detach = u.detach()
        uv_detach = uv.detach()
        result = samplewVMFs(new_labd, new_kappa, new_mu, self.network.num_functions, u_detach, uv_detach)

        return result


    def _traverse(self, callback):
        callback.put_parameter("grad_activator_guiding", self.grad_activator_guiding, mi.ParamFlags.Differentiable)
        callback.put_parameter("guiding_network", self.network, mi.ParamFlags.Differentiable)

    def get_wi(self, wi):
        self.wi = wi
        print("get_wi", self.wi)

    def eval_vMFparam(self,pts, dirs, norms, albedo = None, roughness=None, applycoslobe=True):
        pts = self.scale_pos(pts)
        p_tensor = vec_to_tens_safe(pts + self.grad_activator_guiding)
        d_tensor = vec_to_tens_safe(dirs)
        n_tensor = vec_to_tens_safe(norms)
        if roughness is not None:
            roughness_tensor = mi.TensorXf(dr.ravel(roughness), shape=[dr.shape(roughness)[0], 1])
            self.eval_vMFparam_torch(p_tensor, d_tensor, n_tensor, roughness_tensor, applycoslobe)
        else:
            self.eval_vMFparam_torch(p_tensor, d_tensor, n_tensor, applycoslobe)


    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMFparam_torch(self, pts, dirs, norms, roughness, applycoslobe):
        params = self.network(pts, dirs, norms, roughness)
        shape_tensor = params.contiguous().view(-1, self.network.num_functions, 4)
        labd = torch.clamp(shape_tensor[..., 0], -10,15)
        kappa =  torch.clamp(shape_tensor[..., 1], -10,15)
        mu = shape_tensor[..., 2:4]
        self.normal = norms
        self.wo = sdwo(dirs)
        self.labd = labd
        self.kappa = kappa
        self.mu = mu
        self.networkOutput = params
        return self.labd, self.kappa, self.mu


    def sample_vMFparam(self, u, uv):
        u_tensor = mi.TensorXf(dr.ravel(u), shape=[dr.shape(u)[0], 1])
        uv_tensor = vec_to_tens_safe(uv)#mi.TensorXf(dr.ravel(uv), shape=[dr.shape(uv)[0], 2])
        wi_pdf = self.sample_vMFparam_torch(u_tensor, uv_tensor)
        output = dr.unravel(mi.Vector4f, wi_pdf.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def sample_vMFparam_torch(self, u, uv):
        u_detach = u.detach()
        uv_detach = uv.detach()
        labd_acti = torch.exp(self.labd)
        kappa_acti = torch.exp(self.kappa)
        mu_acti = torch.sigmoid(self.mu)

        labd_coslobe, kappa_coslobe, mu_coslobe = applyCosLobe_params(labd_acti, kappa_acti, mu_acti, self.normal, self.wo)
        sum_weight = torch.sum(labd_coslobe , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_coslobe = labd_coslobe / new_labd_weight_total.unsqueeze(-1)
        result = samplewVMFs(weight_coslobe, kappa_coslobe, mu_coslobe, self.network.num_functions, u_detach, uv_detach)

        return result

    def sample_vMFparam_m(self, u, uv, m):
        u_tensor = mi.TensorXf(dr.ravel(u), shape=[dr.shape(u)[0], 1])
        uv_tensor = vec_to_tens_safe(uv)#mi.TensorXf(dr.ravel(uv), shape=[dr.shape(uv)[0], 2])

        wi_pdf = self.sample_vMFparam_m_torch(u_tensor, uv_tensor, m)
        output = dr.unravel(mi.Vector4f, wi_pdf.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def sample_vMFparam_m_torch(self, u, uv, m):
        u_detach = u.detach().contiguous().view(-1, m, u.shape[1])
        uv_detach = uv.detach().contiguous().view(-1, m, uv.shape[1])

        labd_acti = torch.exp(self.labd)
        kappa_acti = torch.exp(self.kappa)
        mu_acti = torch.sigmoid(self.mu)


        labd_coslobe, kappa_coslobe, mu_coslobe = applyCosLobe_params(labd_acti, kappa_acti, mu_acti, self.normal, self.wo)
        sum_weight = torch.sum(labd_coslobe , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_coslobe = labd_coslobe / new_labd_weight_total.unsqueeze(-1)

        result = samplewVMFs_m(weight_coslobe, kappa_coslobe, mu_coslobe, self.network.num_functions, u_detach, uv_detach)

        return result

    def eval_vMFwi(self, wi):
        wi_tensor = vec_to_tens_safe(wi + self.grad_activator_guiding)
        result = self.eval_vMFwi_torch(wi_tensor)
        output = dr.unravel(mi.Vector1f, result.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMFwi_torch(self, wi):
        labd_acti = torch.exp(self.labd)
        kappa_acti = torch.exp(self.kappa)
        mu_acti = torch.sigmoid(self.mu)

        # print("3")

        labd_coslobe, kappa_coslobe, mu_coslobe = applyCosLobe_params(labd_acti, kappa_acti, mu_acti, self.normal, self.wo)
        sum_weight = torch.sum(labd_coslobe , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_coslobe = labd_coslobe / new_labd_weight_total.unsqueeze(-1)
        result =vMFs(wi, weight_coslobe, kappa_coslobe, mu_coslobe)
        if result.requires_grad:
            result.register_hook(lambda grad: print_grad_with_params(grad, "result"))
        return result



    def eval_vMFwi_m(self, wi, m):
        wi_tensor = vec_to_tens_safe(wi + self.grad_activator_guiding)
        result = self.eval_vMFwi_m_torch(wi_tensor, m)
        output = dr.unravel(mi.Vector1f, result.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMFwi_m_torch(self, wi, m):

        wi = wi.contiguous().view(-1, m, wi.shape[1])

        labd_acti = torch.exp(self.labd)
        kappa_acti = torch.exp(self.kappa)
        mu_acti = torch.sigmoid(self.mu)

        labd_coslobe, kappa_coslobe, mu_coslobe = applyCosLobe_params(labd_acti, kappa_acti, mu_acti, self.normal, self.wo)
        sum_weight = torch.sum(labd_coslobe , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_coslobe = labd_coslobe / new_labd_weight_total.unsqueeze(-1)

        result =vMFs_m(wi, weight_coslobe, kappa_coslobe, mu_coslobe)
        return result

    def safe_grad(self, wi):
        wi_tensor = vec_to_tens_safe(wi)
        result = self.safe_grad_torch(wi_tensor)
        output = dr.unravel(mi.Vector1f, result.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def safe_grad_torch(self, wi):
        labd = self.labd
        kappa = self.kappa
        theta  = self.mu[..., 0]
        phi = self.mu[..., 1]
        total_weight = torch.sum(labd, dim=-1).unsqueeze(-1)
        weight = self.weight
        wx = wi[..., 0]
        wy = wi[..., 1]
        wz = wi[..., 2]
        sintheta = torch.sin(theta)
        costheta = torch.cos(theta)
        sinphi = torch.sin(phi)
        cosphi = torch.cos(phi)

        mu3 = sphericalToCartesian_multivMF(self.mu)  # shape: (..., 3)
        wi_expanded = wi.unsqueeze(1)
        dot_wi_mu3_p1 = torch.sum(wi_expanded * mu3, dim=-1) - 1 # shape: (...,)

        vMF = kappa / (m_2PI * (1 - torch.exp(-2*kappa))) * torch.exp(kappa * dot_wi_mu3_p1)
        dF_dlabd = vMF/total_weight - torch.sum(weight * vMF, dim=-1) / total_weight

        kappa_less_1 = 0.000926 + -0.344883 * kappa + 0.030147 * (kappa**2)
        kappa_greater_1 = 1.0 / kappa - (1 + torch.exp(-2 * kappa)) / (1 - torch.exp(-2 * kappa))

        inv_kappa_minus_inv_tanh_kappa = torch.where(kappa <1, kappa_less_1, kappa_greater_1)

        dF_dkappa = weight * vMF * (wx * costheta * sinphi + wy * sintheta * sinphi + wz * cosphi + inv_kappa_minus_inv_tanh_kappa)

        dF_dphi = weight * vMF * kappa * (cosphi * (wx * costheta + wy * sintheta) - wz * sinphi)
        dF_dtheta = weight * vMF * kappa * (wy * costheta - wx * sintheta) * sinphi

    def eval_vMFwi_autograd(self, wi):
        wi_tensor = vec_to_tens_safe(wi + self.grad_activator_guiding)
        result = self.eval_vMFwi_autograd_torch(wi_tensor)
        output = dr.unravel(mi.Vector1f, result.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMFwi_autograd_torch(self, wi):
        result = KLDivWithManualGrad.apply(wi, self.labd, self.kappa, self.mu)
        return result

    def eval_vMFwi_m_autograd(self, wi, m):
        wi_tensor = vec_to_tens_safe(wi + self.grad_activator_guiding)
        result = self.eval_vMFwi_m_autograd_torch(wi_tensor, m)
        output = dr.unravel(mi.Vector1f, result.array)
        return output

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMFwi_m_autograd_torch(self, wi, m):

        wi = wi.contiguous().view(-1, m, wi.shape[1])

        result = KLDivWithManualGrad_m.apply(wi, self.labd, self.kappa, self.mu, m)
        return result

    def eval_vMF_component(self, wi):
        wi_tensor = vec_to_tens_safe(wi)
        self.vMFcomponent = self.eval_vMF_component_torch(wi_tensor)

    @dr.wrap_ad(source='drjit', target='torch')
    def eval_vMF_component_torch(self, wi):
        labd_acti = torch.exp(self.labd)
        kappa_acti = torch.exp(self.kappa)
        mu_acti = torch.sigmoid(self.mu)

        # print("3")

        labd_coslobe, kappa_coslobe, mu_coslobe = applyCosLobe_params(labd_acti, kappa_acti, mu_acti, self.normal, self.wo)
        sum_weight = torch.sum(labd_coslobe , dim=-1)
        new_labd_weight_total = torch.where(sum_weight>0, sum_weight, 0.00001)
        weight_coslobe = labd_coslobe / new_labd_weight_total.unsqueeze(-1)
        self.vMFcomponent = vMF_component(wi, weight_coslobe, kappa_coslobe, mu_coslobe)
        return self.vMFcomponent


    def eval_single_vMF(self, vMF_index):
        result = self.eval_single_vMF_torch(vMF_index)
        output = dr.unravel(mi.Vector1f, result.array)
        return output


    @dr.wrap_ad(source='drjit', target='torch')
    def eval_single_vMF_torch(self, vMF_index):
        return self.vMFcomponent[..., vMF_index]



def out_property_ply(out_root, position_np, property_name, data_col, data_normal=[]):
    ply_filename = out_root.joinpath(f"point_cloud_{property_name}.ply")
    with open(ply_filename, "w") as ply_file:
        ply_file.write("ply\n")
        ply_file.write("format ascii 1.0\n")
        ply_file.write(f"element vertex {len(position_np)}\n")
        ply_file.write("property float x\n")
        ply_file.write("property float y\n")
        ply_file.write("property float z\n")
        ply_file.write("property uchar red\n")
        ply_file.write("property uchar green\n")
        ply_file.write("property uchar blue\n")
        if len(data_normal) > 0:
            ply_file.write("property float nx\n")
            ply_file.write("property float ny\n")
            ply_file.write("property float nz\n")
        ply_file.write("end_header\n")

        for i in range(len(position_np)):
            for c in range(0, 3):
                ply_file.write(str(position_np[i][c]))
                ply_file.write(" ")
            for c in range(0, 3):
                ply_file.write(str(int(data_col[i][c] * 255.99)))
                ply_file.write(" ")
            if len(data_normal) > 0:
                for c in range(0, 3):
                    ply_file.write(str(data_normal[i][c]))
                    ply_file.write(" ")
            ply_file.write("\n")

    print(f"Write property \'{property_name}\' to: {ply_filename}")
