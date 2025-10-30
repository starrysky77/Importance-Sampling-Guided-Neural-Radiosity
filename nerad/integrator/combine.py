import drjit as dr
import mitsuba as mi
import torch
import torch.nn as nn

from nerad.integrator import register_integrator
from nerad.loss import LossFucntion
from nerad.mitsuba_wrapper import wrapper_registry
from nerad.model.sampler import ShapeSampler
from nerad.texture.dictionary import MiDictionary

# from nerad.utils.vMFdr_utils import cartesianToSpherical_dr, warp_direction_for_sh, warp_roughness_for_ob
from nerad.utils.render_utils import mis_weight

from .path import MyPathTracer
from math import pi as PI
from dataclasses import dataclass


M_2PI = mi.Float(6.28318530717958647693)

# @dr.wrap_ad(source='drjit', target='torch')
@dataclass
class pdfValue:
    pdf: mi.Vector1f

# @dr.wrap_ad(source='drjit', target='torch')
@dataclass
class wiSample:
    wi: mi.Vector3f
    pdf: mi.Vector1f

def cartesianToSpherical_dr(v: mi.Vector3f) -> mi.Vector2f:
    vn = dr.normalize(v)
    epsilon = 1e-6
    safe_vn_z = dr.clip(vn.z, -1.0, 1.0)
    acos = dr.acos(safe_vn_z)
    theta = acos
    atan = dr.atan2(vn.y, vn.x)
    phi = dr.select(atan < 0, atan + dr.two_pi, atan)
    return mi.Vector2f(theta / dr.pi, phi / dr.two_pi)

def warp_direction_for_sh(wo):
    return 0.5*(wo+1)

def warp_roughness_for_ob(roughness):
    return 1-dr.exp(-roughness)


def sphericalToCartesian(vec2_tensor):
    theta = vec2_tensor[..., 0] * PI
    phi = vec2_tensor[..., 1] * 2 * PI

    # 计算x, y, z
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)

    # 沿第二维度堆叠，输出形状为(N, 3)
    output = torch.stack([x, y, z], dim=1)
    return output

def cartesianToSphericalNormalized(vec3_tensor):
    # 计算theta
    vec3noraml = dr.normalize(vec3_tensor)
    # 计算phi
    theta =dr.acos(vec3noraml[..., 2])
    phi = dr.atan2(vec3noraml[..., 1], vec3noraml[..., 0])
    # 归一化
    theta /= PI
    phi /= 2 * PI
    # 沿第二维度堆叠，输出形状为(N, 2)
    output = torch.stack([theta, phi], dim=1)
    return output

def samplevMFnormal(kappa, uv):
    if kappa < 1e-5:
        return mi.warp.square_to_uniform_sphere(uv)
    cosTheta = 1 + dr.log1p(-uv[0] + dr.exp(-2 * kappa) * uv[0]) / kappa
    sinTheta = dr.safe_sqrt(1 - cosTheta * cosTheta)
    phi	= M_2PI * uv[1]
    sinPhi = dr.sin(phi)
    cosPhi = dr.cos(phi)
    return mi.Vector3f(cosPhi * sinTheta, sinPhi * sinTheta, cosTheta)

def get_perpendicular(u):
    # 绝对值判断
    a = dr.abs(u)

    # 通过比较找到最小分量的索引
    uyx = dr.select((a[..., 0] - a[..., 1]) < 0, 1, 0)
    uzx = dr.select((a[..., 0] - a[..., 2]) < 0, 1, 0)
    uzy = dr.select((a[..., 1] - a[..., 2]) < 0, 1, 0)

    # 选择最稳定的正交方向
    xm = uyx & uzx
    ym = (1 ^ xm) & uzy
    zm = 1 ^ (xm | ym)  # 等价于 1 ^ (xm & ym)

    # 构造并归一化正交向量
    v = dr.normalize(dr.cross(u, mi.Vector3f(xm, ym, zm)))
    return v

class Frame:
    def __init__(self, n: mi.Vector3f):
        self.N = dr.normalize(n)                   # 法向量归一化，确保是单位向量
        self.T = get_perpendicular(self.N)         # 获取与 N 正交的单位向量
        self.B = dr.normalize(dr.cross(self.N, self.T))  # 第三个正交向量

def samplevMFframe(kappa, mu, uv):
    # 从vMF分布中采样
    wi = samplevMFnormal(kappa, uv)
    mu_cartesian = sphericalToCartesian(mu)
    # 计算坐标系
    frame = Frame(mu_cartesian)
    wi_transformed = (
        frame.T * wi[..., 0] +
        frame.B * wi[..., 1] +
        frame.N * wi[..., 2]
    )
    return wi_transformed

@register_integrator("combine")
class Combine(MyPathTracer, nn.Module):
    def __init__(self, props: mi.Properties):
        nn.Module.__init__(self)
        MyPathTracer.__init__(self, props)
        self.guiding_sampler = None
        self.guiding_sampler_m = None
        self.guiding_residual_function = None #Loss function
        self.guiding_network = None
        self.residual_function = None #Loss function
        self.network = None
        self.vMFs_sampler = None
        self.return_only_LHS = props.get("config").dict.get("return_only_LHS")
        self.m = props.get("config").dict.get("m")

        self.bsdfSamplingFraction = 0.5

    def post_init(
        self,
        residual_function: LossFucntion,
        function: str,
        kwargs: MiDictionary,
    ):
        self.residual_function = residual_function
        self.network = wrapper_registry.build(function, kwargs)
        print("Combine guiding_residual_function: ", residual_function)
        print("Combine guiding_network: ", self.network)

    def guiding_init(
        self,
        guiding_residual_function: LossFucntion,
        function: str,
        kwargs: MiDictionary,
    ):
        self.guiding_residual_function = guiding_residual_function
        self.guiding_network = wrapper_registry.build(function, kwargs)
        print("Combine guiding_residual_function: ", guiding_residual_function)
        print("Combine guiding_network: ", self.guiding_network)

    def get_albedo_detached(self, si):
        with dr.suspend_grad():
            with torch.no_grad():
                reflect = si.bsdf().eval_diffuse_reflectance(si)
        return reflect

    def vMFs(self, wi, labd, kappa, mu) -> pdfValue:
        mu3 = sphericalToCartesian(mu)
        # dot_wi_mu3 = torch.dot(wi, mu3)
        dot_wi_mu3 = torch.sum(wi * mu3, dim=-1)  # (N,)
        vMF = kappa / (4 * PI * torch.sinh(kappa)) * torch.exp(kappa * dot_wi_mu3)
        return torch.sum(labd * vMF, dim=-1)

    def samplewVMFs(self, pts, dirs, normals, roughness, sampler) -> wiSample:
        net_out = self.guiding_network.eval(pts, dirs, normals, roughness)
        params = net_out.contiguous().view(-1, self.num_functions, 4)
        # params = net_out.contiguous().reshape(-1, self.num_functions, 4) #gpt
        labd = torch.softmax(params[..., 0],-1)
        kappa = torch.exp(params[..., 1])
        mu = torch.sigmoid(params[..., 2:4])
        vMFnum = 8
        vMFrnd = sampler.next_1d()
        # for i in range(vMFnum):
        #     if vMFrnd < labd[i]:
        #         return samplevMFframe(kappa[i], mu[i], sampler.next_2d())
        #     vMFrnd -= labd[i]
        # 批处理下使用累加和判断采样
        cumsum_labd = torch.cumsum(1 / labd, dim=-1)
        selected_idx = torch.sum(vMFrnd.unsqueeze(-1) >= cumsum_labd, dim=-1)
        # 根据索引选择对应的 kappa 和 mu
        selected_kappa = torch.gather(kappa, 1, selected_idx.unsqueeze(-1)).squeeze(-1)
        selected_mu = torch.gather(mu, 1, selected_idx.unsqueeze(-1).repeat(1, 2)).reshape(-1, 2)

        # return samplevMFframe(kappa[0], mu[0], sampler.next_2d())
        # 统一采样并返回
        sampled_wi = samplevMFframe(selected_kappa, selected_mu, sampler.next_2d())
        pdf = self.vMFs(sampled_wi, labd, kappa, mu)
        return wiSample(wi=sampled_wi, pdf=pdf)

    def compute_residual(self, scene, n, seed):
        if self.guiding_sampler is None:
            self.guiding_sampler = ShapeSampler(scene, no_specular_samples=True)
            # self.guiding_sampler = ShapeSampler(scene, no_specular_samples=True)
            assert self.m != 0 #一个采样点只发一根光线
            self.guiding_sampler_m = self.guiding_sampler.sampler.clone()
            self.guiding_sampler_m.seed(seed, n*self.m)

        #sample wi from vMFs
        ## if self.vMFs_sampler is None:
        ##     self.vMFs_sampler = self.guiding_sampler.sampler.clone()
        ##     self.guiding_sampler_m.seed(seed, n)




        self.guiding_sampler_m.schedule_state()
        si, _ = self.guiding_sampler.sample_input(scene=scene, n=n, seed=seed)
        _, _, aov, KL_divergence = self.sample(scene, self.guiding_sampler.sampler, si, 0, True, sampler_m = self.guiding_sampler_m)
        residual = mi.Color3f(aov[-3:])
        return residual, KL_divergence

    def sample(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               medium: mi.Medium,
               active: mi.Bool,
               **kwargs):

        m = 1
        sampler_m = kwargs.get("sampler_m", None)
        if sampler_m is not None:
            m = self.m

        depth = mi.UInt32(0)
        eta = mi.Float(1)
        throughput = mi.Spectrum(1)
        valid_ray = mi.Mask((~mi.Bool(self.hide_emitters))
                            & dr.neq(scene.environment(), None))

        active = mi.Bool(active)                      # Active SIMD lanes

        prev_si = dr.zeros(mi.SurfaceInteraction3f)
        prev_bsdf_pdf = mi.Float(1.0)
        prev_bsdf_delta = mi.Bool(True)
        bsdf_ctx = mi.BSDFContext()

        if isinstance(ray, mi.SurfaceInteraction3f):
            si = ray
            bsdf = si.bsdf()
            #Assertion: there shouldn't be ANY specualr sample here assuming that the code gets here only when residual sampling
            assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        else:
            ray = mi.Ray3f(dr.detach(ray))
            si = scene.ray_intersect(ray,
                                     ray_flags=mi.RayFlags.All,
                                     coherent=dr.eq(depth, 0))
            bsdf = si.bsdf(ray)

        # ---------------------- Handle specular surfaces (if any) ----------------------

        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()

        # ---------------------- Eval LHS ----------------------
        pts, dirs, normals, albedo = self.extract_inputs(si)
        # print("pts nerad is differentiable?", dr.grad_enabled(pts))
        LHS = self.network.eval(pts, dirs, normals, albedo)
        # print("LHS nerad is differentiable?", dr.grad_enabled(LHS))
        # print("LHS---",LHS)
        # print("LHS shape---",LHS.Shape)
        # print("pts---",pts)
        LHS = dr.select(active & si.is_valid(), throughput*LHS, mi.Vector3f(0))

        # ---------------------- Direct emission ----------------------

        E = self.emitter_hit(scene, throughput, prev_si,
                             prev_bsdf_pdf, prev_bsdf_delta, si)

        if self.return_only_LHS:
            mask = valid_ray | (active & si.is_valid())
            LHS = dr.select(mask, E + LHS, 0)
            zero_vec = LHS*0
            return zero_vec, mask, [LHS.x, LHS.y, LHS.z, dr.select(mask, mi.Float(1), mi.Float(0)), zero_vec.x, zero_vec.y, zero_vec.z]

        pts_guiding,dirs_guiding,normals_guiding,roughness_guiding = self.extract_inputs_guiding(si)
        normalsIn = cartesianToSpherical_dr(normals_guiding)

        # guiding_pdf = self.guiding_network.eval_guiding_pdf(wi, pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding)) + 1e-10
        self.guiding_network.eval_vMFparam(pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding))

        if m > 1:
            indices = dr.arange(mi.UInt, 0, len(si.p[0]))
            indices = dr.repeat(indices, self.m)
            si = dr.gather(type(si), si, indices)
            prev_bsdf_delta = dr.gather(type(prev_bsdf_delta), prev_bsdf_delta, indices)
            prev_bsdf_pdf = dr.gather(type(prev_bsdf_pdf), prev_bsdf_pdf, indices)
            prev_si = dr.gather(type(si), prev_si, indices)
            throughput = dr.gather(type(throughput), throughput, indices)
            eta = dr.gather(type(eta), eta, indices)
            valid_ray = dr.gather(type(valid_ray), valid_ray, indices)
            LHS_extend = dr.gather(type(LHS),LHS,indices)
            bsdf = si.bsdf()
            sampler = sampler_m

        # ---------------------- Emitter sampling ----------------------

        active_next = si.is_valid()

        with dr.suspend_grad():
            with torch.no_grad():
                em_sample_result = self.sample_mis_emitter(
                    scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, m)


        # ------------------ Detached BSDF sampling -------------------

        with dr.suspend_grad():
            with torch.no_grad():
                bsdf_sample, bsdf_weight, ray, MIS_weight = self.mis_sample(
                    sampler, active, bsdf_ctx, si, bsdf, active_next, m)

        if m > 1:
            wi = ray.d
            # print("sample wi shape", dr.shape(wi))
            guiding_pdf = self.guiding_network.eval_vMFwi_m_autograd(wi, m)
            guiding_pdf = dr.select(dr.isnan(dr.norm(wi)), 0, guiding_pdf)

        # ------ Update loop variables based on current interaction ------

        throughput *= bsdf_weight
        eta *= bsdf_sample.eta
        valid_ray |= active & si.is_valid() & ~mi.has_flag(
            bsdf_sample.sampled_type, mi.BSDFFlags.Null)

        prev_si = si
        prev_bsdf_pdf = bsdf_sample.pdf
        prev_bsdf_delta = mi.has_flag(
            bsdf_sample.sampled_type, mi.BSDFFlags.Delta)

        # -------------------- Stopping criterion ---------------------

        depth[si.is_valid()] += 1
        active = active_next

        si = scene.ray_intersect(ray,
                                 ray_flags=mi.RayFlags.All,
                                 coherent=dr.eq(depth, 0))

        bsdf = si.bsdf(ray)

        # ---------------------- Handle specular surfaces (if any) ----------------------

        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()

        # ---------------------- Direct emission ----------------------

        bsdf_sample_result, mis_bsdf_sample_result = self.emitter_hit_guiding(
            scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si)

        # ---------------------- Eval RHS ----------------------
        with dr.suspend_grad():
            with torch.no_grad():
                pts, dirs, normals, albedo = self.extract_inputs(si)
                RHS_net = dr.select(active & si.is_valid(),
                                    self.network.eval(pts, -ray.d, normals, albedo), mi.Vector3f(0))
        coswi = dr.abs(bsdf_sample.wo.z)

        RHS = RHS_net * throughput + bsdf_sample_result * mis_bsdf_sample_result + em_sample_result
        RHS_direct = RHS_net * throughput + bsdf_sample_result
        RHS_NEE = RHS_net * throughput + bsdf_sample_result * mis_bsdf_sample_result
        if m>1:
            # RHS_direct[coswi>0] = RHS_direct/coswi
            RHS_direct = dr.select(coswi>1e-8, RHS_direct/coswi, RHS_direct/(1e-8))
            RHS_NEE = dr.select(coswi>1e-8,RHS_NEE/coswi,RHS_NEE/(1e-8))
            # RHS_direct_divcos = RHS_direct
            RHS_direct_divcos = RHS_NEE
            # residualL1 = dr.detach((dr.abs(LHS_extend / dr.pi - RHS_direct_divcos)))
            residualL1 = dr.detach(RHS_direct_divcos)
            Li_detach = dr.mean(residualL1)
            pluszeroLi = MIS_weight * (Li_detach + 1e-5/(4 *dr.pi)) / (1 + 1e-5)
            KL_divergence = -pluszeroLi * dr.log((guiding_pdf + 1e-5/(4 *dr.pi)) / (1 + 1e-5))
            # if(dr.any_nested(dr.isnan()))

        if m > 1:
            LHS_detach = dr.mean(dr.detach(LHS_extend))
            # print("LHS detach shape", dr.shape(LHS_detach))
            RHS_detach = Li_detach
        # ---------------------- Deal with repeat (if any) ----------------------
        if m > 1:

            RHS = dr.block_sum(RHS, self.m)/self.m
            RHS_noNee = dr.block_sum(RHS_direct,self.m)/self.m
            RHS_Nee = dr.block_sum(RHS_NEE,self.m)/self.m
            validity = dr.select(valid_ray, mi.Float(1), mi.Float(0))
            valid_ray_extend = valid_ray
            valid_ray = dr.block_sum(validity, self.m)>0

            RHS_noNee_extend = dr.mean(dr.detach(dr.gather(type(RHS_Nee),(RHS_Nee+1e-10)/(RHS+1e-10),indices)))
            RHS_Nee_extend = dr.mean(dr.detach(dr.gather(type(RHS_Nee),RHS_Nee,indices)))


        aov = dr.select(valid_ray, E + LHS, 0)
        rgb = dr.select(valid_ray, E + RHS, 0)

        residual = dr.select(valid_ray, self.residual_function.compute_loss(LHS, RHS), 0)
        if m > 1:
            KL_divergence_valid = dr.select(valid_ray_extend, KL_divergence, 0) * 1/32.0 #validity
            correctLHS= dr.detach(1.0 / (0.5*RHS_Nee_extend + 0.5*LHS_detach * RHS_noNee_extend+1e-10))
            aproxW = RHS_detach / (0.5*RHS_Nee_extend + 0.5*LHS_detach * RHS_noNee_extend+1e-10)

        if m==1:
            return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), residual.x, residual.y, residual.z]
        if m!=1:
            KL_divergence_correct = correctLHS * dr.select((aproxW + 1e-10)/ (dr.detach(guiding_pdf) + 1e-10)>=1, KL_divergence_valid, -KL_divergence_valid)
            return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), residual.x, residual.y, residual.z], KL_divergence_correct


    def extract_inputs(self, si):
        pts = si.p
        dirs = si.to_world(si.wi)
        normals = si.sh_frame.n
        normals = dr.select(dr.dot(dirs, normals)<0, -normals, normals)
        albedo = dr.detach(self.get_albedo_detached(si))
        return pts,dirs,normals,albedo

    def extract_inputs_guiding(self, si):
        pts = si.p
        dirs = si.to_world(si.wi)
        normals = si.sh_frame.n
        roughness = dr.select(si.bsdf().has_attribute("alpha"), si.bsdf().eval_attribute_1('alpha', si), 1.0)
        roughness = dr.select(si.bsdf().has_attribute("roughness"), si.bsdf().eval_attribute_1('roughness', si), roughness)
        return pts,dirs,normals,roughness

    def guiding_sample(self, sampler, active, bsdf_ctx, si, bsdf, active_next, m):

        urnd = sampler.next_1d()  # 现在 urnd 数量与 si 对齐
        uvrnd = sampler.next_2d()

        if m >1:
            guiding_res = self.guiding_network.sample_vMFparam_m(urnd, uvrnd, m)
        else:
            pts,dirs,normals,roughness = self.extract_inputs_guiding(si)
            normalsIn = cartesianToSpherical_dr(normals)
            guiding_res = self.guiding_network.sample_guiding_pdf(urnd, uvrnd, pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(roughness))
        wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)
        guiding_pdf = guiding_res.w

        bsdf_sample_guiding, bsdf_weight_guiding, ray_guiding = self.bsdf_samplewi_guiding(sampler, active, bsdf_ctx, si, bsdf, active_next, wi_world)
        bsdf_weight_guiding = dr.select(guiding_pdf>0,bsdf_weight_guiding/guiding_pdf, 0)
        bsdf_sample_guiding.pdf = guiding_pdf
        return bsdf_sample_guiding, bsdf_weight_guiding, ray_guiding

    def sample_guiding_emitter(self, scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, m):

        ds, em_weight, active_em = self.sample_emitter_guiding(
            scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
        wo_em = si.to_local(ds.d)
        bsdf_value_em, _ = bsdf.eval_pdf(bsdf_ctx, si, wo_em, active_em)
        guiding_emitter_pdf = self.guiding_network.eval_vMFwi_m(ds.d, m)

        mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, guiding_emitter_pdf.x))
        em_sample_result = throughput * mis_em * bsdf_value_em * em_weight
        return em_sample_result

    def emitter_hit_guiding(self, scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si):
        ds = mi.DirectionSample3f(scene, si=si, ref=prev_si)

        mis_em_hit = mis_weight(
            prev_bsdf_pdf,
            scene.pdf_emitter_direction(prev_si, ds, ~prev_bsdf_delta)
        )

        em_hit_result = throughput * ds.emitter.eval(si)
        return em_hit_result, mis_em_hit

    def mis_sample(self, sampler, active, bsdf_ctx, si, bsdf, active_next, m):
        if m > 1:
            assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        isDelta = mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)
        # sample guiding
        bsdfSamplingFraction = self.bsdfSamplingFraction
        with dr.suspend_grad():
            with torch.no_grad():
                #guiding
                urnd = sampler.next_1d()  # 现在 urnd 数量与 si 对齐
                uvrnd = sampler.next_2d()
                if m >1:
                    guiding_res = self.guiding_network.sample_vMFparam_m(urnd, uvrnd, m)
                else:
                    pts,dirs,normals,roughness = self.extract_inputs_guiding(si)
                    normalsIn = cartesianToSpherical_dr(normals)
                    guiding_res = self.guiding_network.sample_guiding_pdf(urnd, uvrnd, pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(roughness))
                wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)
                guiding_pdf = guiding_res.w
                woLocal = si.to_local(wi_world)
                guiding_sample_bsdf_eval, guiding_sample_bsdf_pdf = bsdf.eval_pdf(bsdf_ctx, si, si.to_local(wi_world), active)
                guiding_mis_pdf = ((1 - bsdfSamplingFraction) * guiding_pdf + (bsdfSamplingFraction) * guiding_sample_bsdf_pdf)
                mis_guiding = dr.select(guiding_mis_pdf>0, (1 - bsdfSamplingFraction) * guiding_pdf / guiding_mis_pdf, 0)
                guiding_sampled_type = +mi.BSDFFlags.GlossyReflection

                #bsdf
                bsdf_sample, bsdf_weight = bsdf.sample(bsdf_ctx, si,
                                               sampler.next_1d(),
                                               sampler.next_2d(),
                                               active_next)

                bsdf_sample_guiding_pdf = self.guiding_network.eval_vMFwi_m(si.to_world(bsdf_sample.wo), m)
                bsdf_mis_pdf = ((1 - bsdfSamplingFraction) * bsdf_sample_guiding_pdf + (bsdfSamplingFraction) * bsdf_sample.pdf)
                mis_bsdf = dr.select(bsdf_mis_pdf>0, (1 - bsdfSamplingFraction) * bsdf_sample_guiding_pdf / bsdf_mis_pdf, 0)
                bsdf_sampled_type = bsdf_sample.sampled_type


                # bsdf_weight[bsdf.sample.pdf > 0] = bsdf_val / bsdf.sample.pdf
                MISrnd = sampler.next_1d()

                outwi = dr.select(MISrnd > bsdfSamplingFraction, wi_world, si.to_world(bsdf_sample.wo))
                ray_mis = si.spawn_ray(outwi)

                outpdf = dr.select(MISrnd > bsdfSamplingFraction, guiding_mis_pdf, bsdf_mis_pdf)
                bsdf_eval_mis= dr.select(MISrnd > bsdfSamplingFraction, guiding_sample_bsdf_eval, bsdf_sample.pdf * bsdf_weight)

                MIS_weight = dr.select(MISrnd > bsdfSamplingFraction, mis_guiding, mis_bsdf)

                bsdf_sample_mis = mi.BSDFSample3f()
                bsdf_sample_mis.wo = si.to_local(outwi)
                bsdf_sample_mis.pdf = outpdf.x
                bsdf_sample_mis.eta = bsdf.eval_attribute_1('eta', si)
                bsdf_sample_mis.sampled_component = dr.select(MISrnd > bsdfSamplingFraction, -1, bsdf_sample.sampled_component)

                bsdf_sample_mis.sampled_type = dr.select(MISrnd > bsdfSamplingFraction, guiding_sampled_type, bsdf_sampled_type)
                bsdf_weight_mis = dr.select(outpdf.x>0, bsdf_eval_mis/outpdf.x, 0)
                samehemsphere = si.to_local(outwi).z * si.wi.z >=0
                bsdf_weight_mis = dr.select(samehemsphere, bsdf_weight_mis, 0)
                bsdf_sample_mis = dr.select(isDelta, bsdf_sample, bsdf_sample_mis)
                bsdf_weight_mis = dr.select(isDelta, bsdf_weight, bsdf_weight_mis)
                ray_mis = dr.select(isDelta, si.spawn_ray(si.to_world(bsdf_sample.wo)), ray_mis)
        return bsdf_sample_mis, bsdf_weight_mis, ray_mis, MIS_weight

    def sample_mis_emitter(self, scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, m):
        ds, em_weight, active_em = self.sample_emitter_guiding(
            scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
        wo_em = si.to_local(ds.d)
        bsdfSamplingFraction = self.bsdfSamplingFraction
        bsdf_value_em, bsdf_pdf_em = bsdf.eval_pdf(bsdf_ctx, si, wo_em, active_em)
        guiding_emitter_pdf = self.guiding_network.eval_vMFwi_m(ds.d, m)
        scatter_pdf = bsdfSamplingFraction * bsdf_pdf_em + guiding_emitter_pdf.x * (1 - bsdfSamplingFraction)

        mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, scatter_pdf))
        em_sample_result = throughput * mis_em * bsdf_value_em * em_weight
        # print("sample_guiding_emitter out")
        return em_sample_result
    def extract_outputs(self, si):
        wi=torch.empty(0, requires_grad=True)
        wipdf=torch.empty(0, requires_grad=True)
        Li=torch.empty(0, requires_grad=True)
        return wi,wipdf,Li

    def aov_names(self):
        return ["LHS.R", "LHS.G", "LHS.B", "LHS.a", "residual.x", "residual.y", "residual.z"]

    def to_string(self):
        return (
            "CombineIntegrator[\n"
            f"  guiding_network={self.guiding_network}\n"
            f"  guiding_residual_function={self.guiding_residual_function}\n"
            f"  network={self.network}\n"
            f"  residual_function={self.residual_function}\n"
            "]"
        )

    def traverse(self, callback):
        self.network.traverse(callback)
        self.guiding_network.traverse(callback)



    def trace_speculars(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               active: mi.Bool,
               prev_si: mi.SurfaceInteraction3f,
               prev_bsdf_pdf: mi.Float,
               prev_bsdf_delta: mi.Bool,
               valid_ray: mi.Bool,
               throughput: mi.Spectrum,
               eta: mi.Float
               ):
                #Implemented in the child Nerad Specular
        return ray, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta

    def is_specular(self, si):
            return si.is_valid() & False

    def sample_visualize_incident(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               medium: mi.Medium,
               active: mi.Bool,
               **kwargs):

        m = 1
        sampler_m = kwargs.get("sampler_m", None)
        if sampler_m is not None:
            m = self.m
        si_init = kwargs.get("si", None)
        if si_init is not None:
            pts_guiding,dirs_guiding,normals_guiding,roughness_guiding = self.extract_inputs_guiding(si_init)
            normalsIn = cartesianToSpherical_dr(normals_guiding)

            # guiding_pdf = self.guiding_network.eval_guiding_pdf(wi, pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding)) + 1e-10
            self.guiding_network.eval_vMFparam(pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding))
            self.guiding_network.eval_vMF_component(ray.d)
            # print("ray.d", dirs_guiding)
            vMFs = self.guiding_network.eval_vMFwi_m(ray.d, m)
            vMFcomponent = {}
            for i in range(8):
                vMFcomponent[i] = self.guiding_network.eval_single_vMF(i)
            vMF13 = mi.Vector3f(vMFcomponent[0].x, vMFcomponent[1].x, vMFcomponent[2].x)
            vMF46 = mi.Vector3f(vMFcomponent[3].x, vMFcomponent[4].x, vMFcomponent[5].x)
            vMF78 = mi.Vector3f(vMFcomponent[6].x, vMFcomponent[7].x, vMFs.x)

            # ---------------------- Eval LHS ----------------------
            pts, dirs, normals, albedo = self.extract_inputs(si_init)
            LHS = self.network.eval(pts, dirs, normals, albedo)
            # LHS = dr.select(si_init.is_valid(), mi.Spectrum(1)*LHS, mi.Vector3f(0))

            # ---------------------- Direct emission ----------------------

            # E_LHS = self.emitter_hit(scene, mi.Spectrum(1), dr.zeros(mi.SurfaceInteraction3f),
            #                     mi.Float(1.0), mi.Bool(True), si_init)


        depth = mi.UInt32(0)
        eta = mi.Float(1)
        throughput = mi.Spectrum(1)
        valid_ray = mi.Mask((~mi.Bool(self.hide_emitters))
                            & dr.neq(scene.environment(), None))

        active = mi.Bool(active)                      # Active SIMD lanes

        prev_si = dr.zeros(mi.SurfaceInteraction3f)
        prev_bsdf_pdf = mi.Float(1.0)
        prev_bsdf_delta = mi.Bool(True)
        bsdf_ctx = mi.BSDFContext()


        if isinstance(ray, mi.SurfaceInteraction3f):
            print("ray is SurfaceInteraction3f")
            si = ray
            bsdf = si.bsdf()
            #Assertion: there shouldn't be ANY specualr sample here assuming that the code gets here only when residual sampling
            assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        else:
            # print("ray is ray")
            ray = mi.Ray3f(dr.detach(ray))
            # ray_init = dr.detach(ray)
            si = scene.ray_intersect(ray,
                                     ray_flags=mi.RayFlags.All,
                                     coherent=dr.eq(depth, 0))
            bsdf = si.bsdf(ray)

        # ---------------------- Handle specular surfaces (if any) ----------------------

        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()

        # # ---------------------- Eval LHS ----------------------
        # pts, dirs, normals, albedo = self.extract_inputs(si)
        # LHS = self.network.eval(pts, dirs, normals, albedo)
        # LHS = dr.select(active & si.is_valid(), throughput*LHS, mi.Vector3f(0))

        # # ---------------------- Direct emission ----------------------

        E = self.emitter_hit(scene, throughput, prev_si,
                             prev_bsdf_pdf, prev_bsdf_delta, si)

        if self.return_only_LHS:
            mask = valid_ray | (active & si.is_valid())
            LHS = dr.select(mask, E + LHS, 0)
            zero_vec = LHS*0
            return zero_vec, mask, [LHS.x, LHS.y, LHS.z, dr.select(mask, mi.Float(1), mi.Float(0)), zero_vec.x, zero_vec.y, zero_vec.z]
        # ---------------------- repeat (if requested) ----------------------
        pts_guiding,dirs_guiding,normals_guiding,roughness_guiding = self.extract_inputs_guiding(si)
        normalsIn = cartesianToSpherical_dr(normals_guiding)
        self.guiding_network.eval_vMFparam(pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding))

        if m > 1:
            indices = dr.arange(mi.UInt, 0, len(si.p[0]))
            indices = dr.repeat(indices, self.m)
            si = dr.gather(type(si), si, indices)
            prev_bsdf_delta = dr.gather(type(prev_bsdf_delta), prev_bsdf_delta, indices)
            prev_bsdf_pdf = dr.gather(type(prev_bsdf_pdf), prev_bsdf_pdf, indices)
            prev_si = dr.gather(type(si), prev_si, indices)
            throughput = dr.gather(type(throughput), throughput, indices)
            eta = dr.gather(type(eta), eta, indices)
            valid_ray = dr.gather(type(valid_ray), valid_ray, indices)
            LHS_extend = dr.gather(type(LHS),LHS,indices)

            bsdf = si.bsdf()
            sampler = sampler_m
        # ---------------------- Emitter sampling ----------------------

        active_next = si.is_valid()

        # em_sample_result = self.sample_emitter(
        #     scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
        with dr.suspend_grad():
            with torch.no_grad():
                em_sample_result = self.sample_guiding_emitter(
                    scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, m)


        # em_sample_result = self.sample_guiding_emitter(
        #     scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)

        # ------------------ Detached BSDF sampling -------------------

        # bsdf_sample, bsdf_weight, ray = self.bsdf_sample(
        #     sampler, active, bsdf_ctx, si, bsdf, active_next)
        with dr.suspend_grad():
            with torch.no_grad():
                bsdf_sample, bsdf_weight, ray = self.guiding_sample(
                    sampler, active, bsdf_ctx, si, bsdf, active_next, m)

        # bsdf_sample, bsdf_weight, ray = self.guiding_sample(
        #             sampler, active, bsdf_ctx, si, bsdf, active_next)

        # ------ Update loop variables based on current interaction ------

        throughput *= bsdf_weight
        eta *= bsdf_sample.eta
        valid_ray |= active & si.is_valid() & ~mi.has_flag(
            bsdf_sample.sampled_type, mi.BSDFFlags.Null)

        prev_si = si
        prev_bsdf_pdf = bsdf_sample.pdf
        prev_bsdf_delta = mi.has_flag(
            bsdf_sample.sampled_type, mi.BSDFFlags.Delta)

        # -------------------- Stopping criterion ---------------------

        depth[si.is_valid()] += 1
        active = active_next

        si = scene.ray_intersect(ray,
                                 ray_flags=mi.RayFlags.All,
                                 coherent=dr.eq(depth, 0))

        bsdf = si.bsdf(ray)

        # ---------------------- Handle specular surfaces (if any) ----------------------

        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()

        # ---------------------- Direct emission ----------------------

        bsdf_sample_result, mis_bsdf_sample_result = self.emitter_hit_guiding(
            scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si)

        # ---------------------- Eval RHS ----------------------
        with dr.suspend_grad():
            with torch.no_grad():
                pts, dirs, normals, albedo = self.extract_inputs(si)
                RHS_net = dr.select(active & si.is_valid(),
                                    self.network.eval(pts, -ray.d, normals, albedo), mi.Vector3f(0))

        RHS = RHS_net * throughput + bsdf_sample_result * mis_bsdf_sample_result + em_sample_result
        RHS_direct = RHS_net * throughput + bsdf_sample_result

        coswi = bsdf_sample.wo.z
        RHS_direct[coswi>0] = RHS_direct/coswi
        RHS_direct_divcos = RHS_direct
        residualL1 = dr.detach((dr.abs(LHS / dr.pi - RHS_direct_divcos)))
        # residualL1 = dr.detach((dr.abs(LHS  - RHS_direct)))
        Li_detach = dr.mean(residualL1)

        # ---------------------- Deal with repeat (if any) ----------------------
        aov = dr.select(valid_ray, LHS, 0)
        # rgb = dr.select(valid_ray, E + RHS, 0)
        rgb = dr.select(valid_ray, E, 0)


        # coswi = bsdf_sample.wo.z
        # # Li_detach[coswi>0] = Li_detach/coswi
        # residualL1 = dr.detach((dr.abs(LHS * coswi / dr.pi - RHS)))

        # return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), residualL1.x, residualL1.y, residualL1.z], vMF13, vMF46, vMF78
        return rgb, valid_ray, [aov.x, aov.y, aov.z, mi.Float(1), residualL1.x, residualL1.y, residualL1.z], vMF13, vMF46, vMF78


    def sample_visualize(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               medium: mi.Medium,
               active: mi.Bool,
               **kwargs):

        m = 1
        sampler_m = kwargs.get("sampler_m", None)
        if sampler_m is not None:
            m = self.m
        si_init = kwargs.get("si", None)
        if si_init is not None:
            pts_guiding,dirs_guiding,normals_guiding,roughness_guiding = self.extract_inputs_guiding(si_init)
            normalsIn = cartesianToSpherical_dr(normals_guiding)

            # guiding_pdf = self.guiding_network.eval_guiding_pdf(wi, pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding)) + 1e-10
            self.guiding_network.eval_vMFparam(pts_guiding, warp_direction_for_sh(dirs_guiding), normalsIn, None, warp_roughness_for_ob(roughness_guiding))
            self.guiding_network.eval_vMF_component(ray.d)
            # print("ray.d", dirs_guiding)
            vMFs = self.guiding_network.eval_vMFwi_m(ray.d, m)
            vMFcomponent = {}
            for i in range(8):
                vMFcomponent[i] = self.guiding_network.eval_single_vMF(i)
            vMF13 = mi.Vector3f(vMFcomponent[0].x, vMFcomponent[1].x, vMFcomponent[2].x)
            vMF46 = mi.Vector3f(vMFcomponent[3].x, vMFcomponent[4].x, vMFcomponent[5].x)
            vMF78 = mi.Vector3f(vMFcomponent[6].x, vMFcomponent[7].x, vMFs.x)

            # ---------------------- Eval LHS ----------------------
            pts, dirs, normals, albedo = self.extract_inputs(si_init)
            LHS = self.network.eval(pts, dirs, normals, albedo)
            # LHS = dr.select(si_init.is_valid(), mi.Spectrum(1)*LHS, mi.Vector3f(0))

            # ---------------------- Direct emission ----------------------

            # E_LHS = self.emitter_hit(scene, mi.Spectrum(1), dr.zeros(mi.SurfaceInteraction3f),
            #                     mi.Float(1.0), mi.Bool(True), si_init)
            coswi = si_init.to_local(ray.d).z


        bsdf_ctx = mi.BSDFContext()
        woLocal = si_init.to_local(ray.d)
        woWorld = ray.d
        bsdf_val, bsdf_pdf, bsdf_sample, bsdf_weight = si_init.bsdf().eval_pdf_sample(bsdf_ctx, si_init,
                                                                            woLocal,
                                                                            sampler.next_1d(),
                                                                            sampler.next_2d(),
                                                                            True)
        bsdf_weight = dr.select(bsdf_pdf>0, bsdf_val / (vMFs.x * 0.5 + bsdf_pdf * 0.5), 0)
        # print("bsdf_weight shape", dr.shape(bsdf_weight), dr.shape(bsdf_pdf))
        bsdf_sample.wo = woLocal

        depth = mi.UInt32(0)
        eta = bsdf_sample.eta
        # throughput = mi.Spectrum(1)
        throughput = bsdf_weight
        valid_ray = mi.Mask((~mi.Bool(self.hide_emitters))
                            & dr.neq(scene.environment(), None))

        active = mi.Bool(active)                      # Active SIMD lanes

        # prev_si = dr.zeros(mi.SurfaceInteraction3f)
        prev_si =si_init
        # prev_bsdf_pdf = mi.Float(1.0)
        # prev_bsdf_pdf = vMFs.x
        prev_bsdf_pdf = bsdf_pdf
        prev_bsdf_delta = mi.Bool(False)
        # bsdf_ctx = mi.BSDFContext()


         # ---------------------- Emitter sampling ----------------------

        active_next = True

        # em_sample_result = self.sample_emitter(
        #     scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
        # with dr.suspend_grad():
        #     with torch.no_grad():
        #         em_sample_result = self.sample_guiding_emitter(
        #             scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, m)


        if isinstance(ray, mi.SurfaceInteraction3f):
            print("ray is SurfaceInteraction3f")
            si = ray
            bsdf = si.bsdf()
            #Assertion: there shouldn't be ANY specualr sample here assuming that the code gets here only when residual sampling
            assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        else:
            # print("ray is ray")
            ray = mi.Ray3f(dr.detach(ray))
            # ray_init = dr.detach(ray)
            si = scene.ray_intersect(ray,
                                     ray_flags=mi.RayFlags.All,
                                     coherent=dr.eq(depth, 0))
            bsdf = si.bsdf(ray)

        # ---------------------- Handle specular surfaces (if any) ----------------------

        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()


        # ---------------------- Direct emission ----------------------
        bsdf_sample_result, mis_bsdf_sample_result = self.emitter_hit_guiding(
            scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si)
        # ---------------------- Eval LHS ----------------------
        with dr.suspend_grad():
            with torch.no_grad():
                pts, dirs, normals, albedo = self.extract_inputs(si)
                RHS_net = dr.select(active & si.is_valid(),
                                    self.network.eval(pts, -ray.d, normals, albedo), mi.Vector3f(0))
        RHS_direct = RHS_net + bsdf_sample_result / throughput
        RHS_NEE = RHS_net * throughput + bsdf_sample_result * mis_bsdf_sample_result
        RHS_direct_divcos = dr.select(abs(coswi)>0, RHS_NEE, RHS_NEE)

        residualL1 = dr.detach((dr.abs(LHS / dr.pi - RHS_direct_divcos)))

        # ---------------------- Deal with repeat (if any) ----------------------
        # aov = dr.select(valid_ray, LHS, 0)
        aov = RHS_net
        residual =RHS_direct
        bsdfpdf = mi.Vector3f(bsdf_pdf)
        bsdfval = mi.Vector3f(bsdf_val)
        bsdfval_guiding = mi.Vector3f(dr.select(bsdf_pdf>0, bsdf_val/vMFs.x, bsdf_val))
        #bsdf_val_pdf = mi.Vector3f(bsdf_weight) #bsdf_weight[bsdf_pdf>0] = bsdf_val / bsdf_pdf这个表达式有问题！
        bsdf_val_pdf = mi.Vector3f(dr.select(bsdf_pdf>0, bsdf_val/bsdf_pdf, bsdf_val))
        rgbNee = mi.Vector3f(RHS_net * bsdf_val_pdf)
        return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), residual.x, residual.y, residual.z],\
            vMF13, vMF46, vMF78, bsdfpdf, bsdfval,bsdfval_guiding, bsdf_val_pdf,rgbNee
        # return rgb, dr.eq(mi.Float(1), mi.Float(1)), [aov.x, aov.y, aov.z, mi.Float(1), residual.x, residual.y, residual.z], vMF13, vMF46, vMF78
