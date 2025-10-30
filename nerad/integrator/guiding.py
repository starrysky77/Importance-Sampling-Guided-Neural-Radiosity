import drjit as dr
import mitsuba as mi
import torch
import torch.nn as nn
import numpy as np

from nerad.integrator import register_integrator
from nerad.loss import LossFucntion
from nerad.mitsuba_wrapper import wrapper_registry
from nerad.model.guiding_sampler import GuidingSampler, GuidingInputSample, GuidingOutputSample, GuidingInputSurfaceInteraction
from nerad.texture.dictionary import MiDictionary
from mytorch.utils.profiling_utils import counter_profiler
from nerad.utils.render_utils import mis_weight

from .path import MyPathTracer
from math import pi as PI
from dataclasses import dataclass
M_2PI = mi.Float(6.28318530717958647693)

import os
from functools import partial
from pathlib import Path
# import numpy as np
# from plyfile import PlyData, PlyElement

# @dr.wrap_ad(source='drjit', target='torch')
@dataclass
class pdfValue:
    pdf: mi.Vector1f

# @dr.wrap_ad(source='drjit', target='torch')
@dataclass
class wiSample:
    wi: mi.Vector3f
    pdf: mi.Vector1f

def check_tensor_type(tensor):
    if dr.is_tensor_v(tensor):
        return "drjit Tensor"
    elif isinstance(tensor, torch.Tensor):
        return "torch Tensor"
    else:
        return "Unknown Type"

def warp_direction_for_sh(wo):
    return 0.5*(wo+1)

def warp_roughness_for_ob(roughness):
    return 1-dr.exp(-roughness)

def softmax_acti(x):
    # 获取每一行的最大值 (手动沿轴操作)
    x_max = dr.max(x) # 沿每一行取最大值并广播
    res = dr.block_sum(x[..., 1], 8)

    print("res-----", res)
    print("x.shape-----", x.shape)
    print("x_max-----", x_max)
    print("x[..., 1]-----", x[..., 1])
    print("x----", x)
    exp_x = dr.exp(x[..., 1] - x_max)                    # 防止数值溢出
    return exp_x / dr.repeat(dr.sum(exp_x[..., 1]), x.shape[1])  # 每行求和并广播

def sigmoid_acti(x):
    return 1.0 / (1.0 + dr.exp(-x))

def cartesianToSpherical_dr(v: mi.Vector3f) -> mi.Vector2f:
    vn = dr.normalize(v)
    epsilon = 1e-6
    safe_vn_z = dr.clip(vn.z, -1.0, 1.0)
    acos = dr.acos(safe_vn_z)
    theta = acos
    atan = dr.atan2(vn.y, vn.x)
    phi = dr.select(atan < 0, atan + dr.two_pi, atan)
    return mi.Vector2f(theta / dr.pi, phi / dr.two_pi)

def sphericalToCartesian_dr(vec2_tensor):
    theta = vec2_tensor.x * dr.pi
    phi = vec2_tensor.y * dr.two_pi

    # 计算x, y, z
    x = dr.sin(theta) * dr.cos(phi)
    y = dr.sin(theta) * dr.sin(phi)
    z = dr.cos(theta)

    # 沿第二维度堆叠，输出形状为(N, 3)
    return mi.Vector3f(x, y, z)

def sphericalToCartesian(vec2_tensor):
    theta = vec2_tensor[..., 0] * PI
    phi = vec2_tensor[..., 1] * M_2PI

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

@register_integrator("NPM")
class Guiding(MyPathTracer, nn.Module):
    def __init__(self, props: mi.Properties):
        nn.Module.__init__(self)
        MyPathTracer.__init__(self, props)
        self.guiding_sampler = None
        self.guiding_sampler_m = None
        self.guiding_residual_function = None #Loss function
        self.guiding_network = None
        self.vMFs_sampler = None
        self.m = 1
        self.num_functions =8 #vMFnum

    def guiding_init(
        self,
        guiding_residual_function: LossFucntion,
        function: str,
        kwargs: MiDictionary,
    ):
        self.guiding_residual_function = guiding_residual_function
        self.guiding_network = wrapper_registry.build(function, kwargs)

    def get_albedo_detached(self, si):
        with dr.suspend_grad():
            with torch.no_grad():
                reflect = si.bsdf().eval_diffuse_reflectance(si)
        return reflect

    def compute_residual(self, scene, n, seed):
        if self.guiding_sampler is None:
            self.guiding_sampler = GuidingSampler(scene, no_specular_samples=True)
            # assert self.m != 0 一个采样点只发一根光线
            self.guiding_sampler_m = self.guiding_sampler.sampler.clone()
            self.guiding_sampler_m.seed(seed, n)

        self.guiding_sampler_m.schedule_state()
        samp_in, samp_out, sI = self.guiding_sampler.sample_nn_si(scene, self.guiding_network, n, seed)

        KL_divergence = self.samplewi(scene, self.guiding_sampler.sampler, sI, samp_out, 0,True, sampler_m = self.guiding_sampler_m)

        return KL_divergence

    # @dr.wrap_ad(source='drjit', target='torch')
    def samplewi(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               SI: GuidingInputSurfaceInteraction,
               samp_out: GuidingOutputSample,
               medium: mi.Medium,
               active: mi.Bool,
               **kwargs
               ):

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

        si = SI.SurfaceInteraction

        # if isinstance(si, mi.SurfaceInteraction3f):
        #     # si = ray
        #     bsdf = si.bsdf()
        #     #Assertion: there shouldn't be ANY specualr sample here assuming that the code gets here only when residual sampling
        #     assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        # else:
        #     ray = mi.Ray3f(dr.detach(ray))
        #     si = scene.ray_intersect(ray,
        #                              ray_flags=mi.RayFlags.All,
        #                              coherent=dr.eq(depth, 0))
        #     bsdf = si.bsdf(ray)
        # ---------------------- Handle specular surfaces (if any) ----------------------
        assert (dr.none(mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.Delta)))
        si, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta = self.trace_speculars(scene, sampler, si, active, prev_si, prev_bsdf_pdf, prev_bsdf_delta, valid_ray, throughput, eta)
        bsdf = si.bsdf()


        # ---------------------- Eval vMF ----------------------
        wi = dr.detach(sphericalToCartesian_dr(samp_out.wi))
        wipdf = dr.detach(samp_out.wi_pdf)+0.00001
        Li = dr.detach(samp_out.Li.x + samp_out.Li.y + samp_out.Li.z) / 3.0
        valid = samp_out.valid

        pts, dirs, normals = self.extract_inputs(si)
        normalsIn = cartesianToSpherical_dr(normals)
        roughness = pts.x * 0 + 1.0

        self.guiding_network.eval_vMFparam(pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(roughness))

        guiding_pdf = self.guiding_network.eval_vMFwi_autograd(wi)

        pluspdf = dr.select(guiding_pdf>0,guiding_pdf,0.00001)

        KL_divergence = -(Li / wipdf * dr.log(pluspdf))/256.0
        # KL_divergence = eval_vMFwi_autograd

        valid_KL = dr.select(valid, KL_divergence, 0.0)

        return valid_KL

    def sample(self,
               scene: mi.Scene,
               sampler: mi.Sampler,
               ray: mi.Ray3f,
               medium: mi.Medium,
               active: mi.Bool,
               **kwargs):
        # print("guiding sampler", sampler)
        ray = mi.Ray3f(dr.detach(ray))
        depth = mi.UInt32(0)
        eta = mi.Float(1)
        result = mi.Spectrum(0)
        throughput = mi.Spectrum(1)
        valid_ray = mi.Mask((~mi.Bool(self.hide_emitters))
                            & dr.neq(scene.environment(), None))

        active = mi.Bool(active)                      # Active SIMD lanes

        # Variables caching information from the previous bounce
        prev_si = dr.zeros(mi.SurfaceInteraction3f)
        prev_bsdf_pdf = mi.Float(1.0)
        prev_bsdf_delta = mi.Bool(True)
        bsdf_ctx = mi.BSDFContext()

        # Record the following loop in its entirety
        loop = mi.Loop(name="GuidingPathTracer",
                       state=lambda: (sampler, ray, throughput, result,
                                      eta, depth, valid_ray, prev_si, prev_bsdf_pdf,
                                      prev_bsdf_delta, active))

        # Specify the max. number of loop iterations (this can help avoid
        # costly synchronization when when wavefront-style loops are generated)
        # loop.set_max_iterations(self.max_depth)
        loop.set_max_iterations(22)

        bsdfSamplingFraction = 0.5
        while loop(active):
            # Compute a surface interaction that tracks derivatives arising
            # from differentiable shape parameters (position, normals, etc.)
            # In primal mode, this is just an ordinary ray tracing operation.

            si = scene.ray_intersect(ray,
                                     ray_flags=mi.RayFlags.All,
                                     coherent=dr.eq(depth, 0))
            #
            pts, dirs, normals = self.extract_inputs(si)
            normalsIn = cartesianToSpherical_dr(normals)
            roughness = pts.x * 0 + 1.0
            self.guiding_network.eval_vMFparam(pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(roughness))

            # Get the BSDF, potentially computes texture-space differentials
            # BSDF Guiding MIS
            bsdf = si.bsdf(ray)

            # ---------------------- Direct emission ----------------------

            em_hit_result = self.emitter_hit(
                scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si)
            result += em_hit_result

            # em_hit_result = self.emitter_hit_noNEE(
            #     scene, throughput, prev_si, prev_bsdf_pdf, prev_bsdf_delta, si)
            # result += em_hit_result

            # ---------------------- Emitter sampling ----------------------

            # Should we continue tracing to reach one more vertex?
            active_next = (depth + 1 < self.max_depth) & si.is_valid()

            # em_sample_result = self.sample_emitter(
            #     scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
            # result += em_sample_result

            # em_sample_result = self.sample_emitter(
            #     scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
            # bsadmis_dirLight = em_sample_result

            #guiding mis
            # print("guiding mis")
            with dr.suspend_grad():
                with torch.no_grad():
                    ds, em_weight, active_em = self.sample_emitter_guiding(
                        scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
                    wo_em = si.to_local(ds.d)
                    bsdf_value_em, bsdf_pdf_em = bsdf.eval_pdf(bsdf_ctx, si, wo_em, active_em)

                    guiding_emitter_pdf = self.guiding_network.eval_vMFwi(ds.d)

                    mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, guiding_emitter_pdf.x))
                    em_sample_result = throughput * mis_em * bsdf_value_em * em_weight
                    result += em_sample_result

             # ------------------ Detached BSDF sampling -------------------
            bsdf_sample, bsdf_weight, ray = self.bsdf_sample(
                sampler, active, bsdf_ctx, si, bsdf, active_next)
            with dr.suspend_grad():
                with torch.no_grad():
                    urnd = sampler.next_1d()
                    uvrnd = sampler.next_2d()

                    guiding_res = self.guiding_network.sample_vMFparam(urnd, uvrnd)
                    wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)

                    guiding_pdf = guiding_res.w


                    bsdf_sample_guiding, bsdf_weight_guiding, ray_guiding = self.bsdf_samplewi_guiding(sampler, active, bsdf_ctx, si, bsdf, active_next, wi_world)
                    bsdf_weight_guiding[guiding_pdf>0] = bsdf_weight_guiding / guiding_pdf

                    bsdf_sample_guiding.pdf = guiding_pdf

            useguiding = si.is_valid() & ~self.is_specular(si) & ~mi.has_flag(bsdf_sample.sampled_type, mi.BSDFFlags.Delta)


            ray = dr.select(useguiding, ray_guiding, ray)
            bsdf_sample = dr.select(useguiding, bsdf_sample_guiding, bsdf_sample)
            # bsdf_weight = dr.select(useguiding, bsdf_weight_guiding, bsdf_weight)
            bsdf_weight = dr.select(useguiding, bsdf_weight_guiding, bsdf_weight)

            # ------ Update loop variables based on current interaction ------

            throughput *= bsdf_weight
            eta *= bsdf_sample.eta
            valid_ray |= active & si.is_valid() & ~mi.has_flag(
                bsdf_sample.sampled_type, mi.BSDFFlags.Null)

            # Information about the current vertex needed by the next iteration
            prev_si = si
            prev_bsdf_pdf = bsdf_sample.pdf
            prev_bsdf_delta = mi.has_flag(
                bsdf_sample.sampled_type, mi.BSDFFlags.Delta)

            # -------------------- Stopping criterion ---------------------



            depth[si.is_valid()] += 1
            # Don't run another iteration if the throughput has reached zero
            throughput_max = dr.max(throughput)
            rr_prob = dr.minimum(throughput_max * eta**2, .95)
            # rr_active = depth >= self.rr_depth
            rr_active = depth >= 5
            rr_continue = sampler.next_1d() < rr_prob
            throughput[rr_active] *= dr.rcp(dr.detach(rr_prob))
            active = active_next & (
                ~rr_active | rr_continue) & dr.neq(throughput_max, 0)

        aov = [depth] if self.return_depth else []
        if counter_profiler.enabled:
            counter_profiler.record("integrator.depth", np.array(depth).tolist())
        aov = dr.select(valid_ray, result, 0)
        rgb = dr.select(valid_ray, result, 0)
        return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), result.x, result.y, result.z]

    def aov_names(self):
        return ["LHS.R", "LHS.G", "LHS.B", "LHS.a", "residual.x", "residual.y", "residual.z"]

    def to_string(self):
        return (
            "GuidingIntegrator[\n"
            f"  guiding_network={self.guiding_network}\n"
            f"  guiding_residual_function={self.guiding_residual_function}\n"
            "]"
        )

    def extract_inputs(self, si):
        pts = si.p
        dirs = si.to_world(si.wi)
        normals = si.sh_frame.n
        # normals = dr.select(dr.dot(dirs, normals)<0, -normals, normals)
        return pts,dirs,normals

    def traverse(self, callback):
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

    def MIS_sampling(self, sampler, active, bsdf_ctx, si, bsdf, active_next, bsdfSamplingFraction):
        MISrnd = sampler.next_1d()
        # mis_bsdf_sample.wo = dr.select(MISrnd > bsdfSamplingFraction, si.to_loacl(wi_world), mis_bsdf_sample.wo)
        #bsdf
        bsdf_sample, bsdf_weight = bsdf.sample(bsdf_ctx, si,
                                               sampler.next_1d(),
                                               sampler.next_2d(),
                                               active_next)
        ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
        bsdf_sample_guiding_pdf = self.guiding_network.eval_vMFwi(si.to_world(bsdf_sample.wo))
        bsdf_sample.pdf =  ((1 - bsdfSamplingFraction) * bsdf_sample_guiding_pdf.x + (bsdfSamplingFraction) * bsdf_sample.pdf)
        # wo = si.to_local(ray.d)
        bsdf_val, _ = bsdf.eval_pdf(bsdf_ctx, si, bsdf_sample.wo, active)
        bsdf_weight[bsdf_sample.pdf > 0] = bsdf_val / bsdf_sample.pdf

        #guiding
        urnd = sampler.next_1d()
        uvrnd = sampler.next_2d()
        guiding_res = self.guiding_network.sample_vMFparam(urnd, uvrnd)
        wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)
        guiding_pdf = guiding_res.w
        bsdf_sample_guiding, bsdf_weight_guiding, ray_guiding = self.bsdf_samplewi_guiding(sampler, active, bsdf_ctx, si, bsdf, active_next, wi_world)
        # bsdf_weight_guiding[guiding_pdf>0] = bsdf_weight_guiding / guiding_pdf
        guiding_sample_bsdf_eval, guiding_sample_bsdf_pdf = bsdf.eval_pdf(bsdf_ctx, si, si.to_local(wi_world), active)
        bsdf_sample_guiding.pdf = ((1 - bsdfSamplingFraction) * guiding_pdf + (bsdfSamplingFraction) * guiding_sample_bsdf_pdf)
        bsdf_weight_guiding[bsdf_sample_guiding.pdf > 0] = guiding_sample_bsdf_eval / bsdf_sample_guiding.pdf

        ray = dr.select(MISrnd > bsdfSamplingFraction, ray_guiding, ray)
        bsdf_sample = dr.select(MISrnd > bsdfSamplingFraction, bsdf_sample_guiding, bsdf_sample)
        bsdf_weight = dr.select(MISrnd > bsdfSamplingFraction, bsdf_weight_guiding, bsdf_weight)
        return bsdf_sample, bsdf_weight, ray

    def MIS_NEE(self, scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next, bsdfSamplingFraction):
        ds, em_weight, active_em = self.sample_emitter_guiding(
                        scene, sampler, throughput, bsdf_ctx, si, bsdf, active_next)
        wo_em = si.to_local(ds.d)
        bsdf_value_em, bsdf_pdf_em = bsdf.eval_pdf(bsdf_ctx, si, wo_em, active_em)

        guiding_emitter_pdf = self.guiding_network.eval_vMFwi(ds.d)
        # bsdf_emitter_pdf = bsdf.pdf(bsdf_ctx, si, wo_em, active_em)
        mis_pdf = ((1 - bsdfSamplingFraction) * guiding_emitter_pdf.x + (bsdfSamplingFraction) * bsdf_pdf_em)
        mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, mis_pdf))
        em_sample_result = throughput * mis_em * bsdf_value_em * em_weight
        # result += em_sample_result
        return em_sample_result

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

            no_sense = mi.Vector3f(0.5,0.5,0.5)

            valid_ray = mi.Mask((~mi.Bool(self.hide_emitters))
                                & dr.neq(scene.environment(), None))
            rgb = dr.select(valid_ray, no_sense, 0)
            aov = dr.select(valid_ray, no_sense, 0)
            residual = dr.select(valid_ray, no_sense, 0)


        return rgb, valid_ray, [aov.x, aov.y, aov.z, dr.select(valid_ray, mi.Float(1), mi.Float(0)), residual.x, residual.y, residual.z], vMF13, vMF46, vMF78
        # return rgb, dr.eq(mi.Float(1), mi.Float(1)), [aov.x, aov.y, aov.z, mi.Float(1), residual.x, residual.y, residual.z], vMF13, vMF46, vMF78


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
