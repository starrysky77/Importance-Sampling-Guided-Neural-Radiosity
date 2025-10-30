import drjit as dr
import mitsuba as mi
import torch
import os
from pathlib import Path

from dataclasses import dataclass
from nerad.model.position_sampler import PositionSampler
from nerad.integrator.path import MyPathTracer
from functools import partial
from nerad.utils.render_utils import mis_weight

@dataclass
class GuidingInputSampleOriginal:
    position: mi.Vector3f = None
    wo: mi.Vector3f = None
    wo_pdf: mi.Vector1f = None
    normal: mi.Vector3f = None
    roughness: mi.Vector1f = None
    albedo: mi.Vector3f = None

@dataclass
class GuidingOutputSampleOriginal:
    wi: mi.Vector3f = None
    Li: mi.Vector3f = None
    wi_pdf: mi.Vector1f = None
    bsdf_cos_term: mi.Vector3f = None
    Li_scaled: mi.Vector1f = None
    valid = None

@dataclass
class GuidingInputSample:
    position: mi.Vector3f = None
    wo: mi.Vector3f = None
    wo_pdf: mi.Vector1f = None
    normal: mi.Vector2f = None
    roughness: mi.Vector1f = None

@dataclass
class GuidingInputSurfaceInteraction:
    SurfaceInteraction: mi.SurfaceInteraction3f = None
    valid : mi.Mask= None

@dataclass
class GuidingOutputSample:
    wi: mi.Vector2f = None
    Li: mi.Vector3f = None
    wi_pdf: mi.Vector1f = None
    Li_scaled: mi.Vector1f = None
    valid : mi.Mask= None

class GuidingSampler:
    def __init__(self, scene, no_specular_samples=True, nerad_network=None, position_sampler=None) -> None:
        self.sampler = mi.load_dict({'type': 'independent'})
        self.nerad_network = nerad_network

        self.path_tracer = mi.load_dict({
            "type": "mypath",
            "config": {
                "type": "dict",
                "hide_emitters": False,
                "return_depth": False,
                "max_depth": 22,
                "rr_depth": 5,
            }
        })

        if position_sampler == None:
            self.position_sampler = PositionSampler(scene, no_specular_samples)
        else:
            self.position_sampler = position_sampler

    def sample_original(self, scene, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSampleOriginal, GuidingOutputSampleOriginal]:
        # Calculate Input Samples
        samp_in_orig = GuidingInputSample()

        self.sampler.set_sample_count(n)
        self.sampler.seed(seed, n)

        self.sampler.schedule_state()
        dr.eval()

        if not use_common_position_sampler:
            pos_sampler_seed = seed * 8
            if pos_sampler_seed == seed:
                pos_sampler_seed += 1
            self.position_sampler.update(scene, n, pos_sampler_seed)

        active = self.position_sampler.active_samples
        si = self.position_sampler.si_samples

        samp_in_orig.position = si.p
        samp_in_orig.wo = si.to_world(si.wi)
        samp_in_orig.wo_pdf = self.position_sampler.si_prob_samples

        samp_in_orig.normal = si.sh_frame.n

        # TODO: Implement Roughness Sampling
        samp_in_orig.roughness = si.p.x * 0 + 1.0
        # samp_in_orig.roughness = si.p[:,0] + 1.0
        # samp_in_orig.roughness = 1.0

        with dr.suspend_grad():
            with torch.no_grad():
                reflect = si.bsdf().eval_diffuse_reflectance(si)
        albedo = dr.detach(reflect)
        samp_in_orig.albedo = albedo

        # Tile the samples
        if sample_per_pos > 1:
            samp_in_orig.position = dr.tile(samp_in_orig.position, sample_per_pos)
            samp_in_orig.wo = dr.tile(samp_in_orig.wo, sample_per_pos)
            samp_in_orig.wo_pdf = dr.tile(samp_in_orig.wo_pdf, sample_per_pos)
            samp_in_orig.normal = dr.tile(samp_in_orig.normal, sample_per_pos)
            samp_in_orig.roughness = dr.tile(samp_in_orig.roughness, sample_per_pos)
            active = dr.tile(active, sample_per_pos)
            shape = dr.tile(shape, sample_per_pos)

        # Calculate Output Reference Samples
        samp_out_orig = GuidingOutputSample()

        # Sample BSDF
        bsdf_rnd1 = self.sampler.next_1d(active)
        bsdf_rnd2 = self.sampler.next_2d(active)
        bsdf_sample, bsdf_eval = si.shape.bsdf().sample(mi.BSDFContext(), si, bsdf_rnd1, bsdf_rnd2)
        samp_out_orig.wi = si.to_world(bsdf_sample.wo)
        samp_out_orig.wi_pdf = bsdf_sample.pdf
        samp_out_orig.bsdf_cos_term = bsdf_eval * dr.abs(dr.dot(samp_out_orig.wi, si.sh_frame.n))

        if use_nerad:
            # TODO: Use Neural Radiosity to compute Li
            LHS = self.network.eval(samp_in_orig.positions, samp_in_orig.wo, samp_in_orig.normal, albedo)
            LHS = dr.select(active & si.is_valid(), LHS, mi.Vector3f(0))
        else:
            ray = mi.Ray3f(samp_in_orig.position + samp_out_orig.wi * 0.0001, samp_out_orig.wi)
            radiance, _, _ = self.path_tracer.sample(scene, self.sampler, ray, None, active)
            samp_out_orig.Li = radiance

        return samp_in_orig, samp_out_orig

    def sample(self, scene, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSample, GuidingOutputSample]:
        """ Sample Points in the scene for the Guiding Network.

        Args:
            scene: The scene to sample from.
            n(int): Number of samples to take.
            seed(int): Seed for the sampler.
            sample_per_pos(int): Number of samples to take per position.
            use_nerad(bool): Whether to use the Neural Radiosity to evaluate Li.
            use_common_position_sampler(bool): Whether to use the position sampler.

        Returns:
            tuple[GuidingInputSample, GuidingOutputSample]: A list of tuples containing the input and output samples.

        """

        samp_in_orig, samp_out_orig = self.sample_original(scene, n, seed, sample_per_pos, use_nerad, use_common_position_sampler)
        samp_in = GuidingInputSample(
            # position = normalizeSpatialCoord(samp_in_orig.position), #wrap 处理了
            position = samp_in_orig.position,
            wo = (dr.normalize(samp_in_orig.wo) + mi.Vector3f(1.0)) * 0.5,
            wo_pdf = samp_in_orig.wo_pdf,
            normal = cartesianToSpherical(samp_in_orig.normal),
            roughness = samp_in_orig.roughness
        )
        samp_out = GuidingOutputSample(
            wi = cartesianToSpherical(samp_out_orig.wi),
            Li = samp_out_orig.Li * samp_out_orig.bsdf_cos_term,
            wi_pdf = samp_out_orig.wi_pdf
        )
        return samp_in, samp_out

    def sample_original_si(self, scene, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSampleOriginal, GuidingOutputSampleOriginal, GuidingInputSurfaceInteraction]:
        # Calculate Input Samples
        samp_in_orig = GuidingInputSample()

        self.sampler.set_sample_count(n)
        self.sampler.seed(seed, n)

        self.sampler.schedule_state()
        dr.eval()

        if not use_common_position_sampler:
            pos_sampler_seed = seed * 8
            if pos_sampler_seed == seed:
                pos_sampler_seed += 1
            self.position_sampler.update(scene, n, pos_sampler_seed)

        active = self.position_sampler.active_samples
        si = self.position_sampler.si_samples

        samp_in_orig.position = si.p
        samp_in_orig.wo = si.to_world(si.wi)
        samp_in_orig.wo_pdf = self.position_sampler.si_prob_samples

        samp_in_orig.normal = si.sh_frame.n

        # TODO: Implement Roughness Sampling
        samp_in_orig.roughness = si.p.x * 0 + 1.0
        # samp_in_orig.roughness = si.p[:,0] + 1.0
        # samp_in_orig.roughness = 1.0

        with dr.suspend_grad():
            with torch.no_grad():
                reflect = si.bsdf().eval_diffuse_reflectance(si)
        albedo = dr.detach(reflect)
        samp_in_orig.albedo = albedo

        # Tile the samples
        if sample_per_pos > 1:
            samp_in_orig.position = dr.tile(samp_in_orig.position, sample_per_pos)
            samp_in_orig.wo = dr.tile(samp_in_orig.wo, sample_per_pos)
            samp_in_orig.wo_pdf = dr.tile(samp_in_orig.wo_pdf, sample_per_pos)
            samp_in_orig.normal = dr.tile(samp_in_orig.normal, sample_per_pos)
            samp_in_orig.roughness = dr.tile(samp_in_orig.roughness, sample_per_pos)
            active = dr.tile(active, sample_per_pos)
            shape = dr.tile(shape, sample_per_pos)

        # Calculate Output Reference Samples
        samp_out_orig = GuidingOutputSample()

        # Sample BSDF
        bsdf_rnd1 = self.sampler.next_1d(active)
        bsdf_rnd2 = self.sampler.next_2d(active)
        bsdf_sample, bsdf_eval = si.shape.bsdf().sample(mi.BSDFContext(), si, bsdf_rnd1, bsdf_rnd2)
        samp_out_orig.wi = si.to_world(bsdf_sample.wo)
        samp_out_orig.wi_pdf = bsdf_sample.pdf
        samp_out_orig.bsdf_cos_term = bsdf_eval * dr.abs(dr.dot(samp_out_orig.wi, si.sh_frame.n))

        if use_nerad:
            # TODO: Use Neural Radiosity to compute Li
            LHS = self.network.eval(samp_in_orig.positions, samp_in_orig.wo, samp_in_orig.normal, albedo)
            LHS = dr.select(active & si.is_valid(), LHS, mi.Vector3f(0))
        else:
            ray = mi.Ray3f(samp_in_orig.position + samp_out_orig.wi * 0.0001, samp_out_orig.wi)
            radiance, _, _ = self.path_tracer.sample(scene, self.sampler, ray, None, active)
            samp_out_orig.Li = radiance
            samp_out_orig.Li_scaled = radiance.x + radiance.y + radiance.z

        return samp_in_orig, samp_out_orig, si

    def sample_si(self, scene, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSample, GuidingOutputSample, GuidingInputSurfaceInteraction]:
        """ Sample Points in the scene for the Guiding Network.

        Args:
            scene: The scene to sample from.
            n(int): Number of samples to take.
            seed(int): Seed for the sampler.
            sample_per_pos(int): Number of samples to take per position.
            use_nerad(bool): Whether to use the Neural Radiosity to evaluate Li.
            use_common_position_sampler(bool): Whether to use the position sampler.

        Returns:
            tuple[GuidingInputSample, GuidingOutputSample]: A list of tuples containing the input and output samples.

        """

        samp_in_orig, samp_out_orig, si = self.sample_original_si(scene, n, seed, sample_per_pos, use_nerad, use_common_position_sampler)
        samp_in = GuidingInputSample(
            # position = normalizeSpatialCoord(samp_in_orig.position), #wrap 处理了
            position = samp_in_orig.position,
            wo = (dr.normalize(samp_in_orig.wo) + mi.Vector3f(1.0)) * 0.5,
            wo_pdf = samp_in_orig.wo_pdf,
            normal = cartesianToSpherical(samp_in_orig.normal),
            roughness = samp_in_orig.roughness
        )
        samp_out = GuidingOutputSample(
            wi = cartesianToSpherical(samp_out_orig.wi),
            # Li = samp_out_orig.Li * samp_out_orig.bsdf_cos_term,
            Li = samp_out_orig.Li,
            wi_pdf = samp_out_orig.wi_pdf,
            Li_scaled = samp_out_orig.Li_scaled
        )
        return samp_in, samp_out, GuidingInputSurfaceInteraction(SurfaceInteraction=si)

    def sample_original_nn_si(self, scene, guidingnetwork, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSampleOriginal, GuidingOutputSampleOriginal, GuidingInputSurfaceInteraction]:
        # Calculate Input Samples
        samp_in_orig = GuidingInputSample()

        self.sampler.set_sample_count(n)
        self.sampler.seed(seed, n)

        self.sampler.schedule_state()
        dr.eval()

        if not use_common_position_sampler:
            pos_sampler_seed = seed * 8
            if pos_sampler_seed == seed:
                pos_sampler_seed += 1
            self.position_sampler.update(scene, n, pos_sampler_seed)

        active = self.position_sampler.active_samples
        si = self.position_sampler.si_samples

        samp_in_orig.position = si.p
        samp_in_orig.wo = si.to_world(si.wi)
        # samp_in_orig.wo = si.to_world(mi.Vector3f(0,0,1))
        samp_in_orig.wo_pdf = self.position_sampler.si_prob_samples

        samp_in_orig.normal = si.sh_frame.n

        # TODO: Implement Roughness Sampling
        samp_in_orig.roughness = si.p.x * 0 + 1.0
        # samp_in_orig.roughness = si.p[:,0] + 1.0
        # samp_in_orig.roughness = 1.0

        with dr.suspend_grad():
            with torch.no_grad():
                reflect = si.bsdf().eval_diffuse_reflectance(si)
        albedo = dr.detach(reflect)
        samp_in_orig.albedo = albedo

        # Tile the samples
        if sample_per_pos > 1:
            samp_in_orig.position = dr.tile(samp_in_orig.position, sample_per_pos)
            samp_in_orig.wo = dr.tile(samp_in_orig.wo, sample_per_pos)
            samp_in_orig.wo_pdf = dr.tile(samp_in_orig.wo_pdf, sample_per_pos)
            samp_in_orig.normal = dr.tile(samp_in_orig.normal, sample_per_pos)
            samp_in_orig.roughness = dr.tile(samp_in_orig.roughness, sample_per_pos)
            active = dr.tile(active, sample_per_pos)
            shape = dr.tile(shape, sample_per_pos)

        # Calculate Output Reference Samples
        samp_out_orig = GuidingOutputSample()

        # Sample BSDF
        bsdf_rnd1 = self.sampler.next_1d(active)
        bsdf_rnd2 = self.sampler.next_2d(active)
        bsdf_sample, bsdf_eval = si.shape.bsdf().sample(mi.BSDFContext(), si, bsdf_rnd1, bsdf_rnd2)
        # bsdf_sample, bsdf_eval = si.bsdf().sample(mi.BSDFContext(), si, bsdf_rnd1, bsdf_rnd2)
        samp_out_orig.wi = si.to_world(bsdf_sample.wo)
        samp_out_orig.wi_pdf = bsdf_sample.pdf
        samp_out_orig.bsdf_cos_term = bsdf_eval * dr.abs(dr.dot(samp_out_orig.wi, si.sh_frame.n))

        with dr.suspend_grad():
            with torch.no_grad():
                guiding_rnd1 = self.sampler.next_1d(active)
                guiding_rnd2 = self.sampler.next_2d(active)
                pts, dirs, normals = self.extract_inputs(si)
                normalsIn = cartesianToSpherical(normals)
                guiding_res = guidingnetwork.sample_guiding_pdf(guiding_rnd1, guiding_rnd2, pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(samp_in_orig.roughness))
                wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)
                guiding_pdf = guiding_res.w
                samp_out_orig.wi = wi_world
                samp_out_orig.wi_pdf = guiding_pdf
                bsdf_eval= si.bsdf().eval(mi.BSDFContext(), si, si.to_local(wi_world))
                samp_out_orig.bsdf_cos_term = bsdf_eval * dr.abs(dr.dot(samp_out_orig.wi, si.sh_frame.n))

                coswo = dr.abs(si.to_local(wi_world).z)
                purebsdf = bsdf_eval[coswo>0] / coswo

        # sample guiding
        bsdfSamplingFraction = 0.5
        # with dr.suspend_grad():
        #     with torch.no_grad():
        #         #guiding
        #         guiding_rnd1 = self.sampler.next_1d(active)
        #         guiding_rnd2 = self.sampler.next_2d(active)
        #         pts, dirs, normals = self.extract_inputs(si)
        #         normalsIn = cartesianToSpherical(normals)
        #         guiding_res = guidingnetwork.sample_guiding_pdf(guiding_rnd1, guiding_rnd2, pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(samp_in_orig.roughness))
        #         wi_world = mi.Vector3f(guiding_res.x, guiding_res.y, guiding_res.z)
        #         guiding_pdf = guiding_res.w
        #         guiding_sample_bsdf_eval, guiding_sample_bsdf_pdf = si.bsdf().eval_pdf(mi.BSDFContext(), si, si.to_local(wi_world), active)
        #         guiding_mis_pdf = ((1 - bsdfSamplingFraction) * guiding_pdf + (bsdfSamplingFraction) * guiding_sample_bsdf_pdf)
        #         # guiding_bsdf_eval= si.bsdf().eval(mi.BSDFContext(), si, si.to_local(wi_world))
        #         mis_guiding = (1 - bsdfSamplingFraction) * guiding_pdf / guiding_mis_pdf
        #         #bsdf
        #         bsdf_sample, bsdf_weight = si.bsdf().sample(mi.BSDFContext(), si,
        #                                        self.sampler.next_1d(),
        #                                        self.sampler.next_2d(),
        #                                        True)
        #         # ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
        #         bsdf_sample_guiding_pdf = guidingnetwork.eval_guiding_pdf(si.to_world(bsdf_sample.wo),pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(samp_in_orig.roughness))
        #         bsdf_val, bsdf_pdf = si.bsdf().eval_pdf(mi.BSDFContext(), si, bsdf_sample.wo, active)
        #         bsdf_mis_pdf =  ((1 - bsdfSamplingFraction) * bsdf_sample_guiding_pdf + (bsdfSamplingFraction) * bsdf_pdf)
        #         mis_bsdf = (1 - bsdfSamplingFraction) * bsdf_sample_guiding_pdf / bsdf_mis_pdf
        #         # wo = si.to_local(ray.d)

        #         # bsdf_weight[bsdf.sample.pdf > 0] = bsdf_val / bsdf.sample.pdf
        #         MISrnd = self.sampler.next_1d()

        #         outwi = dr.select(MISrnd > bsdfSamplingFraction, wi_world, si.to_world(bsdf_sample.wo))
        #         outpdf = dr.select(MISrnd > bsdfSamplingFraction, guiding_mis_pdf, bsdf_mis_pdf)
        #         bsdf_eval= dr.select(MISrnd > bsdfSamplingFraction, guiding_sample_bsdf_eval, bsdf_val)
        #         coswo = dr.abs(si.to_local(outwi).z)
        #         purebsdf = bsdf_eval[coswo>0] / coswo

        #         Mis_weight = dr.select(MISrnd > bsdfSamplingFraction, mis_guiding, mis_bsdf)

        #         samp_out_orig.wi = outwi
        #         samp_out_orig.wi_pdf = outpdf
        #         # bsdf_eval= si.bsdf().eval(mi.BSDFContext(), si, si.to_local(wi_world))
        #         samp_out_orig.bsdf_cos_term = bsdf_eval * dr.abs(dr.dot(samp_out_orig.wi, si.sh_frame.n))


        # sample light
        # active_em = mi.has_flag(
        #     si.bsdf.flags(), mi.BSDFFlags.Smooth)
        # ds, em_weight = scene.sample_emitter_direction(
        #     si, self.sampler.next_2d(), True, active_em)
        # active_em &= dr.neq(ds.pdf, 0.0)
        # wo_em = si.to_local(ds.d)
        # guiding_emitter_pdf = self.guiding_network.eval_guiding_pdf(ds.d, pts, warp_direction_for_sh(dirs), normalsIn, None, warp_roughness_for_ob(samp_in_orig.roughness))
        # bsdf_value_em, bsdf_pdf_em = si.bsdf.eval_pdf(mi.BSDFContext(), si, wo_em, active_em)
        # mis_em = dr.select(ds.delta, 1, mis_weight(ds.pdf, guiding_emitter_pdf.x))
        # em_sample_result = 1 * mis_em * bsdf_value_em * em_weight

        # print("guiding_sampler")
        # # print("urnd", guiding_rnd1)
        # # print("uvrnd", guiding_rnd2)
        # # if dr.any_nested(dr.isnan(pts)):
        # #     print("sample pts nan")
        # # if dr.any_nested(dr.isnan(dirs)):
        # #     print("sample dirs nan")
        # # if dr.any_nested(dr.isnan(normals)):
        # #     print("sample normals nan")
        # # if dr.any_nested(dr.isnan(samp_in_orig.roughness)):
        # #     print("samp_in_orig.roughness nan")

        # if dr.any_nested(dr.isnan(guiding_res)):
        #     print("guiding_res nan")
        # print(f"[DEBUG]  sample uvrnd.x min: {dr.min(guiding_rnd2.x)}, max: {dr.max(guiding_rnd2.x)}")
        # print(f"[DEBUG]  sample uvrnd.y min: {dr.min(guiding_rnd2.y)}, max: {dr.max(guiding_rnd2.y)}")
        # print(f"[DEBUG]  wi_world L2 min: {dr.min(dr.norm(wi_world))}, max: {dr.max(dr.norm(wi_world))}")

        if use_nerad:
            # TODO: Use Neural Radiosity to compute Li
            LHS = self.network.eval(samp_in_orig.positions, samp_in_orig.wo, samp_in_orig.normal, albedo)
            LHS = dr.select(active & si.is_valid(), LHS, mi.Vector3f(0))
        else:
            # ray = mi.Ray3f(samp_in_orig.position + samp_out_orig.wi * 0.001, samp_out_orig.wi)
            ray = si.spawn_ray(samp_out_orig.wi)
            radiance, valid_ray, _ = self.path_tracer.sample(scene, self.sampler, ray, None, active)
            samp_out_orig.Li = radiance * purebsdf
            # samp_out_orig.Li = radiance * purebsdf * Mis_weight.x
            # samp_out_orig.Li = radiance * bsdf_eval
            samp_out_orig.Li_scaled = radiance.x + radiance.y + radiance.z
            samp_out_orig.valid = valid_ray

        return samp_in_orig, samp_out_orig, si

    def sample_nn_si(self, scene, guidingnetwork, n, seed, sample_per_pos: int=1, use_nerad=False, use_common_position_sampler=False) -> tuple[GuidingInputSample, GuidingOutputSample, GuidingInputSurfaceInteraction]:
        """ Sample Points in the scene for the Guiding Network.

        Args:
            scene: The scene to sample from.
            n(int): Number of samples to take.
            seed(int): Seed for the sampler.
            sample_per_pos(int): Number of samples to take per position.
            use_nerad(bool): Whether to use the Neural Radiosity to evaluate Li.
            use_common_position_sampler(bool): Whether to use the position sampler.

        Returns:
            tuple[GuidingInputSample, GuidingOutputSample]: A list of tuples containing the input and output samples.

        """
        # print("sampler Seed = ", seed)

        samp_in_orig, samp_out_orig, si = self.sample_original_nn_si(scene, guidingnetwork,n, seed, sample_per_pos, use_nerad, use_common_position_sampler)
        samp_in = GuidingInputSample(
            # position = normalizeSpatialCoord(samp_in_orig.position), #wrap 处理了
            position = samp_in_orig.position,
            wo = (dr.normalize(samp_in_orig.wo) + mi.Vector3f(1.0)) * 0.5,
            wo_pdf = samp_in_orig.wo_pdf,
            normal = cartesianToSpherical(samp_in_orig.normal),
            roughness = samp_in_orig.roughness
        )
        samp_out = GuidingOutputSample(
            wi = cartesianToSpherical(samp_out_orig.wi),
            # Li = samp_out_orig.Li * samp_out_orig.bsdf_cos_term,
            Li = samp_out_orig.Li,
            wi_pdf = samp_out_orig.wi_pdf,
            Li_scaled = samp_out_orig.Li_scaled,
            valid = samp_out_orig.valid
        )
        if dr.any_nested(dr.isnan(samp_out_orig.wi)):
            print("sample_nn_si samp_out_orig.wi nan")

        if dr.any_nested(dr.isnan(cartesianToSpherical(samp_out_orig.wi))):
            print("sample_nn_si cartesianToSpherical(samp_out_orig.wi) nan")

        if seed%1000==2:
            out_root = Path(os.getcwd())/"ply"
            select_position = dr.select(samp_out_orig.valid, samp_in.position, mi.Vector3f(0))
            outply = partial(out_property_ply, out_root, select_position.numpy())
            outply("normal", ((samp_in_orig.normal + mi.Vector3f(1.0)) * 0.5).numpy(), samp_in_orig.normal.numpy())
            outply("wo", ((dr.normalize(samp_in_orig.wo ) + mi.Vector3f(1.0)) * 0.5).numpy(), dr.normalize(samp_in_orig.wo ).numpy())
            outply("wi", ((dr.normalize(samp_out_orig.wi) + mi.Vector3f(1.0)) * 0.5).numpy(), dr.normalize(samp_out_orig.wi).numpy())
            outply("albedo", (samp_in_orig.albedo.numpy()))
            outply("roughness", (mi.Vector3f(samp_in.roughness).numpy()))
            outply("Li_normal", samp_out.Li.numpy(), samp_in_orig.normal.numpy())

            print(f"Position shape: {dr.shape(samp_in.position)}, roughness shape: {dr.shape(samp_in.roughness)}")

            # shape_sampler = ShapeSampler(scene)
            si

            outply = partial(out_property_ply, out_root, si.p.numpy())
            outply("shape_wi", ((si.wi + mi.Vector3f(1.0)) * 0.5).numpy(), si.wi.numpy())

        return samp_in, samp_out, GuidingInputSurfaceInteraction(SurfaceInteraction=si)

    def extract_inputs(self, si):
        pts = si.p
        dirs = si.to_world(si.wi)
        normals = si.sh_frame.n
        # normals = dr.select(dr.dot(dirs, normals)<0, -normals, normals)
        return pts,dirs,normals

def normalizeSpatialCoord(pos: mi.Vector3f) -> mi.Vector3f:
    aabb_min = mi.Vector3f(dr.min(pos.x), dr.min(pos.y), dr.min(pos.z))
    aabb_max = mi.Vector3f(dr.max(pos.x), dr.max(pos.y), dr.max(pos.z))
    return (pos - aabb_min) / (aabb_max - aabb_min)

def cartesianToSpherical(v: mi.Vector3f) -> mi.Vector2f:
    vn = dr.normalize(v)
    # epsilon = 1e-6
    epsilon = 0
    safe_vn_z = dr.clip(vn.z, -1.0 + epsilon, 1.0 - epsilon)
    acos = dr.acos(safe_vn_z)
    if dr.any_nested(dr.isnan(acos)):
        print("artesianToSpherical acos nan")
    # print(f"[DEBUG]  cartesianToSpherical acos min: {dr.min(acos)}, max: {dr.max(acos)}")
    theta = acos
    atan = dr.atan2(vn.y, vn.x)
    phi = dr.select(atan < 0, atan + dr.two_pi, atan)
    if dr.any_nested(dr.isnan(phi)):
        print("artesianToSpherical phi nan")
    return mi.Vector2f(theta/dr.pi, phi/dr.two_pi)

def warp_direction_for_sh(wo):
    return 0.5*(wo+1)

def warp_roughness_for_ob(roughness):
    return 1-dr.exp(-roughness)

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
