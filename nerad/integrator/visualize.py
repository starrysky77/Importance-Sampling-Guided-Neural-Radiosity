from typing import Union, Tuple
import gc

import drjit as dr
import mitsuba as mi

from nerad.integrator import register_integrator
from nerad.utils.render_utils import mis_weight
from tqdm import tqdm
from .highquality import HighQuality

import time

@register_integrator("visualize")
class Visualize(HighQuality):
    """
    This class takes care of rendering an image, but instead of rendering the whle pixels all at once, just rendering small blocks at a time and iteratively repeate the same for all blocks until the whole image is rendererd.
    Integrator: mi.SamplingIntegrator
        This is the integrator that takes care of rendering the blocks.
    """
    def __init__(self, block_size: int, integrator: mi.SamplingIntegrator, pixel_pos: Tuple[int, int]):
        super().__init__(block_size, integrator)
        # self.block_size = block_size
        # self.integrator = integrator
        self.pixel_pos = pixel_pos

    def to_string(self):
        return (
            "visualize[\n"

            "]"
        )

    def get_surface_interaction_at_pixel(
        self,
        scene: mi.Scene,
        sensor: mi.Sensor,
        sampler: mi.Sampler,
        pixel_pos: Tuple[int, int]
    ) -> mi.SurfaceInteraction3f:
        """
        获取 sensor 中指定像素所发出主射线的表面交点（SurfaceInteraction3f）。
        """
        # 创建 1x1 的 ImageBlock，只采样一个像素
        film = sensor.film()
        block = film.create_block(mi.ScalarVector2u(1, 1))
        block.set_offset(mi.ScalarVector2u(pixel_pos[0], pixel_pos[1]))

        # 准备采样器
        sampler.set_sample_count(1)
        sampler.set_samples_per_wavefront(1)
        sampler.seed(0, 1)

        # 调用已有的 sample_rays 来生成该像素的射线
        ray, weight, pos = self.sample_rays(scene, sensor, sampler, block)
        generaRay = ray
        # 跟踪射线以获得交点
        # si: mi.SurfaceInteraction3f = scene.ray_intersect(ray)
        si = scene.ray_intersect(ray)

        return si, generaRay

    def sample_visualize_rays(
        self,
        scene: mi.Scene,
        sensor: mi.Sensor,
        sampler: mi.Sampler,
        block: mi.ImageBlock
    ) -> Tuple[mi.RayDifferential3f, mi.Spectrum, mi.Vector2f, mi.Float]:
        """
        This method is another implementation of method sample_rays() in mitsuba/src/python/python/ad/common.py
        The difference is that it prepares the samples for a block of rays instead of the whole image plane pixels.
        """
        block_size = block.size()
        rfilter = sensor.film().rfilter()
        border_size = rfilter.border_size()

        if sensor.film().sample_border():
            block_size += 2 * border_size
            raise NotImplementedError()

        spp = sampler.sample_count()

        # Compute discrete sample position
        idx = dr.arange(mi.UInt32, dr.prod(block_size) * spp)

        # Try to avoid a division by an unknown constant if we can help it
        log_spp = dr.log2i(spp)
        if 1 << log_spp == spp:
            idx >>= dr.opaque(mi.UInt32, log_spp)
        else:
            idx //= dr.opaque(mi.UInt32, spp)

        # Compute the position on the image plane
        pos = mi.Vector2i()
        pos.y = idx // block_size[0]
        pos.x = dr.fma(-block_size[0], pos.y, idx)

        if sensor.film().sample_border():
            pos -= border_size
            raise NotImplementedError()
        # print("if sensor.film().sample_border()",sensor.film().sample_border())

        pos += mi.Vector2i(block.offset())

        # Cast to floating point and add random offset
        pos_f = mi.Vector2f(pos) + sampler.next_2d()

        # Re-scale the position to [0, 1]^2
        scale = dr.rcp(mi.ScalarVector2f(sensor.film().crop_size()))
        #offset = -mi.ScalarVector2f(block.offset()) * scale #todo: check why this is wrong in the orignial mitsuba.ad.common.py
        pos_adjusted = pos_f * scale
        #确认 pos_adjusted 范围
        # print(f"pos_adjusted arrange min:{dr.min_nested(pos_adjusted)}, max:{dr.max_nested(pos_adjusted)}")

        aperture_sample = mi.Vector2f(0.0)
        if sensor.needs_aperture_sample():
            aperture_sample = sampler.next_2d()
        # print("if sensor.needs_aperture_sample()",sensor.needs_aperture_sample())


        time = sensor.shutter_open()
        if sensor.shutter_open_time() > 0:
            time += sampler.next_1d() * sensor.shutter_open_time()
        # print("if sensor.shutter_open_time() > 0",sensor.shutter_open_time() > 0)

        wavelength_sample = 0
        if mi.is_spectral:
            wavelength_sample = sampler.next_1d()
        # print("if mi.is_spectral",mi.is_spectral)


        with dr.resume_grad():
            ray, weight = sensor.sample_ray_differential(
                time=time,
                sample1=wavelength_sample,
                sample2=pos_adjusted,
                sample3=aperture_sample
            )


        # With box filter, ignore random offset to prevent numerical instabilities
        splatting_pos = mi.Vector2f(pos) if rfilter.is_box_filter() else pos_f
        # print("if rfilter.is_box_filter()",rfilter.is_box_filter())

        # costheta = pos_adjusted.x * 2 -1
        # print(f"pos_adjusted x arrange min:{dr.min_nested(pos_adjusted.x)}, max:{dr.max_nested(pos_adjusted.x)}")
        # print(f"pos_adjusted y arrange min:{dr.min_nested(pos_adjusted.y)}, max:{dr.max_nested(pos_adjusted.y)}")
        # print("splatting_pos", splatting_pos)
        # print("pos_adjusted", pos_adjusted)
        acostheta = dr.acos(pos_adjusted.x * 2 -1)
        theta = acostheta
        phi = (pos_adjusted.y * 2 - 1) * dr.pi
        # print(f"acostheta arrange min:{dr.min_nested(acostheta)}, max:{dr.max_nested(acostheta)}")
        # print(f"phi arrange min:{dr.min_nested(phi)}, max:{dr.max_nested(phi)}")
        # print(f"pos_adjusted x arrange min:{dr.min_nested(pos_adjusted.x)}, max:{dr.max_nested(pos_adjusted.x)}")
        # print(f"pos_adjusted y arrange min:{dr.min_nested(pos_adjusted.y)}, max:{dr.max_nested(pos_adjusted.y)}")

        raydir = mi.Vector3f(
            dr.sin(theta) * dr.cos(phi),
            dr.sin(theta) * dr.sin(phi),
            dr.cos(theta)
        )
        ray.d = raydir

        return ray, weight, splatting_pos

    def render(
            self, scene: mi.Scene, sensor: mi.Sensor, seed: int, spp: int,
            develop: bool = True,
            evaluate: bool = True
        ) -> mi.TensorXf:
        """
        通过并行化来查询多个像素的入射辐射情况，并计算该点的入射辐射。
        """
        si, rays = self.get_surface_interaction_at_pixel(scene, sensor, sensor.sampler(), self.pixel_pos)
        normals = si.sh_frame.n
        face_normal = dr.select(dr.dot(-rays.d, normals)<0, -normals, normals)
        # print("si.wi ,dir", si.to_world(si.wi), -rays.d)
        # print("si ,dir", si, rays)
        print("si bsdf", si.bsdf())
        valid_half = dr.dot(-rays.d, normals)>=0
        if isinstance(sensor, int):
            sensor= scene.sensors()[sensor]

        #Prepare the spiral
        spiral = mi.Spiral(sensor.film().crop_size(), mi.ScalarVector2i(0,0), self.block_size)
        # sensor.film().prepare(self.integrator.aov_names())
        this_aov_names = ["LHS.R", "LHS.G", "LHS.B", "LHS.a", "residual.x", "residual.y", "residual.z",
                               "vmf0", "vmf1", "vmf2", "vmf3", "vmf4", "vmf5", "vmf6", "vmf7", "vmf8", "bsdfpdf0", "bsdfpdf1", "bsdfpdf2","bsdfval0", "bsdfval1", "bsdfval2",\
                                "bsdfval_guiding0","bsdfval_guiding1","bsdfval_guiding2", "bsdf_val_pdf0","bsdf_val_pdf1","bsdf_val_pdf2",\
                                    "rgbNee0","rgbNee1","rgbNee2"]
        sensor.film().prepare(this_aov_names)

        has_aov = len(this_aov_names)>0

        for i in tqdm(range(spiral.block_count())):
            block_offset, block_size, block_id = spiral.next_block()
            # Prepare an ImageBlock as specified by the film and block size
            block = sensor.film().create_block(block_size)
            block.set_offset(block_offset)

            # Disable derivatives in all of the following
            with dr.suspend_grad():
                # Prepare the film and sample generator for rendering
                # timestamp_ms = abs(int(round(time.time() * 1000)) % 1000000)
                sampler, spp = self.prepare(
                    sensor=sensor,
                    block=block,
                    seed=(seed+1)*block_id,
                    # seed=(timestamp_ms+1)*block_id,
                    spp=spp)

                # print(f"high quality seed:{seed}, block:{block}")
                # print("high quality sampler", sampler)

                # Generate a set of rays starting at the sensor
                ray, weight, pos = self.sample_visualize_rays(scene, sensor, sampler, block)

                # ray.o = si.p
                ray = si.spawn_ray(ray.d)
                if issubclass(type(self.integrator), mi.ad.common.ADIntegrator):
                    L, valid, _ = self.integrator.sample(
                        mode=dr.ADMode.Primal,
                        scene=scene,
                        sampler=sampler,
                        ray=ray,
                        depth=mi.UInt32(0),
                        δL=None,
                        state_in=None,
                        reparam=None,
                        active=mi.Bool(True)
                    )
                else:
                        L, valid, aov, vMF13, vMF46, vMF78, bsdfpdf, bsdfval,bsdfval_guiding, bsdf_val_pdf,rgbNee = self.integrator.sample_visualize(
                            scene,
                            sampler,
                            ray,
                            None,
                            si=si,
                            active = mi.Bool(True)
                            )
                # Only use the coalescing feature when rendering enough samples
                #block.set_coalesce(block.coalesce() and spp >= 4)

                # Accumulate into the image block
                alpha = dr.select(valid, mi.Float(1), mi.Float(0))
                if has_aov:
                    #Assumption: weight is always [1.0, 1.0, 1.0]
                    floatLs = [L[0], L[1], L[2], alpha, weight[0]]
                    # print("weight 0", weight[0])
                    vMFs = [vMF13[0], vMF13[1], vMF13[2], vMF46[0], vMF46[1], vMF46[2], vMF78[0], vMF78[1], vMF78[2], bsdfpdf[0], bsdfpdf[1], bsdfpdf[2],bsdfval[0],bsdfval[1],bsdfval[2],
                           bsdfval_guiding[0],bsdfval_guiding[1],bsdfval_guiding[2],\
                            bsdf_val_pdf[0],bsdf_val_pdf[1],bsdf_val_pdf[2],\
                              rgbNee[0],rgbNee[1],rgbNee[2] ]
                    # vMF13 = [vMF13[0], vMF13[1], vMF13[2], alpha, weight[0]]
                    all_channels = floatLs + aov + vMFs
                    # print("block", block)
                    block.put(pos, all_channels)
                    del aov, vMF13, vMF46, vMF78, bsdfpdf,bsdfval
                else:
                    block.put(pos, ray.wavelengths, L * weight, alpha)

                sampler.schedule_state()
                dr.eval(block.tensor())

                # Explicitly delete any remaining unused variables
                del ray, weight, pos, L, valid, alpha
                gc.collect()


                # Perform the weight division and return an image tensor
                sensor.film().put_block(block)

        primal_image = sensor.film().develop()
        dr.schedule(primal_image)
        if evaluate:
            dr.eval()
            dr.sync_thread()


        return primal_image
