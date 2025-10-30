import drjit as dr
import mitsuba as mi

from nerad.model.position_sampler import PositionSampler

class ShapeSampler():
    def __init__(self, scene, no_specular_samples=True, position_sampler=None) -> None:
        self.sampler = mi.load_dict({'type': 'independent'})
        self.PCG = None
        if position_sampler == None:
            self.position_sampler = PositionSampler(scene, no_specular_samples)
        else:
            self.position_sampler = position_sampler

    def rng(self, n):
        if(self.PCG is None):
            self.PCG = mi.PCG32(size=n)
        return self.PCG

    def sample_input(self, scene, n, seed, use_common_position_sampler=False):
        sample_on_shape = True

        self.sampler.set_sample_count(n)
        self.sampler.seed(seed, n)

        self.sampler.schedule_state()

        dr.eval()
        if (sample_on_shape):
            if not use_common_position_sampler:
                pos_sampler_seed = seed * 4
                if pos_sampler_seed == seed:
                    pos_sampler_seed += 2
                self.position_sampler.update(scene, n, pos_sampler_seed)
            return self.position_sampler.si_samples, self.position_sampler.si_prob_samples
        else:
            pos = mi.Vector3f(self.sampler.next_1d(), self.sampler.next_1d(), self.sampler.next_1d())
            dir = mi.warp.square_to_uniform_sphere(self.sampler.next_2d())
            pos = pos*(scene.bbox().max - scene.bbox().min) + scene.bbox().min

            rays = mi.Ray3f(o = pos, d = dir)
            prob = mi.warp.square_to_uniform_sphere_pdf(dir)
            return rays, prob
