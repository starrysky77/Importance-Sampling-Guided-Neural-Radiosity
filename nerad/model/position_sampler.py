import drjit as dr
import mitsuba as mi

class PositionSampler:
    active_samples: int
    si_samples: mi.SurfaceInteraction3f
    si_prob_samples: mi.Float

    def __init__(self, scene, no_specular_samples=True, sample_by_area=True) -> None:
        self.valid_inds = self.compute_valid_shapes(scene, no_specular_samples)
        self.valid_shape = dr.gather(mi.ShapePtr, scene.shapes_dr(), self.valid_inds)
        self.sampler = mi.load_dict({'type': 'independent'})
        self.sample_by_area = sample_by_area
        if sample_by_area:
            # self.compute_valid_alias_table(scene, no_specular_samples)
            self.really_compute_valid_alias_table(scene, no_specular_samples)

    def update(self, scene, n, seed):
        # Adjusted from "Sample on Shape"
        self.sampler.set_sample_count(n)
        self.sampler.seed(seed, n)

        self.sampler.schedule_state()
        dr.eval()

        # shapes = scene.shapes_dr()
        shapes = self.valid_shape
        indices = self.sample_valid_shape_indices()

        shape = dr.gather(mi.ShapePtr, shapes, indices)
        active = ~dr.isnan(indices)
        sample_state = self.sampler.wavefront_size()

        if sample_state != len(active):
            print('error in sampler')

        pos_rnd = self.sampler.next_2d(active)
        dir_rnd = self.sampler.next_2d(active)

        self.active_samples = active

        pos_samples = shape.sample_position(time = 0,sample = pos_rnd)
        si = mi.SurfaceInteraction3f(ps = pos_samples, wavelengths = [])
        si.initialize_sh_frame()
        si.shape = shape
        si.t = si.p[0] * 0
        si.time = si.p[0] * 0
        is_twosided = mi.has_flag(si.shape.bsdf().flags(), mi.BSDFFlags.BackSide)
        dir_samples = mi.warp.square_to_uniform_hemisphere(dir_rnd)
        samplingProb = mi.warp.square_to_uniform_hemisphere_pdf(dir_samples) * pos_samples.pdf
        dir_samples[is_twosided] = mi.warp.square_to_uniform_sphere(dir_rnd)
        samplingProb[is_twosided] = mi.warp.square_to_uniform_sphere_pdf(dir_samples) * pos_samples.pdf
        si.wi = dir_samples
        self.si_samples = si
        self.si_prob_samples = samplingProb

    def compute_valid_shapes(self, scene, no_specular_sample):
        i = 0
        valid_inds, invalid_inds = [], []
        for sh in scene.shapes():
            try:
                sh.surface_area()
                if not (no_specular_sample & mi.has_flag(sh.bsdf().flags(), mi.BSDFFlags.Delta)):
                    valid_inds.append(i)
            except:
                invalid_inds.append(i)
            i += 1

        valid_inds = mi.UInt32(valid_inds)
        return valid_inds

    def sample_valid_shape_indices(self):
        if self.sample_by_area:
            N = len(self.sample_probs)
            rand_idx = dr.minimum(mi.UInt32(self.sampler.next_1d() * N), N - 1)
            rand_prob = self.sampler.next_1d()
            alias_idx = dr.gather(mi.UInt32, self.sample_alias, rand_idx)
            switch_prob = dr.gather(mi.Float, self.sample_probs, rand_idx)
            return dr.select(rand_prob > switch_prob, alias_idx, rand_idx)
        else:
            max_len = len(self.valid_inds)
            random_indices_in_the_valid_array = dr.minimum(mi.UInt32(self.sampler.next_1d() * max_len), max_len-1)
            indices = dr.gather(mi.UInt32, self.valid_inds, random_indices_in_the_valid_array)
            return indices

    def compute_valid_alias_table(self, scene, no_specular_sample):
        shapes = scene.shapes_dr()
        probs = shapes.surface_area()
        probs /= dr.sum(probs)

        N = len(probs)
        avg = 1.0 / N

        probs *= N
        alias = dr.zeros(mi.UInt32, N)

        small = []
        large = []

        for i in range(N):
            if probs[i] < 1.0:
                small.append(i)
            else:
                large.append(i)

        while small and large:
            small_idx = small.pop()
            large_idx = large.pop()

            alias[small_idx] = large_idx
            probs[large_idx] -= (1.0 - probs[small_idx])

            if probs[large_idx] < 1.0:
                small.append(large_idx)
            else:
                large.append(large_idx)

        self.sample_probs = mi.Float(probs)
        self.sample_alias = mi.UInt32(alias)

    def really_compute_valid_alias_table(self, scene, no_specular_sample):
        shapes = self.valid_shape
        # print("shapes", shapes)
        # print("shapes bsdf", shapes.bsdf())
        # valid_shapes = [shapes[i] for i in self.compute_valid_shapes(scene, no_specular_sample)]
        # valid_shape_inds = self.compute_valid_shapes(scene, no_specular_sample)
        # valid_shape = dr.gather(mi.ShapePtr, shapes, valid_shape_inds)
        # print("valid_shape", valid_shape)
        # print("valid_shape bsdf", valid_shape.bsdf())
        probs = shapes.surface_area()
        # probs = mi.Float(probs)
        # print("prob", probs)
        probs /= dr.sum(probs)

        N = len(probs)
        avg = 1.0 / N

        probs *= N
        alias = dr.zeros(mi.UInt32, N)

        small = []
        large = []

        for i in range(N):
            if probs[i] < 1.0:
                small.append(i)
            else:
                large.append(i)

        while small and large:
            small_idx = small.pop()
            large_idx = large.pop()

            alias[small_idx] = large_idx
            probs[large_idx] -= (1.0 - probs[small_idx])

            if probs[large_idx] < 1.0:
                small.append(large_idx)
            else:
                large.append(large_idx)

        self.sample_probs = mi.Float(probs)
        self.sample_alias = mi.UInt32(alias)
