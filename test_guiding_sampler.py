import logging
import os
from pathlib import Path

import hydra
import mitsuba as mi
import drjit as dr
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from common import (configure_compute, load_dataset)
from mytorch.pbar import ProgressBarConfig
from mytorch.utils.profiling_utils import (counter_profiler, time_profiler,
                                           vram_profiler)
from nerad.model.config import TrainConfig

logger = logging.getLogger(__name__)
pbar_config = ProgressBarConfig(1, ["Residual"], True)

from nerad.model.guiding_sampler import GuidingSampler
from nerad.model.sampler import ShapeSampler
from functools import partial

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


@hydra.main(version_base="1.2", config_path="config", config_name="train")
def main(cfg: TrainConfig = None):
    print(OmegaConf.to_yaml(cfg, resolve=True))

    # profiling flags
    time_profiler.enabled = cfg.profile_time
    time_profiler.synchronize_cuda = cfg.profile_time_sync_cuda
    vram_profiler.enabled = cfg.profile_vram
    counter_profiler.enabled = cfg.profile_counter

    configure_compute(cfg.compute)
    device = os.environ.get("TORCH_DEVICE", "cuda:0")

    out_root = Path(HydraConfig.get().runtime.output_dir)
    logger.info(f"Output: {out_root}")

    if cfg.is_watchdog_init:
        print(f"watchdog:out_root:{out_root}")
        return

    scene, transforms, images, learned_modules = load_dataset(cfg.dataset, device)

    guiding_sampler = GuidingSampler(scene)
    samp_in, samp_out = guiding_sampler.sample_original(scene, 65535, 19, False)

    outply = partial(out_property_ply, out_root, samp_in.position.numpy())
    outply("normal", ((samp_in.normal + mi.Vector3f(1.0)) * 0.5).numpy(), samp_in.normal.numpy())
    outply("wo", ((dr.normalize(samp_in.wo ) + mi.Vector3f(1.0)) * 0.5).numpy(), dr.normalize(samp_in.wo ).numpy())
    outply("wi", ((dr.normalize(samp_out.wi) + mi.Vector3f(1.0)) * 0.5).numpy(), dr.normalize(samp_out.wi).numpy())
    outply("albedo", (samp_in.albedo.numpy()))
    outply("roughness", (mi.Vector3f(samp_in.roughness).numpy()))
    outply("Li_normal", samp_out.Li.numpy(), samp_in.normal.numpy())

    print(f"Position shape: {dr.shape(samp_in.position)}, roughness shape: {dr.shape(samp_in.roughness)}")

    shape_sampler = ShapeSampler(scene)
    si, _ = shape_sampler.sample_input(scene, 65535, 127)

    outply = partial(out_property_ply, out_root, si.p.numpy())
    outply("shape_wi", ((si.wi + mi.Vector3f(1.0)) * 0.5).numpy(), si.wi.numpy())


if __name__ == "__main__":
    main()
