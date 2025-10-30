import logging
from pathlib import Path
from typing import Any

import mitsuba as mi
from omegaconf import OmegaConf

from common import create_integrator
from nerad.model.config import RenderingConfig, ValidationConfig
from nerad.utils.dict_utils import inject_dict
from nerad.utils.render_utils import render_and_save_image, visualize_and_save_image
from nerad.integrator.highquality import HighQuality
from nerad.integrator.visualize import Visualize

logger = logging.getLogger(__name__)


class ValidationHook:
    def __init__(self, cfg: ValidationConfig, train_render: RenderingConfig, scene: mi.Scene, scene_path: str, integrator_injection: dict[str, Any], kwargs_injection: dict[str, Any]):
        self.cfg = cfg
        self.scene = scene
        self.use_hq = True

        # inject config from training
        train_render = OmegaConf.to_container(train_render, resolve=True)
        val_render = OmegaConf.to_container(cfg.rendering, resolve=True)
        inject_dict(val_render, train_render)
        logger.info(f"Integrator for validation [{cfg.name}]: {val_render}")

        self.rendering: RenderingConfig = OmegaConf.create(val_render)

        self.integrator = create_integrator(self.rendering, scene, scene_path ,{"samples_per_pass": 1}, integrator_injection, kwargs_injection)
        # self.tmp_integrator = create_integrator(self.rendering, scene, scene_path ,{"samples_per_pass": 1}, integrator_injection, kwargs_injection)
        if (self.use_hq):
            block_size = 32

            # print("combine in self.rendering.integrator", "combine" in self.rendering.integrator)
            # if "combine" in self.rendering.integrator:
            #     pixel_pos = (192,268)
            #     self.tmp_integrator = Visualize(block_size, self.tmp_integrator, pixel_pos)
            #     # self.tmp_integrator = {
            #     #     k: Visualize(block_size, v, pixel_pos) for k, v in self.tmp_integrator.items()
            #     # }

            self.integrator = HighQuality(block_size, self.integrator)
            # self.integrator = Visualize(block_size, self.integrator, pixel_pos)
            logger.info(f"High quality renderer being used for integrator {self.integrator} at block size: {block_size}")
            # logger.info(f"Visualize renderer being used for integrator {self.tmp_integrator} at block size: {block_size}")

    def get_integrator(self):
        return self.integrator.integrator if self.use_hq else self.integrator

    def get_visualize_integrator(self):
        return self.tmp_integrator.integrator if self.use_hq else self.integrator

    def run(self, step: int, out_root: Path, name: str, sensor):
        cfg = self.cfg

        if step % cfg.step_size != 0 and not (cfg.first_step and step == 1):
            return None

        # pixel_pos = (192,268)
        # visualize_rendering = Visualize(self.integrator.block_size, self.tmp_integrator, pixel_pos)
        # if "combine" in cfg.rendering.integrator:
        #     pixel_pos = (192,268)
        #     # pixel_pos = (0,0)
        #     block_size = cfg.blocksize
        #     logger.info(f"visualize renderer being used at block size: {block_size}")
        #     visualize_integrators = {
        #         k: Visualize(block_size, v, pixel_pos) for k, v in visualize_integrators.items()
        #     }
        # if (self.use_hq):
        #     if "combine" in self.rendering.integrator:
        #         block_size = 32
        #         # pixel_pos = (192,268)
        #         pixel_pos = (221,312)
        #         tmp_integrator = Visualize(block_size, self.integrator.integrator, pixel_pos)
        #         visualize_and_save_image(
        #             out_root / "validation" / str(step) / cfg.name,
        #             name,
        #             self.scene,
        #             tmp_integrator,
        #             self.rendering,
        #             sensor,
        #         )

        return render_and_save_image(
            out_root / "validation" / str(step) / cfg.name,
            name,
            self.scene,
            self.integrator,
            self.rendering,
            sensor,
        )
        # return visualize_and_save_image(
        #     out_root / "validation" / str(step) / cfg.name,
        #     name,
        #     self.scene,
        #     self.integrator,
        #     self.rendering,
        #     sensor,
        # )
