from pathlib import Path
from typing import Union

import drjit as dr
import mitsuba as mi
import torch

from nerad.model.config import RenderingConfig
from nerad.utils.image_utils import save_image
from typing import Union, Tuple

def mis_weight(pdf_a, pdf_b):
    pdf_a *= pdf_a
    pdf_b *= pdf_b
    w = pdf_a / (pdf_a + pdf_b)
    return dr.detach(dr.select(dr.isfinite(w), w, 0))


def process_nerad_output(img):
    residual = img[:, :, -3:]
    LHS = img[:, :, -7:-3]
    RHS = img[:, :, :-7]
    return residual, LHS, RHS

def process_nerf_output(img):
    rgb_fine = img[:, :, :-3]
    rgb_coarse = img[:, :, -3:]
    return rgb_fine, rgb_coarse

def process_visual_output(img):
    residual = img[:, :, 8:11]
    LHS = img[:, :, 4:7]
    RHS = img[:, :, 0:3]
    vMF13 = img[:, :, 11:14]
    vMF46 = img[:, :, 14:17]
    vMF78 = img[:, :, 17:20]
    bsdfpdf = img[:, :, 20:23]
    bsdfval = img[:,:,23:26]
    bsdfval_guiding = img[:,:,26:29]
    bsdf_val_pdf = img[:,:,29:32]
    rgbNee = img[:,:,32:35]
    return residual, LHS, RHS, vMF13, vMF46, vMF78, bsdfpdf,bsdfval,bsdfval_guiding, bsdf_val_pdf,rgbNee


def render_and_save_image(
    folder: Path,
    name: str,
    scene: mi.Scene,
    integrator: mi.Integrator,
    rendering: RenderingConfig,
    sensor: Union[int, mi.Sensor] = 0,
    formats: list[str] = None,
) -> list[mi.Bitmap]:
    if formats is None:
        formats = ["png", "exr"]

    with torch.no_grad():
        with dr.suspend_grad():
            img = mi.render(scene, spp=rendering.spp, integrator=integrator, sensor=sensor)

            if "nerad" in rendering.integrator or "NPM" in rendering.integrator:
                _, LHS, RHS = process_nerad_output(img)
                save_image(folder / "rhs", name, formats, RHS)
                save_image(folder / "lhs", name, formats, LHS)
                return [LHS, RHS]
            elif "combine" in rendering.integrator:
                print("img render_and_save_image", img)
                residual, LHS, RHS= process_nerad_output(img)
                save_image(folder / "rhs", name, formats, RHS)
                save_image(folder / "lhs", name, formats, LHS)
                save_image(folder / "residual", name, formats, residual)
                return [LHS, RHS]
            else:
                save_image(folder, name, formats, img)
                return [img]

def visualize_and_save_image(
    folder: Path,
    name: str,
    scene: mi.Scene,
    integrator: mi.Integrator,
    rendering: RenderingConfig,
    sensor: Union[int, mi.Sensor] = 0,
    formats: list[str] = None,
) -> list[mi.Bitmap]:
    if formats is None:
        formats = ["png", "exr"]

    with torch.no_grad():
        with dr.suspend_grad():
            img = mi.render(scene, spp=rendering.spp, integrator=integrator, sensor=sensor)

            if "NPM" in rendering.integrator:
                _, LHS, RHS = process_nerad_output(img)
                save_image(folder / "rhs", name, formats, RHS)
                save_image(folder / "lhs", name, formats, LHS)
                return [LHS, RHS]
            elif "combine" in rendering.integrator:
                print("img visualize_and_save_image", img)
                residual, LHS, RHS, vMF13, vMF46, vMF78, bsdfpdf,bsdfval,bsdfval_guiding, bsdf_val_pdf,rgbNee = process_visual_output(img)
                save_image(folder / "visualize_rhs", name, formats, RHS)
                save_image(folder / "visualize_lhs", name, formats, LHS)
                save_image(folder / "visualize_residual", name, formats, residual)
                save_image(folder / "vMF13", name, formats, vMF13)
                save_image(folder / "vMF46", name, formats, vMF46)
                save_image(folder / "vMF78", name, formats, vMF78)
                save_image(folder / "bsdfpdf", name, formats,bsdfpdf)
                save_image(folder / "bsdfval", name, formats,bsdfval)
                save_image(folder / "bsdf_val_pdf", name, formats,bsdf_val_pdf)
                save_image(folder / "bsdfval_guiding", name, formats,bsdfval_guiding)
                save_image(folder / "rgbNee", name, formats,rgbNee)
                return [LHS, RHS]
            else:
                save_image(folder, name, formats, img)
                return [img]
