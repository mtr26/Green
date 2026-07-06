#!/usr/bin/env python3
"""Generate the Green masked and unmasked meshes with Hunyuan3D-2mv.

Run this from a VM where the Tencent-Hunyuan/Hunyuan3D-2 repository has been
installed with `pip install -e .`.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


MULTIVIEW_KEYS = ("front", "left", "back")

IMAGE_SETS: Mapping[str, Mapping[str, str]] = {
    "masked": {
        "front": "images/masked/front.png",
        "left": "images/masked/left.png",
        "back": "images/masked/back.png",
        "three_quarter_front": "images/masked/three_quarter_front.png",
    },
    "unmasked": {
        "front": "images/unmasked/front.png",
        "left": "images/unmasked/left.png",
        "back": "images/unmasked/back.png",
        "three_quarter_front": "images/unmasked/three_quarter_front.png",
    },
}


@dataclass(frozen=True)
class OutputPaths:
    mesh: Path
    textured_mesh: Path
    preview_dir: Path


def script_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_multiview_paths(root: Path, image_set: str) -> dict[str, Path]:
    if image_set not in IMAGE_SETS:
        raise ValueError(f"Unknown image set {image_set!r}; choose from {sorted(IMAGE_SETS)}")

    return {
        key: root / IMAGE_SETS[image_set][key]
        for key in MULTIVIEW_KEYS
    }


def output_paths(output_root: Path, image_set: str, textured: bool) -> OutputPaths:
    del textured
    return OutputPaths(
        mesh=output_root / f"green_{image_set}_geometry.glb",
        textured_mesh=output_root / f"green_{image_set}_textured.glb",
        preview_dir=output_root / f"{image_set}_preprocessed",
    )


def default_shape_subfolder(turbo: bool) -> str:
    if turbo:
        return "hunyuan3d-dit-v2-mv-turbo"
    return "hunyuan3d-dit-v2-mv"


def default_steps(turbo: bool) -> int:
    if turbo:
        return 5
    return 50


def validate_images(root: Path, image_set: str) -> None:
    missing = [
        root / relative_path
        for relative_path in IMAGE_SETS[image_set].values()
        if not (root / relative_path).exists()
    ]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing input images for {image_set}:\n{formatted}")


def has_alpha(image) -> bool:
    if image.mode != "RGBA":
        return False
    alpha_min, alpha_max = image.getchannel("A").getextrema()
    return alpha_min < alpha_max or alpha_min < 255


def load_condition_image(path: Path, background_remover, remove_background: bool):
    from PIL import Image

    image = Image.open(path)
    rgba = image.convert("RGBA")
    if remove_background and background_remover is not None and not has_alpha(rgba):
        rgba = background_remover(image.convert("RGB")).convert("RGBA")
    return rgba


def prepare_image_set(
    root: Path,
    image_set: str,
    background_remover,
    remove_background: bool,
    preview_dir: Path,
    save_previews: bool,
):
    prepared = {}
    for key, relative_path in IMAGE_SETS[image_set].items():
        prepared[key] = load_condition_image(
            root / relative_path,
            background_remover=background_remover,
            remove_background=remove_background,
        )

    if save_previews:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for key, image in prepared.items():
            image.save(preview_dir / f"{key}.png")

    return {key: prepared[key] for key in MULTIVIEW_KEYS}, prepared


def load_shape_pipeline(args):
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    subfolder = args.shape_subfolder or default_shape_subfolder(args.turbo)
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.shape_model,
        subfolder=subfolder,
        variant=args.variant,
    )
    if args.device and hasattr(pipeline, "to"):
        pipeline.to(args.device)
    if args.turbo:
        pipeline.enable_flashvdm()
    return pipeline


def load_background_remover(enabled: bool):
    if not enabled:
        return None
    from hy3dgen.rembg import BackgroundRemover

    return BackgroundRemover()


def load_paint_pipeline(args):
    if not args.texture:
        return None
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    kwargs = {}
    if args.paint_subfolder:
        kwargs["subfolder"] = args.paint_subfolder
    return Hunyuan3DPaintPipeline.from_pretrained(args.paint_model, **kwargs)


def texture_images(prepared: Mapping[str, object], texture_views: str):
    if texture_views == "front":
        return prepared["front"]
    return [prepared[key] for key in MULTIVIEW_KEYS]


def run_one(image_set: str, args, shape_pipeline, paint_pipeline) -> None:
    root = args.root.resolve()
    validate_images(root, image_set)

    paths = output_paths(args.output_dir.resolve(), image_set, textured=args.texture)
    paths.mesh.parent.mkdir(parents=True, exist_ok=True)

    background_remover = load_background_remover(not args.no_rembg)
    mv_images, all_images = prepare_image_set(
        root=root,
        image_set=image_set,
        background_remover=background_remover,
        remove_background=not args.no_rembg,
        preview_dir=paths.preview_dir,
        save_previews=args.save_previews,
    )

    import torch

    steps = args.steps if args.steps is not None else default_steps(args.turbo)
    print(f"[{image_set}] generating geometry with {steps} steps")
    start = time.time()
    mesh = shape_pipeline(
        image=mv_images,
        num_inference_steps=steps,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        generator=torch.manual_seed(args.seed),
        output_type=args.output_type,
    )[0]
    mesh.export(paths.mesh)
    print(f"[{image_set}] geometry saved to {paths.mesh} in {time.time() - start:.1f}s")

    if paint_pipeline is not None:
        print(f"[{image_set}] applying experimental Hunyuan3D-Paint texture")
        start = time.time()
        textured = paint_pipeline(
            mesh,
            image=texture_images(all_images, args.texture_views),
        )
        textured.export(paths.textured_mesh)
        print(f"[{image_set}] texture saved to {paths.textured_mesh} in {time.time() - start:.1f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate masked and unmasked Green character meshes with Hunyuan3D-2mv.",
    )
    parser.add_argument("--root", type=Path, default=script_root(), help="Path to the Green folder.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder for generated meshes.")
    parser.add_argument("--models", nargs="+", choices=sorted(IMAGE_SETS), default=sorted(IMAGE_SETS))
    parser.add_argument("--shape-model", default="tencent/Hunyuan3D-2mv")
    parser.add_argument("--shape-subfolder", default=None)
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--turbo", action="store_true", help="Use the 5-step turbo multiview model.")
    parser.add_argument("--steps", type=int, default=None, help="Override diffusion steps.")
    parser.add_argument("--octree-resolution", type=int, default=380)
    parser.add_argument("--num-chunks", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-type", default="trimesh")
    parser.add_argument("--no-rembg", action="store_true", help="Do not remove the studio background.")
    parser.add_argument("--save-previews", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--texture", action="store_true", help="Also run Hunyuan3D-Paint after geometry.")
    parser.add_argument("--paint-model", default="tencent/Hunyuan3D-2")
    parser.add_argument("--paint-subfolder", default="hunyuan3d-paint-v2-0-turbo")
    parser.add_argument("--texture-views", choices=("front", "all"), default="all")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.root / "outputs"
    return args


def main() -> None:
    args = parse_args()
    shape_pipeline = load_shape_pipeline(args)
    paint_pipeline = load_paint_pipeline(args)

    for image_set in args.models:
        run_one(image_set, args, shape_pipeline, paint_pipeline)


if __name__ == "__main__":
    main()
