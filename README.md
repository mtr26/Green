# Green Hunyuan3D Run Kit

## Recommendation

The plan is good, with one adjustment: start with `Hunyuan3D-2mv` for geometry, not Omni. The provided references already include front, side, and back views for both masked and unmasked versions, which is exactly the case where a multiview image-to-shape model is more useful than a single-image pass.

Use this order:

1. Generate two untextured geometry meshes with `Hunyuan3D-2mv`.
2. Inspect silhouettes, head/mask separation, boots, hands, and the vine shapes.
3. Only then do a texture pass.

Omni is interesting for controllable generation with additional signals such as point clouds, voxels, boxes, and skeletal pose, but it is not the cleanest first VM script target for these images. Hunyuan3D-2.1 is worth using for texture/PBR later, but its public shape path is single-image, while this project benefits from the multiview front/left/back set.

## Folder Layout

- `images/source/`: every PNG you provided, renamed descriptively
- `images/masked/`: curated masked inputs for generation
- `images/unmasked/`: curated unmasked inputs for generation
- `scripts/run_hunyuan3d_green.py`: VM inference script
- `outputs/`: expected output folder

The two unmasked three-quarter images are identical. Both are preserved in `images/source/`; only one is used in `images/unmasked/`.

## VM Setup

On the L40S VM:

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
cd Hunyuan3D-2
conda create -n hy3d python=3.10 -y
conda activate hy3d
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

For texturing with the Hunyuan3D-2 repo, also install the rasterizer/render pieces described in that repo:

```bash
cd hy3dgen/texgen/custom_rasterizer
python3 setup.py install
cd ../../..
cd hy3dgen/texgen/differentiable_renderer
python3 setup.py install
cd ../../..
```

## Geometry Run

Copy this whole `Green` folder to the VM, then from anywhere:

```bash
python /path/to/Green/scripts/run_hunyuan3d_green.py --root /path/to/Green
```

Expected outputs:

```text
Green/outputs/green_masked_geometry.glb
Green/outputs/green_unmasked_geometry.glb
```

For a quick preview run:

```bash
python /path/to/Green/scripts/run_hunyuan3d_green.py --root /path/to/Green --turbo
```

For only one version:

```bash
python /path/to/Green/scripts/run_hunyuan3d_green.py --root /path/to/Green --models masked
python /path/to/Green/scripts/run_hunyuan3d_green.py --root /path/to/Green --models unmasked
```

## Experimental Texture Run

Texture is intentionally opt-in:

```bash
python /path/to/Green/scripts/run_hunyuan3d_green.py --root /path/to/Green --texture
```

Expected textured outputs:

```text
Green/outputs/green_masked_textured.glb
Green/outputs/green_unmasked_textured.glb
```

This uses the Hunyuan3D-2 paint pipeline by default because it matches the multiview script API. For production-quality material, the next iteration should try Hunyuan3D-2.1 PBR texturing after the geometry looks acceptable.

## Notes

- The script removes the studio background by default and saves preprocessed images under `outputs/*_preprocessed/`.
- The three-quarter references are saved as previews but are not passed into the geometry model, because the official multiview shape path expects `front`, `left`, and `back`.
- An L40S has enough VRAM for these runs. The Hunyuan3D docs list much lower requirements than 48 GB for both Hunyuan3D-2 and 2.1 shape/texture passes.
