"""Encode a first image and prompt, or decode the 81-frame SolarWM Wan recipe."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def camera_tokens(path):
    from solar.backends.wan22.runtime.data import (
        FX_NORM,
        FY_NORM,
        CameraGuards,
        _relative_c2w_fp32,
        _torch_invert_se3_fp32,
        latent_aligned_pixel_indices,
        load_camera_npz,
    )

    if path is None:
        view = torch.eye(4).repeat(21, 1, 1)
    else:
        mats, storage = load_camera_npz(Path(path).read_bytes(), "c2w")
        if len(mats) < 81:
            raise ValueError("Wan needs 81 or more pixel-frame c2w poses sampled at 16 fps")
        selected = np.asarray(mats[latent_aligned_pixel_indices(81)], dtype=np.float32)
        rel = _relative_c2w_fp32(selected, storage)
        validated = CameraGuards(max_rel_translation=20.0, max_camera_abs=20.0).apply(
            rel, audit_rows=21
        )
        view = _torch_invert_se3_fp32(torch.from_numpy(validated))
    k = torch.tensor([[FX_NORM, 0, 0.5], [0, FY_NORM, 0.5], [0, 0, 1]], dtype=torch.float32)
    return {
        "viewmats": view.repeat_interleave(405, dim=0).unsqueeze(0).contiguous(),
        "K": k.expand(1, 21 * 405, 3, 3).contiguous(),
    }


@torch.no_grad()
def prepare(args, vae, device):
    from PIL import Image, ImageOps
    from solar.backends.wan22.runtime.components import WanTextEncoder

    data = camera_tokens(args.camera)
    with Image.open(args.image) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = ImageOps.fit(rgb, (864, 480), method=Image.Resampling.LANCZOS)
        x = torch.tensor(np.asarray(pixels), device=device, dtype=torch.float32)
    x = (x / 127.5 - 1).permute(2, 0, 1)[None, :, None].to(torch.bfloat16)
    data["first_latent"] = (
        vae.encode(x.contiguous()).to(dtype=torch.bfloat16, device="cpu").contiguous()
    )
    enc = WanTextEncoder(
        args.base / "text_encoder/models_t5_umt5-xxl-enc-bf16.pth", args.base / "tokenizer"
    )
    enc.to(device, dtype=torch.bfloat16)
    data["prompt_embeds"] = (
        enc([args.prompt])["prompt_embeds"].to(dtype=torch.bfloat16, device="cpu").contiguous()
    )
    if any(not torch.isfinite(t).all() for t in data.values()):
        raise ValueError("non-finite conditioning")
    save_file(data, args.out)


@torch.no_grad()
def decode(args, vae, device):
    import imageio.v2 as imageio

    z = load_file(args.latents, device=str(device))["z"]
    frames = vae.decode(z)[0]
    if frames.shape[0] != 81 or not torch.isfinite(frames).all():
        raise ValueError("expected 81 finite frames from the Wan VAE")
    pixels = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
    imageio.mimwrite(
        args.out, pixels.cpu().numpy(), fps=16, quality=8, codec="libx264", macro_block_size=1
    )


def main():
    from solar.backends.wan22.runtime.components import Wan5BVAE

    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="command", required=True)
    prep = cmds.add_parser("prepare")
    dec = cmds.add_parser("decode")
    for sub in (prep, dec):
        sub.add_argument("--base", type=Path, required=True)
        sub.add_argument("--out", required=True)
    prep.add_argument("--image", required=True)
    prep.add_argument("--prompt", required=True)
    prep.add_argument("--camera")
    dec.add_argument("--latents", required=True)
    args = p.parse_args()
    device = torch.device("cuda:0")
    vae = Wan5BVAE(args.base / "vae/Wan2.2_VAE.pth").to(device, dtype=torch.bfloat16)
    (prepare if args.command == "prepare" else decode)(args, vae, device)


if __name__ == "__main__":
    main()
