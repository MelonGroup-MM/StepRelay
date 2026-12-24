"""Prepare an image and a prompt, or decode latents using the upstream minWM codec."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from minwm.modeling.hy15 import AutoencoderKLConv3D
from minwm.modeling.hy15.adapter import HYAdapter
from safetensors.torch import load_file, save_file


@torch.no_grad()
def prepare(args, vae, device):
    from minwm.modeling.hy15 import TextEncoder, VisionEncoder
    from minwm.modeling.hy15.encoders import PROMPT_TEMPLATE
    from minwm.processors.camera import make_camera_tensors
    from minwm.processors.hy import HYConditioning

    viewmats, Ks = make_camera_tensors(args.camera)
    if viewmats.shape[1] != 20:
        raise ValueError("use a camera path with 19 movements for the 77-frame example")
    prompt = PROMPT_TEMPLATE["li-dit-encode-video-json"]
    text = TextEncoder(
        text_encoder_type="llm",
        tokenizer_type="llm",
        text_encoder_precision="fp16",
        text_encoder_path=str(args.base / "text_encoder/llm"),
        max_length=1000,
        prompt_template=prompt,
        prompt_template_video=prompt,
        hidden_state_skip_layer=2,
        apply_final_norm=False,
        device=device,
    ).eval()
    vision = VisionEncoder(
        vision_encoder_type="siglip",
        vision_encoder_precision="fp16",
        vision_encoder_path=str(args.base / "vision_encoder/siglip"),
        device=device,
    ).eval()
    runtime = SimpleNamespace(
        device=device,
        dtype=torch.bfloat16,
        inference_cfg={"latent_shape": (32, 30, 52)},
        components={"text_encoder": text, "vision_encoder": vision, "vae": vae},
    )
    batch = HYConditioning()({"prompts": [args.prompt], "image": str(args.image)}, runtime)
    inputs = {k: v.detach().cpu().contiguous() for k, v in batch.items() if torch.is_tensor(v)}
    inputs.update(viewmats=viewmats.contiguous(), Ks=Ks.contiguous())
    save_file(inputs, args.out)


@torch.no_grad()
def decode(args, vae, device):
    import imageio.v2 as imageio

    adapter = HYAdapter(task_type="i2v", text_len=1000, text_dim=3584, dtype="bfloat16")
    z = load_file(args.latents, device="cuda:0")["z"]
    frames = adapter.decode_latents(vae, z)[0]
    if frames.shape[0] != 77 or not torch.isfinite(frames).all():
        raise ValueError("expected 77 finite frames from the Hunyuan VAE")
    pixels = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
    imageio.mimwrite(
        args.out, pixels.cpu().numpy(), fps=16, quality=8, codec="libx264", macro_block_size=1
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("prepare")
    dec = commands.add_parser("decode")
    for cmd in (enc, dec):
        cmd.add_argument(
            "--base", type=Path, required=True, help="HunyuanVideo-1.5 installation"
        )
        cmd.add_argument("--out", required=True)
    enc.add_argument("--image", type=Path, required=True)
    enc.add_argument("--prompt", required=True)
    enc.add_argument("--camera", default="w*19", help="minWM camera sequence")
    dec.add_argument("--latents", required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    vae = AutoencoderKLConv3D.from_pretrained(
        str(args.base / "vae"), torch_dtype=torch.bfloat16
    )
    vae.eval().requires_grad_(False).to(device)
    if args.command == "prepare":
        prepare(args, vae, device)
    else:
        decode(args, vae, device)


if __name__ == "__main__":
    main()
