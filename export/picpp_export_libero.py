#!/usr/bin/env python3
"""Export the DiT4DiT LIBERO checkpoint into a picpp asset directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from DiT4DiT.model.framework.base_framework import baseframework

MODEL_NAME = "dit4dit"
VIEW_HEIGHT = 224
VIEW_WIDTH = 224
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 448
STATE_DIM = 16
ACTION_DIM = 8
ACTION_HORIZON = 8
ACTION_STEPS = 10
NUM_TIMESTEP_BUCKETS = 1000
CONDITIONAL_FRAME_TIMESTEP = 0.0001
SEED = 42
DEFAULT_PROMPT = "Pick the akita black bowl from table center and place it on the plate"


class CosmosVaeEncodeExport(torch.nn.Module):
    def __init__(self, vae, latents_mean: torch.Tensor, latents_std: torch.Tensor) -> None:
        super().__init__()
        self.vae = vae
        self.register_buffer("latents_mean", latents_mean)
        self.register_buffer("latents_std", latents_std)

    def forward(self, video_bcthw: torch.Tensor, sample_noise: torch.Tensor) -> torch.Tensor:
        posterior = self.vae.encode(video_bcthw).latent_dist
        latents_raw = posterior.mean + posterior.std * sample_noise
        mean = self.latents_mean
        std = self.latents_std
        if mean.ndim == 5 and mean.shape[2] >= latents_raw.shape[2]:
            mean = mean[:, :, : latents_raw.shape[2]]
        if std.ndim == 5 and std.shape[2] >= latents_raw.shape[2]:
            std = std[:, :, : latents_raw.shape[2]]
        return (latents_raw.float() - mean.float()) / std.float()


class CosmosFeatureExport(torch.nn.Module):
    def __init__(self, extractor, conditional_frame_timestep: float) -> None:
        super().__init__()
        self.transformer = extractor.transformer
        self.extract_layer = int(extractor.extract_layer)
        self.conditional_frame_timestep = float(conditional_frame_timestep)
        self.hidden = None
        self.transformer.transformer_blocks[self.extract_layer].register_forward_hook(self.capture_hidden)

    def capture_hidden(self, module, inputs, output) -> None:
        if torch.is_tensor(output):
            self.hidden = output
        else:
            self.hidden = output[0]

    def forward(
        self,
        latents: torch.Tensor,
        cond_latents: torch.Tensor,
        cond_mask: torch.Tensor,
        cond_indicator: torch.Tensor,
        prompt_embeds: torch.Tensor,
        padding_mask: torch.Tensor,
        sigma_t: torch.Tensor,
    ) -> torch.Tensor:
        self.hidden = None
        dtype = prompt_embeds.dtype
        cond_mask_t = cond_mask.to(dtype=dtype)
        cond_timestep = torch.ones_like(cond_indicator).to(dtype=dtype) * self.conditional_frame_timestep
        sigma = sigma_t.reshape(1, 1, 1, 1, 1).to(dtype=dtype)
        in_latents = cond_mask_t * cond_latents.to(dtype=dtype) + (1.0 - cond_mask_t) * latents.to(dtype=dtype)
        in_timestep = cond_indicator.to(dtype=dtype) * cond_timestep + (1.0 - cond_indicator.to(dtype=dtype)) * sigma
        self.transformer(
            hidden_states=in_latents,
            condition_mask=cond_mask_t,
            timestep=in_timestep,
            encoder_hidden_states=prompt_embeds,
            padding_mask=padding_mask.to(dtype=dtype),
            return_dict=False,
        )
        hidden = self.hidden
        if hidden.ndim == 5:
            batch, channels, frames, height, width = hidden.shape
            hidden = hidden.permute(0, 2, 3, 4, 1).contiguous().view(batch, frames * height * width, channels)
        return hidden


class ActionLoopExport(torch.nn.Module):
    def __init__(self, action_model) -> None:
        super().__init__()
        self.action_model = action_model

    def forward(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor,
        initial_actions: torch.Tensor,
    ) -> torch.Tensor:
        actions = initial_actions
        batch_size = vl_embs.shape[0]
        state_features = self.action_model.state_encoder(state)
        dt = 1.0 / float(ACTION_STEPS)
        for step in range(ACTION_STEPS):
            t_cont = 1.0 - float(step) / float(ACTION_STEPS)
            t_discretized = int(t_cont * NUM_TIMESTEP_BUCKETS)
            timesteps = torch.full(
                size=(batch_size,),
                fill_value=t_discretized,
                device=vl_embs.device,
                dtype=torch.long,
            )
            action_features = self.action_model.action_encoder(actions, timesteps)
            if self.action_model.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=vl_embs.device)
                action_features = action_features + self.action_model.position_embedding(pos_ids).unsqueeze(0)
            sa_embs = torch.cat((state_features, action_features), dim=1)
            model_output = self.action_model.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps,
            )
            pred = self.action_model.action_decoder(model_output)
            pred_velocity = pred[:, -ACTION_HORIZON:]
            actions = actions - dt * pred_velocity
        return actions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opset", default=18, type=int)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", type=Path)
    return parser.parse_args()


def prompt_list(args: argparse.Namespace) -> list[str]:
    prompts = [args.prompt]
    if args.prompt_file:
        prompts = [line.strip() for line in args.prompt_file.read_text().splitlines() if line.strip()]
    return prompts


def pad_video_to_num_frames(video_bcthw: torch.Tensor, num_frames_out: int) -> torch.Tensor:
    frames = int(video_bcthw.shape[2])
    if frames >= num_frames_out:
        return video_bcthw
    pad = torch.zeros(
        (
            video_bcthw.shape[0],
            video_bcthw.shape[1],
            num_frames_out - frames,
            video_bcthw.shape[3],
            video_bcthw.shape[4],
        ),
        device=video_bcthw.device,
        dtype=video_bcthw.dtype,
    )
    return torch.cat([video_bcthw, pad], dim=2)


def build_cosmos_inputs(model, prompt: str, device: torch.device):
    extractor = model.backbone_interface.extractor
    image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    backbone_inputs = model.backbone_interface.build_cosmos_inputs(images=[[image]], instructions=[prompt])
    videos = backbone_inputs["videos"].to(device=device)
    videos_bcthw = extractor._coerce_videos_to_bcthw(videos, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    videos_bcthw = videos_bcthw.to(device=device, dtype=extractor.vae.dtype)
    data_cfg = model.config.datasets.vla_data
    video_delta = list(data_cfg.video_delta_indices)
    ratio = int(data_cfg.action_video_freq_ratio)
    video_padded = pad_video_to_num_frames(videos_bcthw, len(range(0, len(video_delta), ratio)))
    prompt_embeds, _ = extractor.encode_prompt(
        prompt=[prompt],
        device=device,
        dtype=extractor.text_encoder.dtype,
        max_sequence_length=extractor.max_sequence_length,
    )
    return video_padded, prompt_embeds


def build_cosmos_constants(model, video_padded: torch.Tensor, device: torch.device):
    extractor = model.backbone_interface.extractor
    posterior = extractor.vae.encode(video_padded).latent_dist
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    sample_noise = torch.randn(
        posterior.mean.shape,
        generator=generator,
        device=device,
        dtype=posterior.mean.dtype,
    )
    latents_raw = posterior.mean + posterior.std * sample_noise
    mean = extractor.latents_mean.to(device=device, dtype=torch.float32)
    std = extractor.latents_std.to(device=device, dtype=torch.float32)
    if mean.ndim == 5 and mean.shape[2] >= latents_raw.shape[2]:
        mean = mean[:, :, : latents_raw.shape[2]]
    if std.ndim == 5 and std.shape[2] >= latents_raw.shape[2]:
        std = std[:, :, : latents_raw.shape[2]]
    cond_latents = (latents_raw.float() - mean) / std
    latents = torch.randn(cond_latents.shape, generator=generator, device=device, dtype=torch.float32)

    batch, _, frames, height, width = cond_latents.shape
    ones = torch.ones((batch, 1, frames, height, width), device=device, dtype=torch.float32)
    cond_indicator = torch.zeros((batch, 1, frames, 1, 1), device=device, dtype=torch.float32)
    temporal_factor = int(extractor.vae_scale_factor_temporal or 1)
    cond_frames = min(frames, (1 - 1) // max(temporal_factor, 1) + 1)
    cond_indicator[:, :, :cond_frames] = 1.0
    cond_mask = cond_indicator * ones

    extractor.scheduler.set_timesteps(1, device=device)
    sigma_t = torch.tensor([extractor.scheduler.sigmas[0].item()], device=device, dtype=torch.float32)
    padding_mask = torch.zeros((1, 1, IMAGE_HEIGHT, IMAGE_WIDTH), device=device, dtype=torch.float32)
    return latents, cond_latents, cond_mask, cond_indicator, sample_noise, sigma_t, padding_mask


def write_prompt_cache(model, prompts: list[str], output_dir: Path, device: torch.device) -> list[dict[str, str]]:
    extractor = model.backbone_interface.extractor
    cache_dir = output_dir / "prompt_embeds"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for prompt in prompts:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        embeds, _ = extractor.encode_prompt(
            prompt=[prompt],
            device=device,
            dtype=extractor.text_encoder.dtype,
            max_sequence_length=extractor.max_sequence_length,
        )
        np.savez(cache_dir / f"{digest}.npz", prompt_embeds=embeds.detach().cpu().numpy())
        rows.append({"task": prompt, "file": f"prompt_embeds/{digest}.npz"})
    return rows


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    onnx_dir = output_dir / "onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model = baseframework.from_pretrained(str(args.checkpoint)).to(device).eval()
    model.action_model.num_inference_timesteps = ACTION_STEPS
    model.action_model.config.num_inference_timesteps = ACTION_STEPS

    prompts = prompt_list(args)
    video_padded, prompt_embeds = build_cosmos_inputs(model, prompts[0], device)
    latents, cond_latents, cond_mask, cond_indicator, sample_noise, sigma_t, padding_mask = build_cosmos_constants(
        model,
        video_padded,
        device,
    )

    state = torch.zeros((1, 1, STATE_DIM), device=device, dtype=prompt_embeds.dtype)
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    initial_actions = torch.randn(
        (1, ACTION_HORIZON, ACTION_DIM),
        generator=generator,
        device=device,
        dtype=prompt_embeds.dtype,
    )

    vae_export = CosmosVaeEncodeExport(
        model.backbone_interface.extractor.vae,
        model.backbone_interface.extractor.latents_mean.to(device=device),
        model.backbone_interface.extractor.latents_std.to(device=device),
    ).eval()
    feature_export = CosmosFeatureExport(
        model.backbone_interface.extractor,
        CONDITIONAL_FRAME_TIMESTEP,
    ).eval()
    action_export = ActionLoopExport(model.action_model).eval()

    with torch.no_grad():
        vl_embs = feature_export(latents, cond_latents, cond_mask, cond_indicator, prompt_embeds, padding_mask, sigma_t)
        normalized_actions = action_export(vl_embs, state, initial_actions)

        torch.onnx.export(
            vae_export,
            (video_padded, sample_noise),
            onnx_dir / "cosmos_vae_encode.onnx",
            input_names=["video_bcthw", "sample_noise"],
            output_names=["cond_latents"],
            opset_version=args.opset,
        )
        torch.onnx.export(
            feature_export,
            (latents, cond_latents, cond_mask, cond_indicator, prompt_embeds, padding_mask, sigma_t),
            onnx_dir / "cosmos_feature.onnx",
            input_names=[
                "latents",
                "cond_latents",
                "cond_mask",
                "cond_indicator",
                "prompt_embeds",
                "padding_mask",
                "sigma_t",
            ],
            output_names=["vl_embs"],
            opset_version=args.opset,
        )
        torch.onnx.export(
            action_export,
            (vl_embs, state, initial_actions),
            onnx_dir / "action_loop.onnx",
            input_names=["vl_embs", "state", "initial_actions"],
            output_names=["normalized_actions"],
            opset_version=args.opset,
        )

    run_dir = args.checkpoint.parents[1]
    shutil.copy2(run_dir / "config.yaml", output_dir / "config.yaml")
    shutil.copy2(run_dir / "dataset_statistics.json", output_dir / "dataset_statistics.json")
    prompt_rows = write_prompt_cache(model, prompts, output_dir, device)
    (output_dir / "prompt_cache_index.json").write_text(json.dumps(prompt_rows, indent=2) + "\n")
    np.savez(output_dir / "initial_actions.npz", actions=initial_actions.detach().cpu().numpy())
    np.savez(
        output_dir / "cosmos_constants.npz",
        latents=latents.detach().cpu().numpy(),
        cond_mask=cond_mask.detach().cpu().numpy(),
        cond_indicator=cond_indicator.detach().cpu().numpy(),
        sample_noise=sample_noise.detach().cpu().numpy(),
        sigma_t=sigma_t.detach().cpu().numpy(),
        padding_mask=padding_mask.detach().cpu().numpy(),
    )
    np.savez(
        output_dir / "torch_reference.npz",
        vl_embs=vl_embs.detach().cpu().numpy(),
        normalized_actions=normalized_actions.detach().cpu().numpy(),
    )

    manifest = {
        "model": MODEL_NAME,
        "checkpoint": str(args.checkpoint),
        "seed": SEED,
        "inputs": {
            "views": 2,
            "view_size": [VIEW_HEIGHT, VIEW_WIDTH],
            "concat_image_size": [IMAGE_HEIGHT, IMAGE_WIDTH],
            "state_dim": STATE_DIM,
        },
        "cosmos": {
            "extract_layer": int(model.backbone_interface.extractor.extract_layer),
            "conditional_frame_timestep": CONDITIONAL_FRAME_TIMESTEP,
            "prompt_embeds_shape": list(prompt_embeds.shape),
            "vl_embs_shape": list(vl_embs.shape),
            "latents_shape": list(latents.shape),
        },
        "action": {
            "dim": ACTION_DIM,
            "horizon": ACTION_HORIZON,
            "steps": ACTION_STEPS,
            "num_timestep_buckets": NUM_TIMESTEP_BUCKETS,
        },
        "onnx": {
            "cosmos_vae_encode": "onnx/cosmos_vae_encode.onnx",
            "cosmos_feature": "onnx/cosmos_feature.onnx",
            "action_loop": "onnx/action_loop.onnx",
        },
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
