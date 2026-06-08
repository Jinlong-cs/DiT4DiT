#!/usr/bin/env python3
"""Export the DiT4DiT LIBERO checkpoint into a picpp asset directory."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos import CosmosTransformer3DModel
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from DiT4DiT.model.modules.action_model.ActionDiT import get_action_model

MODEL_NAME = "dit4dit"
VIEW_HEIGHT = 224
VIEW_WIDTH = 224
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 448
STATE_DIM = 16
LATENT_CHANNELS = 16
LATENT_FRAMES = 2
LATENT_HEIGHT = 28
LATENT_WIDTH = 56
VL_TOKENS = 784
VL_DIM = 2048
ACTION_DIM = 8
ACTION_HORIZON = 8
ACTION_STEPS = 10
NUM_TIMESTEP_BUCKETS = 1000
CONDITIONAL_FRAME_TIMESTEP = 0.0001
MAX_SEQUENCE_LENGTH = 512
TEXT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SEED = 42
DEFAULT_PROMPT = "Pick the akita black bowl from table center and place it on the plate"
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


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
        return ((latents_raw.float() - mean.float()) / std.float()).reshape(
            1,
            LATENT_CHANNELS,
            LATENT_FRAMES,
            LATENT_HEIGHT,
            LATENT_WIDTH,
        )


class CosmosFeatureExport(torch.nn.Module):
    def __init__(self, transformer, extract_layer: int, conditional_frame_timestep: float) -> None:
        super().__init__()
        self.transformer = transformer
        self.conditional_frame_timestep = float(conditional_frame_timestep)
        self.hidden = None
        self.transformer.transformer_blocks[int(extract_layer)].register_forward_hook(self.capture_hidden)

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
        return hidden.reshape(1, VL_TOKENS, VL_DIM)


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
    parser.add_argument("--text-device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float16")
    parser.add_argument("--opset", default=18, type=int)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--text-model", default=TEXT_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("vae", "feature", "action"),
        default=["vae", "feature", "action"],
    )
    return parser.parse_args()


def prompt_list(args: argparse.Namespace) -> list[str]:
    prompts = [args.prompt]
    if args.prompt_file:
        prompts = [line.strip() for line in args.prompt_file.read_text().splitlines() if line.strip()]
    return prompts


def load_prefixed_state(module: torch.nn.Module, state_dict: dict[str, torch.Tensor], prefix: str) -> None:
    sub_state = {key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)}
    module.load_state_dict(sub_state, strict=True)


def build_text_encoder(
    args: argparse.Namespace,
    state_dict: dict[str, torch.Tensor],
    text_device: torch.device,
    dtype: torch.dtype,
):
    text_config = AutoConfig.from_pretrained(args.text_model, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=args.local_files_only)
    text_encoder = Qwen2_5_VLForConditionalGeneration(text_config).to(device=text_device, dtype=dtype).eval()
    load_prefixed_state(text_encoder, state_dict, "backbone_interface.extractor.text_encoder.")
    return tokenizer, text_encoder


def build_transformer(state_dict: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype):
    transformer = CosmosTransformer3DModel(
        in_channels=17,
        out_channels=16,
        num_attention_heads=16,
        attention_head_dim=128,
        num_layers=28,
        mlp_ratio=4.0,
        text_embed_dim=1024,
        adaln_lora_dim=256,
        max_size=(128, 240, 240),
        patch_size=(1, 2, 2),
        rope_scale=(2.0, 1.0, 1.0),
        concat_padding_mask=True,
        extra_pos_embed_type=None,
        use_crossattn_projection=True,
        crossattn_proj_in_channels=100352,
        encoder_hidden_states_channels=1024,
    ).to(device=device, dtype=dtype).eval()
    load_prefixed_state(transformer, state_dict, "backbone_interface.extractor.transformer.")
    return transformer


def build_vae(state_dict: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype):
    vae = AutoencoderKLWan().to(device=device, dtype=dtype).eval()
    load_prefixed_state(vae, state_dict, "backbone_interface.extractor.vae.")
    return vae


def build_action_model(config, state_dict: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype):
    config.framework.action_model.num_inference_timesteps = ACTION_STEPS
    action_model = get_action_model(config=config).to(device=device, dtype=dtype).eval()
    load_prefixed_state(action_model, state_dict, "action_model.")
    return action_model


def encode_prompt(tokenizer, text_encoder, prompt: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    conversations = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful assistant who will provide prompts to an image generator.",
                }
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    input_ids = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=False,
        add_vision_id=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        padding="max_length",
    )
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    outputs = text_encoder(input_ids, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    normalized_hidden_states = []
    for layer_index in range(1, len(hidden_states)):
        hidden = hidden_states[layer_index]
        hidden = (hidden - hidden.mean(dim=-1, keepdim=True)) / (hidden.std(dim=-1, keepdim=True) + 1e-8)
        normalized_hidden_states.append(hidden)
    return torch.cat(normalized_hidden_states, dim=-1).to(dtype=dtype, device=device)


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


def build_video_input(config, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    data_cfg = config.datasets.vla_data
    video_delta = list(data_cfg.video_delta_indices)
    ratio = int(data_cfg.action_video_freq_ratio)
    video = torch.full((1, 3, 1, IMAGE_HEIGHT, IMAGE_WIDTH), -1.0, device=device, dtype=dtype)
    return pad_video_to_num_frames(video, len(range(0, len(video_delta), ratio)))


def build_cosmos_constants(vae, scheduler, video_padded: torch.Tensor, device: torch.device):
    posterior = vae.encode(video_padded).latent_dist
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    sample_noise = torch.randn(
        posterior.mean.shape,
        generator=generator,
        device=device,
        dtype=posterior.mean.dtype,
    )
    latents_raw = posterior.mean + posterior.std * sample_noise
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    cond_latents = (latents_raw.float() - mean) / std
    latents = torch.randn(cond_latents.shape, generator=generator, device=device, dtype=torch.float32)

    batch, _, frames, height, width = cond_latents.shape
    ones = torch.ones((batch, 1, frames, height, width), device=device, dtype=torch.float32)
    cond_indicator = torch.zeros((batch, 1, frames, 1, 1), device=device, dtype=torch.float32)
    temporal_factor = int(2 ** sum(vae.temperal_downsample))
    cond_frames = min(frames, (1 - 1) // max(temporal_factor, 1) + 1)
    cond_indicator[:, :, :cond_frames] = 1.0
    cond_mask = cond_indicator * ones

    scheduler.set_timesteps(1, device=device)
    sigma_t = torch.tensor([scheduler.sigmas[0].item()], device=device, dtype=torch.float32)
    padding_mask = torch.zeros((1, 1, IMAGE_HEIGHT, IMAGE_WIDTH), device=device, dtype=torch.float32)
    return latents, cond_latents, cond_mask, cond_indicator, sample_noise, sigma_t, padding_mask


def write_prompt_cache(
    tokenizer,
    text_encoder,
    prompts: list[str],
    output_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[dict[str, str]], torch.Tensor]:
    cache_dir = output_dir / "prompt_embeds"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    first_prompt_embeds = None
    for prompt in prompts:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        embeds = encode_prompt(tokenizer, text_encoder, prompt, device, dtype)
        if first_prompt_embeds is None:
            first_prompt_embeds = embeds
        np.savez(cache_dir / f"{digest}.npz", prompt_embeds=embeds.detach().cpu().numpy())
        rows.append({"task": prompt, "file": f"prompt_embeds/{digest}.npz"})
    return rows, first_prompt_embeds


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir
    onnx_dir = output_dir / "onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    text_device = torch.device(args.text_device)
    dtype = DTYPES[args.dtype]
    run_dir = args.checkpoint.parents[1]
    config = OmegaConf.load(run_dir / "config.yaml")
    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True)

    prompts = prompt_list(args)
    tokenizer, text_encoder = build_text_encoder(args, state_dict, text_device, dtype)
    prompt_rows, prompt_embeds = write_prompt_cache(tokenizer, text_encoder, prompts, output_dir, text_device, dtype)
    prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
    del text_encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    transformer = build_transformer(state_dict, device, dtype)
    vae = build_vae(state_dict, device, dtype)
    action_model = build_action_model(config, state_dict, device, dtype)
    scheduler = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True)

    video_padded = build_video_input(config, device, dtype)
    latents, cond_latents, cond_mask, cond_indicator, sample_noise, sigma_t, padding_mask = build_cosmos_constants(
        vae,
        scheduler,
        video_padded,
        device,
    )

    state = torch.zeros((1, 1, STATE_DIM), device=device, dtype=dtype)
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    initial_actions = torch.randn(
        (1, ACTION_HORIZON, ACTION_DIM),
        generator=generator,
        device=device,
        dtype=dtype,
    )

    vae_export = CosmosVaeEncodeExport(
        vae,
        torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1),
        torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1),
    ).eval()
    feature_export = CosmosFeatureExport(
        transformer,
        int(config.framework.cosmos25.extract_layer),
        CONDITIONAL_FRAME_TIMESTEP,
    ).eval()
    action_export = ActionLoopExport(action_model).eval()

    with torch.no_grad():
        vl_embs = feature_export(latents, cond_latents, cond_mask, cond_indicator, prompt_embeds, padding_mask, sigma_t)
        normalized_actions = action_export(vl_embs, state, initial_actions)

        if "vae" in args.stages:
            torch.onnx.export(
                vae_export,
                (video_padded, sample_noise),
                str(onnx_dir / "cosmos_vae_encode.onnx"),
                input_names=["video_bcthw", "sample_noise"],
                output_names=["cond_latents"],
                opset_version=args.opset,
                do_constant_folding=False,
            )
        if "feature" in args.stages:
            torch.onnx.export(
                feature_export,
                (latents, cond_latents, cond_mask, cond_indicator, prompt_embeds, padding_mask, sigma_t),
                str(onnx_dir / "cosmos_feature.onnx"),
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
                do_constant_folding=False,
            )
        if "action" in args.stages:
            torch.onnx.export(
                action_export,
                (vl_embs, state, initial_actions),
                str(onnx_dir / "action_loop.onnx"),
                input_names=["vl_embs", "state", "initial_actions"],
                output_names=["normalized_actions"],
                opset_version=args.opset,
                do_constant_folding=False,
            )

    shutil.copy2(run_dir / "config.yaml", output_dir / "config.yaml")
    shutil.copy2(run_dir / "dataset_statistics.json", output_dir / "dataset_statistics.json")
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
        "text_model": args.text_model,
        "dtype": args.dtype,
        "seed": SEED,
        "inputs": {
            "views": 2,
            "view_size": [VIEW_HEIGHT, VIEW_WIDTH],
            "concat_image_size": [IMAGE_HEIGHT, IMAGE_WIDTH],
            "state_dim": STATE_DIM,
        },
        "cosmos": {
            "extract_layer": int(config.framework.cosmos25.extract_layer),
            "conditional_frame_timestep": CONDITIONAL_FRAME_TIMESTEP,
            "prompt_embeds_shape": list(prompt_embeds.shape),
            "vl_embs_shape": list(vl_embs.shape),
            "latents_shape": list(latents.shape),
            "transformer": {
                "in_channels": 17,
                "out_channels": 16,
                "num_attention_heads": 16,
                "attention_head_dim": 128,
                "num_layers": 28,
                "crossattn_proj_in_channels": 100352,
                "encoder_hidden_states_channels": 1024,
            },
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
