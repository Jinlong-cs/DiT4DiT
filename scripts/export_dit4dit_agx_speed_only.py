#!/usr/bin/env python3
"""Create a DiT4DiT AGX speed-only build recipe for pi.cpp artifacts.

This script starts from the standard pi.cpp DiT4DiT ONNX split:

  cosmos_vae_encode.onnx
  cosmos_feature.onnx
  action_loop.onnx

The validated AGX speed-only route keeps the ONNX graph contract unchanged and
selects the faster TensorRT build plan:

  cosmos_vae_encode  -> FP16
  cosmos_feature     -> FP16, builder optimization level 3
  action_loop        -> stronglyTyped official 4-step contract

This is intentionally a build recipe rather than a graph rewrite. On AGX Orin,
the tested QDQ rewrite for the feature stage was slower than the selected FP16
O3 TensorRT build.
"""

from __future__ import annotations

import argparse
import json
import shutil
import shlex
from pathlib import Path


ONNX_FILES = ("cosmos_vae_encode.onnx", "cosmos_feature.onnx", "action_loop.onnx")
WORKSPACE_MB = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-onnx-dir", type=Path, required=True)
    parser.add_argument("--output-onnx-dir", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def _copy_onnx_with_external_data(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)

    source_data = source.with_name(f"{source.name}.data")
    if source_data.exists():
        shutil.copy2(source_data, output.with_name(f"{output.name}.data"))


def _trtexec_commands(output_onnx_dir: Path) -> list[str]:
    engine_dir = output_onnx_dir.parent / "engines"
    common = f"--builderOptimizationLevel=3 --memPoolSize=workspace:{WORKSPACE_MB} --skipInference"
    return [
        " ".join(
            [
                "trtexec",
                f"--onnx={shlex.quote(str(output_onnx_dir / 'cosmos_vae_encode.onnx'))}",
                f"--saveEngine={shlex.quote(str(engine_dir / 'cosmos_vae_encode.engine'))}",
                "--fp16",
                common,
            ]
        ),
        " ".join(
            [
                "trtexec",
                f"--onnx={shlex.quote(str(output_onnx_dir / 'cosmos_feature.onnx'))}",
                f"--saveEngine={shlex.quote(str(engine_dir / 'cosmos_feature.engine'))}",
                "--fp16",
                common,
            ]
        ),
        " ".join(
            [
                "trtexec",
                f"--onnx={shlex.quote(str(output_onnx_dir / 'action_loop.onnx'))}",
                f"--saveEngine={shlex.quote(str(engine_dir / 'action_loop.engine'))}",
                "--stronglyTyped",
                common,
            ]
        ),
    ]


def main() -> None:
    args = parse_args()
    args.output_onnx_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for filename in ONNX_FILES:
        source = args.source_onnx_dir / filename
        output = args.output_onnx_dir / filename
        _copy_onnx_with_external_data(source, output)
        copied.append(str(output))

    summary = {
        "mode": "agx-speed-only",
        "runtime": "pi.cpp",
        "model": "dit4dit",
        "source_onnx_dir": str(args.source_onnx_dir),
        "output_onnx_dir": str(args.output_onnx_dir),
        "copied_onnx": copied,
        "contract": {
            "action_loop": "official 4-step stronglyTyped contract",
            "action_horizon": "unchanged",
            "output_shape": "[8,7] in pi.cpp LIBERO runtime",
        },
        "optimizations": {
            "cosmos_vae_encode": "unchanged ONNX; build as FP16",
            "cosmos_feature": "unchanged ONNX; build as FP16 with TensorRT builderOptimizationLevel=3",
            "action_loop": "unchanged official4 ONNX; build as stronglyTyped",
        },
        "rejected_routes": {
            "cosmos_feature_qdq_linear_gemm": {
                "infer_ms": 294.0095092,
                "feature_ms": 134.3332840,
                "reason": "slower than the FP16 O3 TensorRT feature build on AGX",
            }
        },
        "trtexec_commands": _trtexec_commands(args.output_onnx_dir),
        "agx_reference_result": {
            "platform": "NVIDIA Jetson AGX Orin",
            "tensorrt": "10.3",
            "baseline_infer_ms": 378.3570903,
            "speed_only_infer_ms": 250.7786445,
            "latency_reduction_percent": 33.7,
            "vae_ms": 143.0629089,
            "feature_ms": 91.5413307,
            "action_loop_ms": 15.8641025,
        },
    }
    summary_path = args.summary_json or args.output_onnx_dir / "agx_speed_only_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
