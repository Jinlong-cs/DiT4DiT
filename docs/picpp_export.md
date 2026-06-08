# Export DiT4DiT-LIBERO for picpp

This exporter creates a local picpp asset directory from a DiT4DiT LIBERO checkpoint.
It does not upload assets.

The picpp deployment contract is fixed:

- two LIBERO views resized to `224x224`, concatenated into one `224x448` frame
- state is sin/cos encoded and padded to 16 values before the runtime call
- Action DiT outputs an 8-step, 8-dimensional normalized action chunk
- the action loop is exported as one fixed 10-step ONNX graph

The official released LIBERO config uses `num_inference_timesteps: 4`.
This exporter intentionally overrides it to a fixed 10-step action loop for the
picpp runtime contract. Compare TensorRT parity against this exported 10-step
PyTorch reference, not against the original 4-step config.

Run from the repository root after installing the DiT4DiT environment and downloading
Cosmos-Predict2.5-2B:

```bash
python export/picpp_export_libero.py \
  --checkpoint /path/to/dit4dit_libero/checkpoints/pytorch_model.pt \
  --output-dir /tmp/dit4dit_libero_picpp
```

For LIBERO evaluation, pass one task prompt per line so the exporter writes all
prompt caches needed by the picpp runner:

```bash
python export/picpp_export_libero.py \
  --checkpoint /path/to/dit4dit_libero/checkpoints/pytorch_model.pt \
  --output-dir /tmp/dit4dit_libero_picpp \
  --prompt-file /path/to/libero_prompts.txt
```

The checkpoint run directory must contain the official `config.yaml` and
`dataset_statistics.json`. The `config.yaml` must point `framework.cosmos25.base_model`
to the local Cosmos-Predict2.5-2B directory.

The output directory contains:

```text
config.yaml
dataset_statistics.json
export_manifest.json
prompt_cache_index.json
prompt_embeds/
initial_actions.npz
cosmos_constants.npz
torch_reference.npz
onnx/
  cosmos_vae_encode.onnx
  cosmos_feature.onnx
  action_loop.onnx
```

`torch_reference.npz` stores the PyTorch `vl_embs` and `normalized_actions` from
the exported contract. Use it as the first parity target before building TensorRT
engines in picpp.
