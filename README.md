# ComfyUI PK Calibrator

Unified local-model Plato Key calibration node for Krea 2 and MOSS-Image. Requires [ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys) and a recent ComfyUI supporting the V3 node API.

## Install

```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/Latent-Talent/comfyui_PK_calibrator.git
```

Install upstream if not already installed:

```bash
git clone https://github.com/Nynxz/ComfyUI-PlatoKeys.git
~/ComfyUI/.venv/bin/python -m pip install datasets
```

Move the old ComfyUI-PlatoKeys-Calibrator and ComfyUI-PlatoKey-Calibrator extension folders outside custom_nodes before restarting. Do not remove the upstream ComfyUI-PlatoKeys folder or your models/plato_keys directory.

## Usage

Search for **Calibrate Plato Key (Local Models)**. This is an output node that can run by itself. Select source and target text encoders from the registered model folders. For Qwen3.8-27B to Krea 2 select qwen_image as the source CLIP type, krea2 preset, auto target type, quick test, ridge, and leave the layer overrides blank. Switch to production after testing. Quantized source checkpoint support depends on the installed ComfyUI loader.

The four upstream closed-form projections are exported in every standard calibration. The method widget selects the returned key; all returns ridge as its typed output. ridge_lora additionally trains a low-rank residual over the ridge projection with both encoders frozen. The merged ridge_lora key is directly usable by upstream nodes; the separate residual factors are not a conventional model LoRA. The residual validation split is token-level, not an independent prompt-level test, so assess actual generated images separately.

Quality presets: quick test 200/20, production 2000/150, extended 10000/500, custom manual. Prompt counts are requested total/validation counts; upstream may supply fewer. Use inline prompts or a local prompt file, not both. The scratch directory can be set to a large storage drive. The script uses the same Python interpreter as ComfyUI and unloads cached models before starting. Cancellation terminates the child process. Failed jobs retain logs under output/plato_calibration_logs; successful jobs publish unique directories under models/plato_keys.

The original plato_keys.CalibrateLocal node ID and first three outputs are retained; the newer PlatoKeyCalibrator ID is a compatibility adapter with its two string outputs. Both share one runner. Saved widget migrations have not been tested in a live ComfyUI instance.

## Updating

```bash
cd ~/ComfyUI/custom_nodes/comfyui_PK_calibrator
git pull
```

Restart ComfyUI. GPU calibration and integration with quantized checkpoints require local validation.
