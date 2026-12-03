# Model adapters

The paper compares six models on 52 DL3DV scenes. Use the same scene and seed for all three arms. The commands below use each adapter's bundled schedule.

| Model / upstream | Scale strategy | Native camera basis | Notes |
|---|---|---|---|
| [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) (`matrixgame`) | `metric` | c2w / opencv | Metric metadata drives the adapter; the native action encoding stays in the model. |
| [Lyra-2](https://github.com/nv-tlabs/lyra) (`lyra`) | `anchor_depth` | w2c / opencv | Anchor depth from native DA3/MoGe; the 96 history padding frames are not generated frames. Needs a caption cache (below). |
| [DreamX-World](https://github.com/AMAP-ML/DreamX-World) (`dreamx`) | `native_callback` | c2w / opencv | Camera indices are [0,1,5,...]; decoded feedback is delayed by three frames, which its adapter-specific alignment handles. |
| [WorldWarp](https://github.com/HyoKong/WorldWarp) (`worldwarp`) | `anchor_depth` | c2w / opencv | Initial TTT3R depth fit, then unit transfer through shared generated frames; the continuation check covers the default two-chunk launch. |
| [SANA-WM](https://github.com/NVlabs/Sana) (`sana`) | `metric` | c2w / opencv | Metric sidecar conversion, 24-frame chunks; cached past camera conditioning is preserved. |
| [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay) (`worldplay`) | `native_callback` | w2c / opencv | Needs a native camera-unit provider ([camera units](online_units.md)). Supports the three paper arms only. |

All six adapters run the three arms: `baseline` (world model), `correction` (Re-Aim w/o gain compensation) and `correction_gainprojf` (Re-Aim).

## Install a model

In a copy of `config.example.json`, set `models` to the model key, set the conda and cache roots to local directories and configure the native and observer interpreters as described in [setup](setup.md). From the Re-Aim repository, in the CPU environment:

```bash
export WORKSPACE="$PWD/workspace"
camera-loop prepare --workspace "$WORKSPACE" --config config.local.json --clone
```

This checks out the pinned sources and applies the bundled patches. `camera-loop models` prints each adapter's source directory under the workspace (`repo.path`) and the interpreter it expects (`python`). Inside that source directory, follow the upstream installation and checkpoint instructions for the **same revision**, installing CUDA/PyTorch and compiled extensions in the model's own environment. Install the Re-Aim package in the native interpreter as well if the adapter imports shared helpers.

| CLI key | Installation and checkpoint instructions |
| --- | --- |
| `matrixgame` | [Pinned guide](https://github.com/Riemann-Dynamics/Matrix-Game-3.5/blob/fbf7def0693ae14f745ba35bf2a26215d4ef991d/README.md) |
| `lyra` | [Pinned guide](https://github.com/nv-tlabs/lyra/blob/9fffc9adc37004091ecf26ef03abfb3abdf4d59a/Lyra-2/README.md) |
| `dreamx` | [Pinned guide](https://github.com/AMAP-ML/DreamX-World/blob/a1f4c6e5e45600718e5236955f2e0702e53fc275/README.md) |
| `worldwarp` | [Pinned guide](https://github.com/HyoKong/WorldWarp/blob/0396b801c278546d01a6618a18e5a5c2a154c0a1/README.md) |
| `sana` | [Pinned guide](https://github.com/NVlabs/Sana/blob/25adaaf02ad501c27be2c376b6b49b349cbcbe52/docs/sana_wm.md) |
| `worldplay` | [Pinned guide](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/1588e1336e842b03b0a7860c654ebd7c46bb065e/README.md) |

For SANA, run `bash ./environment_setup.sh sana` inside its source directory. With the Hugging Face CLI and access to the checkpoints, download the weights to the directory the adapter reads:

```bash
weights="$WORKSPACE/$(python -c 'from camera_loop.reviewer import READY; print(READY)')/weights"
hf download Efficient-Large-Model/SANA-WM_streaming --local-dir "$weights/sana_streaming"
hf download Efficient-Large-Model/gemma-2-2b-it --exclude gemma-2-2b-it.safetensors --local-dir "$weights/gemma2"
```

[`asset_download_plan.json`](../src/camera_loop/bundled/asset_download_plan.json) lists the weights of the other adapters, relative to the same directory.

### Pose observer (DA3)

Create a separate observer environment and install the DA3 package from the prepared Lyra-2 submodule (`lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3` in the workspace). Map its interpreter as in `config.example.json`. Set `CACHE_ROOT` to your configured cache directory and download the checkpoint the worker reads:

```bash
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 --revision b2359bdf726fb44ef62acca04d629dcf158053e7 --cache-dir "$CACHE_ROOT/huggingface/hub"
```

### Lyra-2 caption cache

Lyra reads precomputed UMT5 embeddings for every exact caption in the batch. Compute them in a separate process before generation, so the text encoder is not loaded next to the offloaded diffusion model:

```bash
adapters="$WORKSPACE/$(python -c 'from camera_loop.integrations import A; print(A)')"
bash "$adapters/lyra2_plugins/run_t5_captions.sh" "$BATCH" /path/to/captions.pt
```

Pass the file with `--t5-cache /path/to/captions.pt` to `run` or `run-batch`. Build a new cache when the captions change; a missing caption fails before generation.

## Generate matched runs

To check the installation, you can generate a calibrated test input on CPU. The procedural scene includes reference frames with known intrinsics, depth and camera poses; use the benchmark scenes for paper comparisons.

```bash
python examples/make_test_scene.py --out outputs/test-scene
export MODEL=sana BATCH="$PWD/outputs/test-scene/batch" SCENE=courtyard
```

Set `MODEL` to the CLI key, `MODEL_PYTHON` to the absolute path of the native interpreter, `BATCH` to a prepared batch, and `SCENE` to a name in its index. In the Re-Aim CPU environment:

```bash
camera-loop doctor --workspace "$WORKSPACE" --config config.local.json --model "$MODEL"
camera-loop validate-batch --batch "$BATCH" --model "$MODEL" --scenes "$SCENE"
camera-loop run-batch --model "$MODEL" --python "$MODEL_PYTHON" --workspace "$WORKSPACE" \
  --batch "$BATCH" --scenes "$SCENE" --out "outputs/$MODEL" \
  --arms baseline correction correction_gainprojf --execute
```

Omit `--execute` to print the plan. Each run writes to a fresh directory `outputs/MODEL/SCENE/ARM`. Native schedules and camera-unit requirements differ by model; see [camera units](online_units.md) and [scoring](evaluation.md).
