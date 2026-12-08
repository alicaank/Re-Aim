# Model adapters

This release includes adapters for six of the eight models in the paper (Voyager and VMem are not included). Use the same scene and seed for all three arms. The commands below use each adapter's native schedule.

| Model / upstream | Scale strategy | Native camera basis | Notes |
|---|---|---|---|
| [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) (`matrixgame`) | `metric` | c2w / opencv | Metric metadata drives the adapter; the native action encoding stays in the model. |
| [Lyra-2](https://github.com/nv-tlabs/lyra) (`lyra`) | `anchor_depth` | w2c / opencv | Anchor depth from native DA3/MoGe; the 96 history padding frames are not generated frames. Needs a caption cache (below). |
| [DreamX-World](https://github.com/AMAP-ML/DreamX-World) (`dreamx`) | `native_callback` | c2w / opencv | Camera indices are [0,1,5,...]; decoded feedback is delayed by three frames, which its adapter-specific alignment handles. |
| [WorldWarp](https://github.com/HyoKong/WorldWarp) (`worldwarp`) | `anchor_depth` | c2w / opencv | Initial TTT3R depth fit, then unit transfer through shared generated frames; the continuation check covers the default two-chunk launch. |
| [SANA-WM](https://github.com/NVlabs/Sana) (`sana`) | `metric` | c2w / opencv | Metric sidecar conversion, 24-frame chunks; cached past camera conditioning is preserved. |
| [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay) (`worldplay`) | `native_callback` | w2c / opencv | Needs a native camera-unit provider. Supports the three paper arms only. |

All six adapters run the three arms: `baseline` (world model), `correction` (Re-Aim w/o gain compensation) and `correction_gain` (Re-Aim). One runner per model (`analysis/reaim/models/` in the workspace) handles all three.

## Install a model

In a copy of `config.example.json`, set `models` to the model key, set the conda and cache roots to local directories and configure the native and observer interpreters as described in [setup](setup.md). From the Re-Aim repository, in the CPU environment:

```bash
export WORKSPACE="$PWD/workspace"
camera-loop prepare --workspace "$WORKSPACE" --config config.local.json --clone
```

This checks out the pinned sources and applies the Re-Aim patches. `camera-loop models` prints each adapter's source directory under the workspace (`repo.path`) and the interpreter it expects (`python`). Inside that source directory, follow the upstream installation and checkpoint instructions for the **same revision**, installing CUDA/PyTorch and compiled extensions in the model's own environment.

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
weights="$WORKSPACE/analysis/reaim/native/weights"
hf download Efficient-Large-Model/SANA-WM_streaming --local-dir "$weights/sana_streaming"
hf download Efficient-Large-Model/gemma-2-2b-it --exclude gemma-2-2b-it.safetensors --local-dir "$weights/gemma2"
```

The other adapters read these weights (paths relative to `$WORKSPACE`):

| Model | Hugging Face repository | Directory |
| --- | --- | --- |
| `dreamx` | `GD-ML/DreamX-World-5B` | `analysis/reaim/native/weights/dreamx` |
| `dreamx` | `Wan-AI/Wan2.2-TI2V-5B` | `shared_assets/models/Wan-AI/Wan2.2-TI2V-5B` |
| `worldwarp` | `imsuperkong/worldwarp` | `analysis/reaim/native/weights/worldwarp` |
| `worldwarp` | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (without `assets/`, `examples/`) | `analysis/reaim/native/weights/worldwarp/Wan-AI/Wan2.1-T2V-1.3B-Diffusers` |
| `worldwarp` | `liguang0115/cut3r` (`cut3r_512_dpt_4_64.pth`) | Hugging Face cache under `CACHE_ROOT` |

Lyra-2, Matrix-Game 3.5 and HY-WorldPlay read their checkpoints from the locations in their pinned guides. `reaim` links and downloads all of these automatically.

### Pose observer (DA3)

Create a separate observer environment and install the DA3 package from the prepared Lyra-2 submodule (`lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3` in the workspace). Map its interpreter as in `config.example.json`. Set `CACHE_ROOT` to your configured cache directory and download the checkpoint the worker reads:

```bash
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 --revision b2359bdf726fb44ef62acca04d629dcf158053e7 --cache-dir "$CACHE_ROOT/huggingface/hub"
```

### Lyra-2 caption cache

Lyra reads precomputed UMT5 embeddings for every exact caption in the batch. Compute them in a separate process before generation, so the text encoder is not loaded next to the offloaded diffusion model:

```bash
bash "$WORKSPACE/analysis/reaim/models/lyra_captions.sh" "$BATCH" /path/to/captions.pt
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
  --arms baseline correction correction_gain --execute
```

Omit `--execute` to print the plan. Each run writes to a fresh directory `outputs/MODEL/SCENE/ARM`. Native schedules and camera-unit requirements differ by model; see [scoring](evaluation.md) for comparing them.
