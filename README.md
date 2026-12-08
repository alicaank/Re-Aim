# Re-Aim: Correcting Trajectory Drift in Frozen Video World Models

[Paper (arXiv)](https://arxiv.org/abs/2612.07976) · [Project page](https://alicaank.github.io/Re-Aim/) · [Citation](#citation)

![Re-Aim teaser](https://alicaank.github.io/Re-Aim/assets/img/reaim-teaser.webp)

Video world models generate long videos chunk by chunk from a camera path, but the generated camera slowly drifts away from that path. Re-Aim keeps a **frozen** world model on track without training or access to its weights: after every chunk it measures where the generated camera actually went with a geometry model, and re-aims the camera commands of the next chunk. Motion gain compensation additionally scales the corrections down when a model moves or turns farther than commanded.

Across eight world models on DL3DV and RealEstate10K, Re-Aim lowers the camera position error on every model, by up to 18× (see the [paper](https://arxiv.org/abs/2612.07976)).

## Try it in one minute (CPU, no weights)

```bash
git clone https://github.com/alicaank/Re-Aim.git
cd Re-Aim
python -m pip install .
python examples/reaim.py
```

This runs the controller on a synthetic world model that overshoots its commands and prints the mean position error of the three arms (world model, Re-Aim w/o gain compensation, Re-Aim).

## Run on a real scene (Linux, NVIDIA GPU)

Requirements: Linux, an NVIDIA GPU supported by the chosen model, Git, Conda and Python 3.10–3.12.

```bash
reaim --checkpoints /path/to/model-weights --data /path/to/dl3dv-scene
```

Pass an extracted DL3DV scene or a dataset directory. The command detects the model from the checkpoint directory, prepares its environment and camera inputs, generates the three arms and scores them under `outputs/reaim/`. The first run sets up the pinned upstream code and Conda environments under `~/.cache/reaim` and downloads missing auxiliary weights with the Hugging Face hub.

Useful flags: `--check` validates the inputs on CPU, `--scene NAME` selects one scene, `--model KEY` selects one model, `--out DIR` sets the output directory, `--generate-only` skips scoring. See [checkpoint layouts and input requirements](docs/run.md).

## Supported models

| Model | Key | Runner |
| --- | --- | --- |
| [Lyra-2](https://github.com/nv-tlabs/lyra) | `lyra` | `reaim` |
| [SANA-WM](https://github.com/NVlabs/Sana) | `sana` | `reaim` |
| [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) | `matrixgame` | `reaim` |
| [WorldWarp](https://github.com/HyoKong/WorldWarp) | `worldwarp` | `reaim` |
| [DreamX-World](https://github.com/AMAP-ML/DreamX-World) | `dreamx` | `reaim` |
| [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay) | `worldplay` | `camera-loop` (needs a native camera-unit provider, see [model adapters](docs/models.md)) |

The paper also reports Voyager and VMem; their adapters are not part of this release. To add another model, see [adding a model](docs/integration.md); the controller itself is a small NumPy/SciPy library ([`camera_loop.core`](src/camera_loop/core/)).

## Documentation

| Topic | |
| --- | --- |
| [Run Re-Aim](docs/run.md) | Checkpoints, DL3DV input, outputs |
| [Evaluation](docs/evaluation.md) | Scoring camera paths and videos with VIPE |
| [Model adapters](docs/models.md) | Installing each model manually with `camera-loop` |
| [Setup](docs/setup.md) | Workspace configuration for manual installs |
| [Datasets](docs/datasets.md) | Importing your own calibrated scenes, running batches |
| [Adding a model](docs/integration.md) | Controller API and adapter contract |

## Repository layout

```text
src/camera_loop/
  core/                   controller, motion gain compensation, geometry, unit alignment, quality checks
  datasets/               batch import and validation, DL3DV preparation
  evaluation/             trajectory scoring; vipe_eval/ is the VIPE scorer copied into the workspace
  world_models/           registry (profiles.json), workspace setup, experiment plans
    adapters/             per-model runners (models/) and the DA3 pose observer, copied into the workspace
    patches/              patches to the pinned upstream repositories (repos.json), with their licenses
  cli/                    the reaim and camera-loop commands
examples/                 CPU examples (synthetic loop, test scene)
tests/                    CPU test suite
docs/                     documentation
```

## Development

```bash
python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
python -m pytest -q tests
```

## Citation

```bibtex
@article{karaomer2026reaim,
  title   = {{Re-Aim}: Correcting Trajectory Drift in Frozen Video World Models},
  author  = {Kara{\"o}mer, Alican and Velikova, Yordanka and Kuang, Liming and Collorone, Luca
             and Parisot, Sarah and Kiray, Mert and Li, Weihang and Jung, HyunJun and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.07976},
  year    = {2026}
}
```

## License

The Re-Aim code is released under the [Apache License 2.0](LICENSE). No upstream model code is copied into this repository; the patches to the pinned upstream repositories keep the licenses of their upstream projects (see [NOTICE](NOTICE)). Model weights are not included and follow their owners' terms.

## Acknowledgements

Re-Aim would not exist without the open releases of many other works. We thank the authors of:

- **World models evaluated:** [Lyra-2](https://github.com/nv-tlabs/lyra), [SANA-WM](https://github.com/NVlabs/Sana), [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5), [WorldWarp](https://github.com/HyoKong/WorldWarp), [DreamX-World](https://github.com/AMAP-ML/DreamX-World), [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay), [Voyager](https://github.com/Tencent-Hunyuan/HunyuanWorld-Voyager) and [VMem](https://github.com/runjiali-rl/vmem).
- **Geometry:** [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), which measures the generated camera, as well as [CUT3R](https://github.com/CUT3R/CUT3R) and [TTT3R](https://github.com/Inception3D/TTT3R).
- **Evaluation:** [VIPE](https://github.com/nv-tlabs/vipe), [WorldScore](https://github.com/haoyi-duan/WorldScore), [DINOv2](https://github.com/facebookresearch/dinov2) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity).
- **Data:** [DL3DV-10K](https://github.com/DL3DV-10K/Dataset).
- **Base models:** [Wan](https://github.com/Wan-Video/Wan2.2), which several of the world models build on.
