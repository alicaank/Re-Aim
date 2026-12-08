# Install the native adapters

Install the core package in a control environment. Each video model and the pose observer keep their own CUDA/PyTorch environments; installing the core does not install them.

1. Copy `config.example.json` to `config.local.json` and select `models`. Set `conda_root`, `cache_root` and `python` interpreter overrides. Set `home_root` only when generated disk checks should use another home directory.
2. Add `path_map` entries for externally stored weights, upstream repositories, the observer Python and child-process Python paths. Keys are the template placeholders shown in `config.example.json`; values must be plain paths. Overrides are applied longest-first in a single pass. `python` overrides also relocate matching native child-interpreter paths; `run --python` selects the launch interpreter.
3. Run `camera-loop prepare --workspace EMPTY_PATH --config config.local.json --clone`. This makes a partial clone of each pinned repository, initializes the required submodules (including Lyra DA3/VIPE) and applies the Re-Aim patches. Without `--clone` it only writes the adapter sources, for when the upstream sources are supplied separately. Always prepare into a new, empty directory.
4. Install each selected upstream environment from its pinned repository instructions ([model adapters](models.md)).
5. Obtain the model and observer weights, respecting their upstream terms. The [model adapters](models.md#install-a-model) page lists where each adapter reads them; `camera-loop prepare` downloads nothing. Lyra needs a precomputed caption cache ([model adapters](models.md#lyra-2-caption-cache)).
6. Supply ffmpeg by mapping the ffmpeg placeholder from `config.example.json` to your executable, e.g. `/usr/bin/ffmpeg`.
7. Run `camera-loop doctor --workspace "$WORKSPACE" --config config.local.json`. It checks that the interpreters exist and the source commits match; it does not check checkpoints, CUDA or the observer. Run a short rollout before long runs.

`prepare` writes the adapters to `analysis/reaim/` inside the workspace (one runner per model in `models/`, the DA3 observer in `pose_observer/`, the scorer in `vipe_eval/`) and copies the controller modules they need next to them, so the model environments do not need Re-Aim installed. New integrations using `AlignedLoop` do not need it ([adding a model](integration.md)).

## Evaluation batch

Use [import-batch / validate-batch / run-batch](datasets.md) to prepare another dataset or select more scenes. The adapters read this layout:

```text
batch/
  index.json
  images/SCENE.png
  captions/SCENE.json
  trajectories/SCENE.npz
```

`index.json` contains a `scenes` list with a unique `name`, image path, captions/prompts and model-required metric metadata. The NPZ contains `w2c` (anchor-relative OpenCV, reference-unit translation), per-frame pixel `intrinsics`, `anchor_depth` in the same reference units, and `image_height`/`image_width`. Adapters with a native chunk overrun also read `w2c_overrun`. Caption JSON uses frame-index keys. See the selected runner in `analysis/reaim/models/` and `common/scene_io.py` for model-specific fields; missing metadata is not filled in and short trajectories are not extended.

Provide enough trajectory frames for the selected model's native schedule (printed by `run`). Reference depth, image crop and intrinsics must be registered. Recordings may be used for scoring, but future reference frames never enter correction inference.

## Arms

Use `baseline` (world model), `correction` (Re-Aim w/o gain compensation) and `correction_gain` (Re-Aim). The wrapper refuses existing output directories; use separate directories for each arm and the same calibration for matched arms. `prepare` starts no jobs and installs no environments.

## Camera evaluation

Scoring uses VIPE, independent of the DA3 observer used for correction. `prepare` clones its pinned source; install its environment and cache its assets, then set the VIPE interpreter through `path_map` or `CAMERA_VIPE_PYTHON`. See [evaluation](evaluation.md).
