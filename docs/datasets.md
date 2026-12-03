# New datasets and more scenes

The package imports **already calibrated** scenes into the batch format, validates the selected model's input contract, and runs multiple scenes serially. It does not reconstruct camera poses or depth from arbitrary videos and does not install the native GPU environments; follow [setup](setup.md) first.

## Import your own scenes

Create a JSON manifest like this, with paths relative to the manifest file:

```json
{
  "dataset": "my-dataset",
  "split": "held-out-test",
  "pose_convention": "opencv_w2c_anchor_relative",
  "depth_convention": "z_depth_same_units_as_translation",
  "scenes": [
    {
      "name": "room_001",
      "image": "source/room_001.png",
      "geometry": "source/room_001.npz",
      "caption": "A camera moves forward through a furnished room.",
      "metres_per_anchor_unit": 2.5,
      "metric_scale_evidence": "Measured calibration file or estimator/version/receipt"
    },
    {
      "name": "room_002",
      "image": "source/room_002.png",
      "geometry": "source/room_002.npz",
      "caption": "A camera turns left inside a room.",
      "metres_per_anchor_unit": 1.8,
      "metric_scale_evidence": "Measured calibration file or estimator/version/receipt"
    }
  ]
}
```

The numeric scales above are examples, **not defaults to copy**. Record your actual conversion and its source; do not infer metric scale from the desired camera displacement. Scene IDs must be unique and use letters, digits, underscores or hyphens.

To score DINO similarity and LPIPS, add `frames_dir` and `original_start` to each scene. The importer resolves `frames_dir` relative to the source manifest. For example, with `"frames_dir": "recordings/room_001", "original_start": 0`, `frame_00001.jpg` is the anchor and `frame_00002.jpg` is generated frame 1's reference. Supply consecutive recording frames on the same 864×480 grid as the imported anchor. With `--resize`, resize the recording to the same registered grid before scoring. Camera-only evaluation needs no recording images.

Each source NPZ must contain:

| Array | Required meaning |
|---|---|
| `w2c` | `[T,4,4]` finite proper OpenCV world-to-camera matrices, relative to frame 0, first pose identity |
| `intrinsics` | Pixel-space `[3,3]` K or `[T,3,3]`; fixed intrinsics, positive focal lengths and zero skew |
| `anchor_depth` | `[H,W]` z-depth registered to the **same source anchor image and K**, in the same units as camera translation |
| `w2c_overrun` | Optional recorded continuation, including an identical `w2c` prefix. If absent, `w2c` is reused without extending it |

Choose the frame sampling before import; no frames or poses are extrapolated. The importer cannot detect mislabeled but numerically valid matrices, so convert c2w/OpenGL inputs before using this manifest.

```bash
camera-loop import-batch --manifest my-scenes.json --out /path/to/my-batch
# If the calibrated source grid is not 864x480, opt into joint RGB/depth/K resizing:
camera-loop import-batch --manifest my-scenes.json --out /path/to/my-resized-batch --resize
camera-loop validate-batch --batch /path/to/my-batch --model sana
```

Import requires a new output directory and writes images, NPZs, captions, `index.json` and an import receipt. `--resize` stretches to the **864×480** grid the bundled adapters expect, transforming intrinsics and depth consistently; it does not crop or change translation units. The controller API itself has no input-size restriction. Variable intrinsics are rejected.

Optional per-scene `captions` is a dictionary such as `{"0":"Initial caption", "81":"Next caption"}`. Without it, the scene's `caption` is used throughout. Lyra uses these exact strings; rebuild/check its cache when captions change. Some other adapters consume only the scene-level caption.

## Model-specific requirements

`validate-batch --model MODEL` checks the **default schedule exposed by `camera-loop run`**, not arbitrary flags passed directly to native scripts.

| Model | Minimum main / overrun poses | Additional metadata |
|---|---:|---|
| Lyra-2 | 481 / 481 | `metres_per_anchor_unit`; exact caption embeddings prepared separately |
| Matrix-Game 3.5 | 1 / 505 | `metres_per_anchor_unit` |
| DreamX | 1 / 165 | Scene caption; adapter-specific delayed feedback indexing |
| WorldWarp | 1 / 161 | Registered anchor depth; runtime shared-frame scale transfer at each window (default launch: two chunks) |
| SANA-WM | 169 / 169 | `metres_per_anchor_unit` |
| WorldPlay | 161 / 173 | `prompts.worldplay`, centered principal point; runtime native-depth provider required separately (no provider ships) |

The lengths differ because native chunk schedules differ; compare runs over matched frame intervals. HY-WorldPlay requires a native camera-unit provider, and WorldWarp transfers units through shared generated frames at each window; see [runtime camera units](online_units.md).

The importer keeps model-specific prompts and metadata as given and does not derive them from other fields. A dataset may pass validation for one model and fail for another; missing fields are reported per scene before GPU execution.

## Plan or run more scenes

```bash
# Omitting --scenes selects every scene in index.json. Default: print the plan only.
camera-loop run-batch --workspace /path/to/workspace \
  --model sana --python /path/to/sana/bin/python \
  --batch /path/to/my-batch --out outputs/sana-test \
  --arms baseline correction

# Select scenes explicitly; add --execute to launch serially on one GPU.
camera-loop run-batch --workspace /path/to/workspace \
  --model sana --python /path/to/sana/bin/python \
  --batch /path/to/my-batch --out outputs/sana-subset \
  --scenes room_002 room_001 --arms baseline sham correction --execute
```

The runner executes scenes and arms in the given order with the model's schedule and **seed 7**, one job at a time on one GPU. Unsupported arms are rejected while planning.

Outputs are isolated under `EXPERIMENT/SCENE/ARM`, with one combined stdout/stderr log per job, immutable `plan.json` and an updated `status.json`. The plan records a content fingerprint of the batch and isolates calibration caches by that fingerprint. Changing input data invalidates the plan. Existing experiment roots are refused: there is no implicit resume or overwrite. To retry failures, select the failed scenes into a new experiment root.

A nonzero process exit stops the remaining jobs. `process_succeeded` only means exit code zero; some adapters catch errors internally, so check the native outputs and [evaluate](evaluation.md) the runs.

## Lyra cache per dataset

Build a caption cache for the batch as described in [model adapters](models.md#lyra-2-caption-cache), then pass it explicitly:

```bash
camera-loop run-batch --workspace /path/to/workspace \
  --model lyra --python /path/to/lyra-launcher/bin/python \
  --batch /path/to/my-batch --out outputs/lyra-test \
  --t5-cache /path/to/captions.pt \
  --arms baseline correction --execute
```

Before execution, Lyra's native interpreter checks every selected caption and the tensor shape; a missing caption, cache or interpreter fails before generation. Single-scene `run` accepts the same `--t5-cache` flag. Direct native launchers read `CAMERA_LYRA_T5_CACHE`, or a default `lyra_t5.pt` inside the workspace.
