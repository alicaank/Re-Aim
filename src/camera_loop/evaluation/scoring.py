"""Evaluation: CPU scoring of saved trajectories, and the VIPE scorer (adapters/vipe_eval/score.py) for generated videos.

score_poses   compares two saved camera paths (camera-loop score-poses).
score_command builds the VIPE scorer command for one scene (camera-loop evaluate).
score_plan    sets up the VIPE environment and scores every scene of an executed plan (reaim).
"""

import fcntl
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from camera_loop.evaluation.vipe_eval.camera import errors, path_metrics
from camera_loop.core.geometry import poses
from camera_loop.world_models.workspace import A


def read_trajectory(path: Path):
    with np.load(path, allow_pickle=False) as data:
        trajectory = poses(data["c2w"])
        if trajectory.ndim != 3 or len(trajectory) < 2:
            raise ValueError("Expected at least two camera-to-world poses")
        if "frame_ids" in data and not np.array_equal(
            data["frame_ids"], np.arange(len(trajectory))
        ):
            raise ValueError(
                "Expected consecutive frame IDs starting at the conditioning frame"
            )
    return trajectory


def score_poses(target_path, measured_path):
    target = read_trajectory(target_path)
    measured = read_trajectory(measured_path)
    if target.shape != measured.shape:
        raise ValueError(
            "Target and measured trajectories must have matching frame counts"
        )
    position, rotation = errors(measured, target)
    return dict(
        generated_frames=len(target) - 1,
        camera_mean=float(position[1:].mean()),
        camera_endpoint=float(position[-1]),
        rotation_mean=float(rotation[1:].mean()),
        rotation_endpoint=float(rotation[-1]),
        **path_metrics(measured, target),
    )


def score_command(workspace, python, model, scene, batch, horizon, seed, out, runs,
                  camera_only=False, check_inputs=False):
    """VIPE scorer command for one scene; runs are LABEL=PATH strings."""
    script = Path(workspace).resolve() / A / "vipe_eval" / "score.py"
    if not script.is_file():
        raise ValueError("Missing evaluator. Prepare a fresh workspace with camera-loop prepare.")
    cmd = [str(python), str(script), "--model", model, "--scene", scene, "--batch", str(batch),
           "--horizon", str(horizon), "--seed", str(seed), "--out", str(out), "--runs", *runs]
    if check_inputs:
        cmd.append("--check-inputs")
    if camera_only:
        cmd.append("--camera-only")
    return cmd


def score_plan(workspace, python, plan, out):
    """`reaim` scoring stage: build the VIPE environment once, then score every scene of an executed plan."""
    vipe = workspace / "vipe"
    prefix = workspace.parent / "envs/vipe-build"
    env = dict(
        os.environ,
        CAMERA_VIPE_SOURCE=str(vipe),
        CAMERA_VIPE_PYTHON=str(vipe / ".venv/bin/python"),
        TORCH_HOME=str(workspace / "cache/torch"),
    )
    env.setdefault("HF_HUB_OFFLINE", "0")
    with (workspace.parent / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = prefix / ".reaim-ready"
        if not marker.is_file():
            if not (prefix / "conda-meta/history").is_file():
                subprocess.run(
                    [
                        "conda",
                        "env",
                        "create",
                        "-p",
                        prefix,
                        "-f",
                        vipe / "envs/cu128.yml",
                    ],
                    check=True,
                )
            subprocess.run(
                ["conda", "run", "-p", prefix, "uv", "sync"], cwd=vipe, check=True
            )
            marker.touch()

    out.mkdir(parents=True)
    rows = {
        row["name"]: row
        for row in json.loads((Path(plan["batch"]) / "index.json").read_text())[
            "scenes"
        ]
    }
    runs = {}
    for job in plan["jobs"]:
        scene, arm = job["scene"], job["arm"]
        path = Path(job["out"])
        runs.setdefault(scene, []).append(f"{arm}={path}")
    if any("frames_dir" in rows[k] for k in runs):
        with (workspace.parent / "setup.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            marker = workspace / "cache/.appearance-ready"
            if not marker.exists():
                subprocess.run([python, "-m", "pip", "install", "lpips"], check=True)
                subprocess.run(
                    [
                        python,
                        "-c",
                        "import torch, lpips; torch.hub.load('facebookresearch/dinov2:main', 'dinov2_vits14', trust_repo=True); lpips.LPIPS(net='alex')",
                    ],
                    env=env,
                    check=True,
                )
                marker.touch()
    horizon = 480 if plan["model"] in {"lyra", "matrixgame"} else 160
    for scene, sources in runs.items():
        cmd = score_command(
            workspace, python, plan["model"], scene, plan["batch"], horizon, plan["seed"],
            out / f"{scene}.json", sources, camera_only="frames_dir" not in rows[scene],
        )
        subprocess.run(cmd, env=env, check=True)
