"""Set up a workspace with the pinned upstream models and the Re-Aim model adapters, and build their commands.

Layout: world_models/adapters/<dir>/<file> and evaluation/vipe_eval/<file> are written to
<workspace>/analysis/reaim/<dir>/<file>, with the @WORKSPACE@ / @CACHE_ROOT@ / ... placeholders replaced. The core
modules listed in SHARED are copied next to the adapters that import them, so the model environments do not need
camera_loop installed.
"""

import hashlib, json, os, re, subprocess
from pathlib import Path
from camera_loop.world_models.registry import profiles, profile

PACKAGE = Path(__file__).resolve().parent
ADAPTERS = PACKAGE / "adapters"
SCORER = PACKAGE.parent / "evaluation" / "vipe_eval"
CORE = PACKAGE.parent / "core"
REPOS = PACKAGE / "repos.json"
A = Path("analysis/reaim")
N = A / "models"
GAIN_ARM = "correction_gain"
ARMS = ["baseline", "correction", GAIN_ARM]   # world model, Re-Aim w/o gain compensation, Re-Aim
SHARED = {"models": ["gain.py", "online_units.py"], "pose_observer": ["quality.py"]}   # copied from core/


def _files(root):
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")


def workspace_files():
    """(source, path relative to the workspace) for every file materialize() writes."""
    files = [(p, A / p.relative_to(ADAPTERS)) for p in _files(ADAPTERS)]
    files += [(p, A / "vipe_eval" / p.relative_to(SCORER)) for p in _files(SCORER)]
    files += [(CORE / name, A / folder / name) for folder, names in SHARED.items() for name in names]
    return files


def bundle_digest():
    """Fingerprint of everything materialize() writes or applies."""
    digest = hashlib.sha256()
    files = [(src, str(rel)) for src, rel in workspace_files()]
    files += [(p, p.name) for p in [REPOS, *sorted((PACKAGE / "patches").glob("*.patch"))]]
    for path, name in files:
        digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def materialize(workspace, config, clone=False):
    w = Path(workspace).resolve()
    if w.exists() and any(w.iterdir()):
        raise ValueError(
            "Use an empty workspace; never materialize over experiments or installed models"
        )
    selected = config.get("models", list(profiles()))
    for m in selected:
        if "repo" not in profile(m):
            raise ValueError(f"{m} is a custom hook; supply its host model directly")
    values = {
        "@WORKSPACE@": str(w),
        "@HOME_ROOT@": str(Path(config.get("home_root", Path.home())).resolve()),
        "@CACHE_ROOT@": str(
            Path(config.get("cache_root", Path.home() / ".cache")).resolve()
        ),
        "@CONDA_ROOT@": str(
            Path(config.get("conda_root", Path.home() / "miniconda3")).resolve()
        ),
    }
    overrides = config.get("path_map", {})
    mappings = dict(values, **overrides)
    # The same model interpreter may also launch native subprocesses (including observer
    # subprocesses). A Python override must relocate those references too.
    for model, interpreter in config.get("python", {}).items():
        native = profile(model)["python"]
        key = native if native.startswith("@") else "@WORKSPACE@/" + native
        if not Path(interpreter).is_absolute():
            raise ValueError("Python overrides must be absolute paths")
        if key in overrides and overrides[key] != interpreter:
            raise ValueError(f"Conflicting interpreter/path_map override for {model}")
        mappings[key] = interpreter
    for key, value in mappings.items():
        if not isinstance(value, str) or any(
            c in value for c in ["\n", "\r", "'", '"', "\\"]
        ):
            raise ValueError(
                "Path mappings must be plain paths without quotes/backslashes/newlines"
            )
    pattern = "|".join(re.escape(k) for k in sorted(mappings, key=len, reverse=True))

    def render(s):
        return re.sub(pattern, lambda m: mappings[m.group()], s)

    w.mkdir(parents=True, exist_ok=True)
    pins = json.loads(REPOS.read_text())
    clone_models = set(selected) | ({"lyra", "vipe"} if selected else set())
    if clone:
        for model in sorted(clone_models):
            p = pins[model]
            target = w / p["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    p["url"],
                    str(target),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(target), "checkout", "--detach", p["commit"]],
                check=True,
            )
            if model == "lyra":
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(target),
                        "submodule",
                        "update",
                        "--init",
                        "--recursive",
                        "--",
                        "Lyra-2/lyra_2/_src/inference/depth_anything_3",
                        "Lyra-2/lyra_2/_src/inference/vipe",
                    ],
                    check=True,
                )
            elif (target / ".gitmodules").exists():
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(target),
                        "submodule",
                        "update",
                        "--init",
                        "--recursive",
                    ],
                    check=True,
                )
            if p.get("patch"):
                patch = render((PACKAGE / p["patch"]).read_text())
                subprocess.run(
                    ["git", "-C", str(target), "apply", "--whitespace=nowarn", "-"],
                    input=patch,
                    text=True,
                    check=True,
                )
    for src, relative in workspace_files():
        target = w / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        text = render(src.read_text())
        # Historical paths use both Path.home()/'.cache' and a single literal
        # containing the full Hugging Face subpath.
        text = re.sub(
            r"""Path\.home\(\)\s*/\s*(["'])\.cache(/[^'"]*)?\1""",
            lambda match: "Path("
            + repr(values["@CACHE_ROOT@"] + (match[2] or ""))
            + ")",
            text,
        )
        target.write_text(text)
        if src.stat().st_mode & 0o111:
            target.chmod(target.stat().st_mode | 0o111)
    receipt = dict(
        models=selected,
        workspace=str(w),
        paths=values,
        python=config.get("python", {}),
        bundle_sha256=bundle_digest(),
        cloned=clone,
    )
    (w / "camera_loop_workspace.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def command(
    workspace,
    model,
    python,
    batch,
    scene,
    out,
    arm="correction",
    device="0",
    quality="enforce",
):
    if "repo" not in profile(model):
        raise ValueError(f"{model} is a custom hook; invoke it through AlignedLoop")
    w = Path(workspace).resolve()
    b = str(Path(batch).resolve())
    o = str(Path(out).resolve())
    if arm not in ARMS + ["native", "sham"]:
        raise ValueError("Unknown arm")
    if model == "worldplay" and arm not in ARMS:
        raise ValueError("WorldPlay supports the world model, Re-Aim w/o gain compensation and Re-Aim")
    if model == "lyra" and arm == "native":
        raise ValueError("Use the released Lyra entrypoint for native parity")
    if quality not in ["enforce", "report"]:
        raise ValueError("Invalid quality mode")
    common = ["--batch", b, "--scene", scene, "--out", o, "--arm", arm]
    observer = ["--observer-quality", quality]
    if model == "matrixgame":
        script = N / "mg35_stream_run.py"
        args = common + ["--blocks", "6", "--seed", "7"]
    elif model == "lyra":
        script = N / "lyra_run.py"
        args = common + ["--frames", "481"] + observer
    elif model == "worldwarp":
        script = N / "worldwarp_run.py"
        args = common + ["--seed", "7", "--chunks", "2", "--scale_mode", "anchor", "--camera_window", "fixed"] + observer
    elif model == "sana":
        script = N / "sana_run.py"
        args = common + ["--seed", "7", "--frames", "169", "--scale_mode", "anchor"] + observer
    elif model == "worldplay":
        script = N / "worldplay_run.py"
        args = ["--out", o, "--arms", str(w / N / "worldplay_arms.json"), "--arm", arm, "--scenes", scene, "--seeds", "7"]
    elif model == "dreamx":
        script = N / "dreamx_run.py"
        args = common + ["--seed", "7", "--latents", "42"]
    else:
        raise ValueError(f"No native launcher for {model!r}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=device,
        LONG_BATCH=b,
        CAMERA_BATCH=b,
        REAIM_SCALE_CACHE=str(w / "camera_loop_calibration"),
        PYTHONUNBUFFERED="1",
    )
    if model not in {"lyra", "sana", "worldwarp"}:
        env.pop("REAIM_OBSERVER_QUALITY", None)   # these adapters use the plain observer
    return [str(python), str(w / script), *args], env


def doctor(workspace, models=None, python_overrides=None, conda_root=None):
    w = Path(workspace).resolve()
    found = []
    overrides = python_overrides or {}
    conda = Path(conda_root or Path.home() / "miniconda3")
    for name in models or profiles():
        p = profile(name)
        if "repo" not in p:
            found.append(dict(model=name, status=p["status"], note=p["notes"]))
            continue
        interpreter = overrides.get(
            name, p["python"].replace("@CONDA_ROOT@", str(conda))
        )
        interpreter = Path(interpreter)
        interpreter = interpreter if interpreter.is_absolute() else w / interpreter
        path = w / p["repo"]["path"]
        commit = None
        if (path / ".git").exists():
            r = subprocess.run(
                ["git", "-C", str(path), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            )
            commit = r.stdout.strip() if r.returncode == 0 else None
        found.append(
            dict(
                model=name,
                status=p["status"],
                interpreter=str(interpreter),
                interpreter_exists=interpreter.is_file(),
                repo_exists=path.is_dir(),
                expected_commit=p["repo"]["commit"],
                actual_commit=commit,
                commit_matches=commit == p["repo"]["commit"],
                note=p["notes"],
            )
        )
    return found
