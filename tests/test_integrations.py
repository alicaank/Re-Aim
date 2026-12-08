import ast, compileall, json, re, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from camera_loop.world_models.workspace import A, ADAPTERS, CORE, N, PACKAGE, REPOS, SCORER, SHARED, command, materialize
from camera_loop.world_models.registry import profiles


def imported_modules(source):
    """Top-level module names imported anywhere in a file (including inside functions)."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


class Integrations(unittest.TestCase):
    def test_patches_exist_and_apply_syntax(self):
        pins = json.loads(REPOS.read_text())
        used = {p["patch"] for p in pins.values() if p.get("patch")}
        self.assertEqual(used, {str(p.relative_to(PACKAGE)) for p in (PACKAGE / "patches").glob("*.patch")})
        for name in used:
            data = (PACKAGE / name).read_bytes()
            self.assertTrue(data.strip(), name)
            result = subprocess.run(["git", "apply", "--numstat", "-"], input=data, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_relocation_and_compile(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "work"
            receipt = materialize(w, {"home_root": "/home/teammate", "conda_root": "/opt/conda", "cache_root": "/data/cache"})
            self.assertEqual(len(receipt["bundle_sha256"]), 64)
            self.assertTrue(compileall.compile_dir(str(w), quiet=1))
            for p in w.rglob("*.py"):
                s = p.read_text()
                for token in ["@WORKSPACE@", "@HOME_ROOT@", "@CONDA_ROOT@", "@CACHE_ROOT@"]:
                    self.assertFalse(token in s, f"{token} remains in {p}")
                self.assertNotRegex(s, r"/home/(?!teammate\b)\w", str(p))
                self.assertNotIn("camera_loop", imported_modules(s), f"{p} needs camera_loop in a model environment")
            for script in ("worldwarp_run.py", "lyra_run.py"):
                self.assertIn("/data/cache/huggingface", (w / N / script).read_text())
            for folder, names in SHARED.items():   # controller modules are copied verbatim
                for name in names:
                    self.assertEqual((w / A / folder / name).read_text(), (CORE / name).read_text())
            with self.assertRaises(ValueError):
                materialize(w, {})

    def test_adapter_imports_resolve(self):
        """Every import of a workspace module must resolve from the importing file's folder or a folder it adds to sys.path."""
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "work"
            materialize(w, {})
            root = w / A
            where = {}
            for p in root.rglob("*.py"):
                where.setdefault(p.stem, set()).add(p.parent.name)
            for p in root.rglob("*.py"):
                source = p.read_text()
                for name in imported_modules(source) & set(where):
                    with self.subTest(file=str(p.relative_to(root)), module=name):
                        folders = where[name]
                        self.assertTrue(p.parent.name in folders or any(f"'{f}'" in source or f'"{f}"' in source
                                        or f"/{f}'" in source for f in folders),
                                        f"{name} lives in {sorted(folders)}")

    def test_six_paper_launchers_materialize(self):
        self.assertEqual(set(profiles()), {"lyra", "sana", "matrixgame", "worldwarp", "dreamx", "worldplay"})
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "work"
            materialize(w, {})
            for model in profiles():
                argv, env = command(w, model, "/opt/python", "/data/batch", "scene", "/data/out")
                self.assertTrue(Path(argv[1]).is_file(), model)
                self.assertEqual(env["LONG_BATCH"], "/data/batch")
                if model in ["lyra", "sana", "worldwarp"]:
                    self.assertIn("--observer-quality", argv)

    def test_one_launcher_per_model_runs_every_arm(self):
        expected = {"sana": "sana_run.py", "lyra": "lyra_run.py", "worldwarp": "worldwarp_run.py",
                    "matrixgame": "mg35_stream_run.py", "dreamx": "dreamx_run.py", "worldplay": "worldplay_run.py"}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            materialize(root, {})
            for model, script in expected.items():
                launchers = set()
                for arm in ["baseline", "correction", "correction_gain"]:
                    with self.subTest(model=model, arm=arm):
                        argv, _ = command(root, model, sys.executable, root / "batch", "scene", root / "out", arm)
                        launcher = Path(argv[1])
                        launchers.add(launcher)
                        self.assertEqual(launcher.name, script)
                        self.assertEqual(argv[argv.index("--arm") + 1], arm)
                        self.assertTrue((launcher.parent / "gain.py").is_file())
                        source = launcher.read_text()
                        if model not in {"worldplay", "matrixgame"}:
                            self.assertIn("correction_gain", source)
                        if model == "worldplay":
                            arms = json.loads(Path(argv[argv.index("--arms") + 1]).read_text())
                            record = next(item for item in arms if item["name"] == arm)
                            self.assertEqual(bool(record.get("gain_compensation")), arm == "correction_gain")
                self.assertEqual(len(launchers), 1)

    def test_clone_checks_out_pins_and_lyra_observer_submodules(self):
        with tempfile.TemporaryDirectory() as td, patch("camera_loop.world_models.workspace.subprocess.run") as run:
            materialize(Path(td) / "work", {"models": ["sana"]}, clone=True)
        calls = [c.args[0] for c in run.call_args_list]
        pins = json.loads(REPOS.read_text())
        self.assertTrue(any(c[:2] == ["git", "clone"] and "--filter=blob:none" in c and pins["vipe"]["url"] in c for c in calls))
        self.assertTrue(any(c[-3:] == ["checkout", "--detach", pins["vipe"]["commit"]] for c in calls))
        self.assertTrue(any("submodule" in c and "Lyra-2/lyra_2/_src/inference/depth_anything_3" in c for c in calls))

    def test_bundle_has_no_model_assets_or_machine_paths(self):
        forbidden = {".pt", ".pth", ".ckpt", ".safetensors", ".mp4", ".npz", ".npy"}
        for p in list(ADAPTERS.rglob("*")) + list(SCORER.rglob("*")) + list((PACKAGE / "patches").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                self.assertNotIn(p.suffix, forbidden)
                self.assertNotRegex(p.read_text(), r"/home/\w", str(p))
                if p.suffix in {".py", ".json", ".sh", ".patch"}:   # research-history names
                    self.assertIsNone(re.search(r"\b(?:fair|wp_fair|batch_ours10|training_runs|gainprojf)\b", p.read_text()), str(p))


if __name__ == "__main__":
    unittest.main()
