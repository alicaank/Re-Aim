"""Run the materialized DA3 observer worker with its fake DA3 and check the optional quality guard."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from camera_loop.world_models.workspace import A, materialize


def measure(worker, tmp, mode, anchor_depth):
    req, out = Path(tmp) / "req.npz", Path(tmp) / "out.npz"
    rgb = np.zeros((32, 32, 3), np.uint8)
    np.savez(req, anchor=rgb, frames=np.stack([rgb, rgb]), K=np.eye(3, dtype=np.float32), query=np.array([2]),
             anchor_depth=anchor_depth, max_views=np.int64(16), tail=np.int64(1))
    env = dict(os.environ, REAIM_DA3_FAKE="1", CUDA_VISIBLE_DEVICES="")
    env.pop("REAIM_OBSERVER_QUALITY", None)
    if mode:
        env["REAIM_OBSERVER_QUALITY"] = mode
    lines = json.dumps(dict(cmd="measure", req=str(req), out=str(out))) + "\n" + '{"cmd": "quit"}\n'
    result = subprocess.run([sys.executable, str(worker)], input=lines, env=env, capture_output=True, text=True, timeout=120)
    replies = [json.loads(line[6:] if line.startswith("READY ") else line) for line in result.stdout.splitlines()]
    assert replies and replies[0]["fake"], result.stderr
    return replies[1]


class ObserverQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("torch is needed to run the observer worker")
        cls.tmp = tempfile.TemporaryDirectory()
        w = Path(cls.tmp.name) / "work"
        materialize(w, {"models": ["sana"]})
        cls.worker = w / A / "pose_observer/da3_worker.py"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plain_worker_reports_no_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            reply = measure(self.worker, tmp, None, np.ones((32, 32), np.float32))
        self.assertTrue(reply["ok"])
        self.assertIsNone(reply["calls"][0]["quality"])

    def test_guard_reports_and_enforces(self):
        with tempfile.TemporaryDirectory() as tmp:
            reply = measure(self.worker, tmp, "enforce", np.ones((32, 32), np.float32))
        self.assertTrue(reply["ok"], reply)
        self.assertTrue(reply["calls"][0]["quality"]["passed"])
        bad = np.ones((32, 32), np.float32)
        bad[:, 16:] = 100.0                      # depth ratio far from uniform
        with tempfile.TemporaryDirectory() as tmp:
            reported = measure(self.worker, tmp, "report", bad)
        self.assertTrue(reported["ok"])
        self.assertFalse(reported["calls"][0]["quality"]["passed"])
        with tempfile.TemporaryDirectory() as tmp:
            enforced = measure(self.worker, tmp, "enforce", bad)
        self.assertFalse(enforced["ok"])
        self.assertIn("nonuniform_depth_ratio", enforced["quality"]["reasons"])


if __name__ == "__main__":
    unittest.main()
