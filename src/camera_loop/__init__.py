"""Re-Aim: camera feedback for frozen video world models.

Subpackages:
  core          controller, motion gain compensation, geometry, native-unit alignment and calibration, quality checks
  datasets      batch import and validation, DL3DV preparation
  evaluation    trajectory scoring and the VIPE scorer
  world_models  model registry, workspace setup, experiment plans, model adapters and upstream patches
  cli           the `reaim` and `camera-loop` commands
"""
from camera_loop.core.alignment import AlignmentError, CameraAlignment, align_model, depth_fit
from camera_loop.core.controller import CorrectionSession, Measurement, rejoin
from camera_loop.core.gain import ProjectedGainFloor
from camera_loop.core.geometry import PixelTransform, reanchor
from camera_loop.core.hooks import AlignedLoop, ModelHooks
from camera_loop.core.memory import MemoryWrite, bridge_future, stage_memory_write
from camera_loop.core.online_units import CalibrationUnavailable, OnlineDepthCalibration, runtime_anchor_scale
from camera_loop.world_models.registry import register_model

__all__ = [
    "CameraAlignment", "AlignmentError", "align_model", "depth_fit",
    "CorrectionSession", "Measurement", "rejoin", "ProjectedGainFloor",
    "PixelTransform", "reanchor",
    "ModelHooks", "AlignedLoop", "register_model",
    "MemoryWrite", "stage_memory_write", "bridge_future",
    "CalibrationUnavailable", "OnlineDepthCalibration", "runtime_anchor_scale",
]
