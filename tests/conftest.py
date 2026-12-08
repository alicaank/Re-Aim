"""Make the adapter-only helpers (video_conversion, resource_residency) importable by name, as in the workspace."""
import sys

from camera_loop.world_models.workspace import ADAPTERS

if str(ADAPTERS / "models") not in sys.path:
    sys.path.append(str(ADAPTERS / "models"))
