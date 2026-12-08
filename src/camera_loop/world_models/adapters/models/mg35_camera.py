"""Match Matrix-Game's float32 C2W storage followed by float64 inversion."""
import numpy as np


def native_w2c(commands):
    return np.linalg.inv(np.asarray(commands, np.float32).astype(np.float64)).astype(np.float32)

