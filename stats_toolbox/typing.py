import numpy as np
from numpy.typing import NDArray

# General
BroadcastableFloat = float | NDArray
Shape = tuple[int, ...]
RngLike = np.random.Generator | int | None  # Generator, seed, or None for fresh entropy

# Methods IO
Value = float | NDArray
Density = float | NDArray
Probability = float | NDArray
Frequency = float | NDArray  # t, same shape conventions as Value
CharacteristicValue = complex | NDArray  # complex128
