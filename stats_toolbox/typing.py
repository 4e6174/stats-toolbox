from numpy.typing import NDArray

# General
BroadcastableFloat = float | NDArray
Shape = tuple[int, ...]

# Methods IO
Value = float | NDArray
Density = float | NDArray
Probability = float | NDArray
Frequency = float | NDArray  # t, same shape conventions as Value
CharacteristicValue = complex | NDArray  # complex128
