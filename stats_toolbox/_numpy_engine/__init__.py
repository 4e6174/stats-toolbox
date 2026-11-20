"""Internal numerical backend: batched numpy routines on functions sampled on grids.

Not part of the public API: import the public modules (distribution, transforms, convolution) instead.

Convention, different from the broadcasting rule of the distributions: axis 0 is the axis of the grid points, and
the following axes (m1,...,mN) are batch axes.
"""
