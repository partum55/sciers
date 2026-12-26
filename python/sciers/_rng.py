"""Generators for the ``rng`` and ``random_state`` arguments."""

import sys

import numers as _nm


def is_numpy_generator(x):
    numpy = sys.modules.get("numpy")  # unless it is imported, there is none
    return numpy is not None and isinstance(x, numpy.random.Generator)


def default_rng(seed=None):
    """``numers.random.default_rng``, which also takes a generator of NumPy: that one seeds ours."""
    if is_numpy_generator(seed):
        seed = seed.integers(0, 2**63, size=4).tolist()
    return _nm.random.default_rng(seed)
