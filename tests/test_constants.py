"""``sciers.constants`` against ``scipy.constants``, both of which have CODATA's values of 2022."""

import inspect
import warnings

import numpy as np
import pytest
import sciers.constants as so
import scipy.constants as sp
from scipy.constants import _codata

# SciPy gives these of 2022 the values of 2014, from their names then.
STALE = {"natural unit of momentum", "natural unit of momentum in MeV/c"}


def test_names_and_signatures():
    modules = {"codata", "constants", "test"}
    assert sorted(so.__all__) == sorted(set(sp.__all__) - modules)
    for name in so.__all__:
        ours, theirs = getattr(so, name), getattr(sp, name)
        if inspect.isfunction(ours):
            ours, theirs = (inspect.signature(f).parameters.values() for f in (ours, theirs))
            assert [(p.name, p.kind, p.default) for p in ours] == [(p.name, p.kind, p.default) for p in theirs], name
        elif isinstance(ours, int | float):
            assert (type(ours), ours) == (type(theirs), theirs), name


def test_table():
    assert set(so.physical_constants) == set(sp.physical_constants)
    assert so.find() == sp.find()
    for name, constant in so.physical_constants.items():
        expected = (_codata._physical_constants_2022 if name in STALE else sp.physical_constants)[name]
        assert constant == expected, name


@pytest.mark.parametrize("f", ["value", "unit", "precision"])
def test_lookup(f):
    for name in so.physical_constants:
        with warnings.catch_warnings(record=True) as ours:
            warnings.simplefilter("always")
            x = getattr(so, f)(name)
        with warnings.catch_warnings(record=True) as theirs:
            warnings.simplefilter("always")
            y = getattr(sp, f)(name)
        assert [str(w.message) for w in ours] == [str(w.message) for w in theirs], name
        assert all(w.category is so.ConstantWarning and w.filename == __file__ for w in ours)
        assert name in STALE or x == y
    with pytest.raises(KeyError):
        getattr(so, f)("phlogiston")


def test_find(capsys):
    for sub in ["BOLTZMANN", "radius", "mom.um", "phlogiston", ""]:
        assert so.find(sub) == sp.find(sub)
    assert so.find("radius", disp=True) is None
    assert capsys.readouterr().out.splitlines() == so.find("radius")


@pytest.mark.parametrize("old", ["Celsius", "K", "fahrenheit", "r"])
@pytest.mark.parametrize("new", ["c", "kelvin", "F", "Rankine"])
def test_temperatures(old, new):
    for x in [3, [1, -40], np.float32([1.5, 300]), np.array([[np.nan, np.inf, -0.0]]), []]:
        ours, theirs = np.asarray(so.convert_temperature(x, old, new)), sp.convert_temperature(x, old, new)
        np.testing.assert_array_equal(ours, theirs, strict=np.ndim(x) > 0)


def test_unknown_scale():
    with pytest.raises(NotImplementedError, match="old_scale="):
        so.convert_temperature(1, "cheddar", "k")
    with pytest.raises(NotImplementedError, match="new_scale="):
        so.convert_temperature(1, "k", "brie")


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_light():
    for x in [5e-7, [1, 299792458], np.float32([2, 0])]:
        for f in ["lambda2nu", "nu2lambda"]:
            np.testing.assert_array_equal(np.asarray(getattr(so, f)(x)), getattr(sp, f)(x))
