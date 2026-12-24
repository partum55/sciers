import numers as nm
import numpy as np
import pytest
import sciers.optimize as opt
import scipy.optimize as so


def same(res, ref):
    for a, b in zip(res, ref, strict=True):
        assert np.asarray(a).tolist() == b.tolist()


@pytest.mark.parametrize("shape", [(1, 1), (5, 5), (4, 9), (9, 4), (30, 30), (0, 0), (0, 3), (3, 0)])
@pytest.mark.parametrize("maximize", [False, True])
def test_linear_sum_assignment(shape, maximize):
    rng = np.random.default_rng(1)
    for _ in range(5):
        # Small integers, so that there are many optimal assignments, and SciPy's choice among them.
        for cost in (rng.integers(0, 4, shape), rng.random(shape)):
            same(opt.linear_sum_assignment(nm.asarray(cost), maximize), so.linear_sum_assignment(cost, maximize))


def test_linear_sum_assignment_forbidden_pairs():
    rng = np.random.default_rng(2)
    for _ in range(50):
        cost = rng.random((8, 11))
        cost[rng.random((8, 11)) < 0.75] = np.inf
        try:
            ref = so.linear_sum_assignment(cost)
        except ValueError as e:
            with pytest.raises(ValueError, match=str(e)):
                opt.linear_sum_assignment(nm.asarray(cost))
        else:
            same(opt.linear_sum_assignment(nm.asarray(cost)), ref)


@pytest.mark.parametrize("cost", [[1, 2], np.zeros((2, 2, 2)), [[np.nan, 1], [1, 1]], [[-np.inf, 1], [1, 1]],
                                  np.array([["a"]]), [[1j]]])
def test_linear_sum_assignment_errors(cost):
    with pytest.raises((ValueError, TypeError)) as ref:
        so.linear_sum_assignment(cost)
    with pytest.raises(ref.type):
        opt.linear_sum_assignment(cost)


@pytest.mark.parametrize("increasing", [True, False])
def test_isotonic_regression(increasing):
    rng = np.random.default_rng(3)
    for n in (0, 1, 2, 7, 200):
        for y in (rng.standard_normal(n), rng.integers(0, 3, n)):
            for w in (None, rng.random(n) + 0.1):
                ref = so.isotonic_regression(y, weights=w, increasing=increasing) if n else None
                res = opt.isotonic_regression(y, weights=w, increasing=increasing)
                if ref is None:
                    assert len(res.x) == 0 and np.asarray(res.blocks).tolist() == [0]
                    continue
                np.testing.assert_allclose(np.asarray(res.x), ref.x, rtol=1e-12, atol=1e-15)
                np.testing.assert_allclose(np.asarray(res.weights), ref.weights, rtol=1e-12)
                assert np.asarray(res.blocks).tolist() == ref.blocks.tolist()


@pytest.mark.parametrize(("y", "w"), [([[0, 1]], None), ([0, 1], [[1, 2]]), ([0, 1], [1]), (1, [1, 2]), ([0, 1], [0, 1])])
def test_isotonic_regression_errors(y, w):
    with pytest.raises(ValueError):
        opt.isotonic_regression(y, weights=w)


@pytest.mark.parametrize("maximize", [False, True])
def test_quadratic_assignment(maximize):
    rng = np.random.default_rng(3)
    for n in (0, 1, 2, 5, 9):
        for _ in range(10):
            A, B = (rng.integers(0, 50, (n, n)) for _ in range(2))
            seeds = np.array([rng.permutation(n)[: n // 3] for _ in range(2)]).T
            start = np.arange(n)
            for method, options in (
                ("faq", {}),
                ("faq", {"partial_match": seeds, "maxiter": 5, "tol": 1e-6}),
                ("faq", {"P0": np.eye(n - len(seeds)), "partial_match": seeds}),
                # Nothing is left to chance where the guess covers every node.
                ("2opt", {"partial_guess": np.c_[start, start[::-1]]}),
                ("2opt", {"partial_match": seeds, "partial_guess": np.c_[start, start]}),
            ):
                if method == "2opt" and n and "partial_match" in options:
                    options = {"partial_match": seeds, "partial_guess": np.empty((0, 2), int), "rng": 0}
                    r = opt.quadratic_assignment(nm.asarray(A), nm.asarray(B), method,
                                                 {**options, "maximize": maximize})
                    col = np.asarray(r.col_ind)
                    assert sorted(col.tolist()) == list(range(n))
                    assert col[seeds[:, 0]].tolist() == seeds[:, 1].tolist()
                    assert r.fun == (A * B[col][:, col]).sum()
                    continue
                options = {**options, "maximize": maximize}
                ref = so.quadratic_assignment(A, B, method, options)
                ours = {k: nm.asarray(v) if isinstance(v, np.ndarray) else v for k, v in options.items()}
                r = opt.quadratic_assignment(nm.asarray(A), nm.asarray(B), method, ours)
                assert np.asarray(r.col_ind).tolist() == ref.col_ind.tolist(), (n, method)
                assert (r.fun, r.nit) == (ref.fun, ref.nit)


def test_quadratic_assignment_random_choices():
    rng = np.random.default_rng(4)
    A, B = (nm.asarray(rng.random((12, 12))) for _ in range(2))
    for method, options in (("faq", {"P0": "randomized", "shuffle_input": True}), ("2opt", {})):
        first, again = (opt.quadratic_assignment(A, B, method, {**options, "rng": 7}) for _ in range(2))
        assert first.col_ind.tolist() == again.col_ind.tolist()
        assert sorted(first.col_ind.tolist()) == list(range(12))
    with pytest.warns(opt.OptimizeWarning, match="Unknown solver options"):
        opt.quadratic_assignment(A, B, options={"nothing": 1})


@pytest.mark.parametrize("args", [
    ([[1, 2]], [[1]]),
    ([[1]], [[1, 2]]),
    ([[1]], [[1, 0], [0, 1]]),
    ([[1]], [[1]], "other"),
    ([[1]], [[1]], "faq", {"maxiter": 0}),
    ([[1]], [[1]], "faq", {"tol": 0}),
    ([[1]], [[1]], "faq", {"P0": "other"}),
    ([[1, 0], [0, 1]], [[1, 0], [0, 1]], "faq", {"P0": [[1, 1], [0, 0]]}),
    ([[1]], [[1]], "faq", {"partial_match": [[0, 1]]}),
    ([[1]], [[1]], "faq", {"partial_match": [[0, -1]]}),
    ([[1]], [[1]], "2opt", {"partial_guess": [[0, 0, 0]]}),
])
def test_quadratic_assignment_errors(args):
    with pytest.raises(ValueError) as expected:
        so.quadratic_assignment(*args)
    with pytest.raises(ValueError) as got:
        opt.quadratic_assignment(*args)
    assert str(got.value).split(" in {")[0] == str(expected.value).split(" in {")[0]
