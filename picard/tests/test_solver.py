# Authors: Pierre Ablin <pierre.ablin@inria.fr>
#          Alexandre Gramfort <alexandre.gramfort@inria.fr>
#
# License: BSD (3-clause)
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest

from picard import picard, permute, amari_distance
from picard.densities import Tanh, Exp, Cube, check_density


def test_dimension_reduction():
    N, T = 5, 1000
    n_components = 3
    rng = np.random.RandomState(42)
    S = rng.laplace(size=(N, T))
    A = rng.randn(N, N)
    X = np.dot(A, S)
    K, W, Y = picard(
        X, n_components=n_components, ortho=False, random_state=rng, max_iter=2
    )
    assert K.shape == (n_components, N)
    assert W.shape == (n_components, n_components)
    assert Y.shape, (n_components, T)
    with warnings.catch_warnings(record=True) as w:
        K, W, Y = picard(
            X, n_components=n_components, ortho=False, whiten=False, max_iter=1
        )
        assert len(w) == 2


@pytest.mark.parametrize("n_component", [5, 3])
@pytest.mark.parametrize("whiten", [False, True])
@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("w_init", [None, "id"])
def test_dots(n_component, whiten, ortho, w_init):
    N, T = 5, 100
    rng = np.random.RandomState(42)
    S = rng.laplace(size=(N, T))
    A = rng.randn(N, N)
    X = np.dot(A, S)
    if w_init == "id":
        if whiten:
            w_init = np.eye(n_component)
        else:
            w_init = np.eye(N)
    with warnings.catch_warnings(record=True):
        K, W, Y, X_mean = picard(
            X,
            ortho=ortho,
            whiten=whiten,
            return_X_mean=True,
            w_init=w_init,
            n_components=n_component,
            random_state=rng,
            max_iter=2,
            verbose=False,
        )
    if not whiten:
        K = np.eye(N)
    if ortho and whiten:
        assert_allclose(Y.dot(Y.T) / T, np.eye(n_component), atol=1e-8)
    Y_prime = np.dot(W, K).dot(X - X_mean[:, None])
    assert_allclose(Y, Y_prime, atol=1e-7)


def test_pre_fastica():
    N, T = 3, 1000
    rng = np.random.RandomState(42)
    names = ["tanh", "cube"]
    for j, fun in enumerate([Tanh(params=dict(alpha=0.5)), "cube"]):
        if j == 0:
            S = rng.laplace(size=(N, T))
        else:
            S = rng.uniform(low=-1, high=1, size=(N, T))
        A = rng.randn(N, N)
        X = np.dot(A, S)
        K, W, Y = picard(
            X, fun=fun, ortho=False, random_state=0, fastica_it=10
        )
        if fun == "tanh":
            fun = Tanh()
        elif fun == "exp":
            fun = Exp()
        elif fun == "cube":
            fun = Cube()
        # Get the final gradient norm
        psiY = fun.score_and_der(Y)[0]
        G = np.inner(psiY, Y) / float(T) - np.eye(N)
        err_msg = "fun %s, gradient norm greater than tol" % names[j]
        assert_allclose(G, np.zeros((N, N)), atol=1e-7, err_msg=err_msg)
        assert Y.shape == X.shape
        assert W.shape == A.shape
        assert K.shape == A.shape
        WA = W.dot(K).dot(A)
        WA = permute(WA)  # Permute and scale
        err_msg = "fun %s, wrong unmixing matrix" % names[j]
        assert_allclose(WA, np.eye(N), rtol=0, atol=1e-1, err_msg=err_msg)


def test_picard():
    N, T = 3, 1000
    rng = np.random.RandomState(42)
    names = ["tanh", "cube"]
    for j, fun in enumerate([Tanh(params=dict(alpha=0.5)), "cube"]):
        if j == 0:
            S = rng.laplace(size=(N, T))
        else:
            S = rng.uniform(low=-1, high=1, size=(N, T))
        A = rng.randn(N, N)
        X = np.dot(A, S)
        K, W, Y = picard(X, fun=fun, ortho=False, random_state=0)
        if fun == "tanh":
            fun = Tanh()
        elif fun == "exp":
            fun = Exp()
        elif fun == "cube":
            fun = Cube()
        # Get the final gradient norm
        psiY = fun.score_and_der(Y)[0]
        G = np.inner(psiY, Y) / float(T) - np.eye(N)
        err_msg = "fun %s, gradient norm greater than tol" % names[j]
        assert_allclose(G, np.zeros((N, N)), atol=1e-7, err_msg=err_msg)
        assert Y.shape == X.shape
        assert W.shape == A.shape
        assert K.shape == A.shape
        WA = W.dot(K).dot(A)
        WA = permute(WA)  # Permute and scale
        err_msg = "fun %s, wrong unmixing matrix" % names[j]
        assert_allclose(WA, np.eye(N), rtol=0, atol=1e-1, err_msg=err_msg)


def test_extended():
    N, T = 4, 2000
    n = N // 2
    rng = np.random.RandomState(42)

    S = np.concatenate(
        (rng.laplace(size=(n, T)), rng.uniform(low=-1, high=1, size=(n, T))),
        axis=0,
    )
    print(S.shape)
    A = rng.randn(N, N)
    X = np.dot(A, S)
    K, W, Y = picard(X, ortho=False, random_state=0, extended=True)
    assert Y.shape == X.shape
    assert W.shape == A.shape
    assert K.shape == A.shape
    WA = W.dot(K).dot(A)
    WA = permute(WA)  # Permute and scale
    err_msg = "wrong unmixing matrix"
    assert_allclose(WA, np.eye(N), rtol=0, atol=1e-1, err_msg=err_msg)


def test_extended_non_orthogonal_w_init():
    N, T = 4, 2000
    n = N // 2
    rng = np.random.RandomState(42)
    S = np.concatenate(
        (rng.laplace(size=(n, T)), rng.uniform(low=-1, high=1, size=(n, T))),
        axis=0,
    )
    A = rng.randn(N, N)
    X = np.dot(A, S)
    w_init = rng.randn(N, N) * 2.0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        K, W, Y = picard(
            X, ortho=False, extended=True, whiten=True, w_init=w_init
        )
        assert len(w) == 0
    psiY, psidY = Tanh().score_and_der(Y)
    G = np.inner(psiY, Y) / float(T)
    C = np.dot(Y, Y.T) / float(T)
    signs = np.sign(np.mean(psidY, axis=1) * np.diag(C) - np.diag(G))
    G_true = G * signs[:, None] + C - np.eye(N)
    assert_allclose(G_true, np.zeros((N, N)), atol=1e-6)
    WA = permute(W.dot(K).dot(A))
    assert_allclose(WA, np.eye(N), rtol=0, atol=1e-1)


def test_shift():
    N, T = 5, 1000
    rng = np.random.RandomState(42)
    S = rng.laplace(size=(N, T))
    A = rng.randn(N, N)
    offset = rng.randn(N)
    X = np.dot(A, S) + offset[:, None]
    _, W, Y, X_mean = picard(
        X, ortho=False, whiten=False, return_X_mean=True, random_state=rng
    )
    assert_allclose(offset, X_mean, rtol=0, atol=0.2)
    WA = W.dot(A)
    WA = permute(WA)
    assert_allclose(WA, np.eye(N), rtol=0, atol=0.2)
    _, W, Y, X_mean = picard(
        X,
        ortho=False,
        whiten=False,
        centering=False,
        return_X_mean=True,
        random_state=rng,
    )
    assert X_mean.shape == (N,)
    assert_allclose(X_mean, 0)
    _, W, Y, X_mean, _ = picard(
        X,
        ortho=False,
        whiten=False,
        centering=False,
        return_X_mean=True,
        return_n_iter=True,
        random_state=rng,
    )
    assert X_mean.shape == (N,)
    assert_allclose(X_mean, 0)
    assert_allclose(Y, np.dot(W, X - X_mean[:, None]), atol=1e-7)


def test_picardo():
    N, T = 3, 2000
    rng = np.random.RandomState(4)
    S = rng.laplace(size=(N, T))
    A = rng.randn(N, N)
    X = np.dot(A, S)
    names = ["tanh", "exp", "cube"]
    for fastica_it in [None, 2]:
        for fun in names:
            print(fun)
            K, W, Y = picard(
                X,
                fun=fun,
                ortho=True,
                random_state=rng,
                fastica_it=fastica_it,
                verbose=True,
                extended=True,
            )
            if fun == "tanh":
                fun = Tanh()
            elif fun == "exp":
                fun = Exp(params={"alpha": 0.1})
            elif fun == "cube":
                fun = Cube()
            # Get the final gradient norm
            psiY = fun.score_and_der(Y)[0]
            G = np.inner(psiY, Y) / float(T) - np.eye(N)
            G = (G - G.T) / 2.0  # take skew-symmetric part
            err_msg = "fun %s, gradient norm greater than tol" % fun
            assert_allclose(G, np.zeros((N, N)), atol=1e-7, err_msg=err_msg)
            assert Y.shape == X.shape
            assert W.shape == A.shape
            assert K.shape == A.shape
            WA = W.dot(K).dot(A)
            WA = permute(WA)  # Permute and scale
            err_msg = "fun %s, wrong unmixing matrix" % fun
            assert_allclose(WA, np.eye(N), rtol=0, atol=0.1, err_msg=err_msg)


def test_bad_custom_density():
    class CustomDensity(object):
        def log_lik(self, Y):
            return Y**4 / 4

        def score_and_der(self, Y):
            return Y**3, 3 * Y**2 + 2.0

    fun = CustomDensity()
    X = np.random.randn(2, 10)
    try:
        picard(X, fun=fun, random_state=0)
    except AssertionError:
        pass
    else:
        raise (AssertionError, "Bad function undetected")


def test_fun():
    for fun in [Tanh(), Exp(), Cube()]:
        check_density(fun)


@pytest.mark.parametrize("mode", ["lap", "gauss"])
@pytest.mark.parametrize("ortho", [True, False])
def test_no_regression(mode, ortho):
    n_tests = 10
    baseline = {}
    baseline["lap", True] = 17.0
    baseline["lap", False] = 23.0
    baseline["gauss", True] = 58.0
    baseline["gauss", False] = 60.0
    N, T = 10, 1000
    n_iters = []
    for i in range(n_tests):
        rng = np.random.RandomState(i)
        if mode == "lap":
            S = rng.laplace(size=(N, T))
        else:
            S = rng.randn(N, T)
        A = rng.randn(N, N)
        X = np.dot(A, S)
        _, _, _, n_iter = picard(
            X, return_n_iter=True, ortho=ortho, random_state=rng
        )
        n_iters.append(n_iter)
    n_mean = np.mean(n_iters)
    nb_mean = baseline[mode, ortho]
    err_msg = "mode=%s, ortho=%s. %d iterations, expecting <%d."
    assert n_mean < nb_mean, err_msg % (mode, ortho, n_mean, nb_mean)


def test_line_search_overflow():
    """Test that _line_search handles expm overflow gracefully.

    Regression test for NumPy 2.x compatibility: when the L-BFGS direction
    has large entries, expm overflows internally. The line search should
    reject such steps instead of crashing.
    """
    from picard._core_picard import _line_search

    N, T = 5, 1000
    rng = np.random.RandomState(42)
    Y = rng.randn(N, T)
    W = np.eye(N)
    density = Tanh()
    signs = np.ones(N)

    # A direction with large diagonal causes expm to overflow internally
    direction = np.eye(N) * 800
    with np.errstate(over='raise', invalid='raise'):
        converged, _, _, _, _ = _line_search(
            Y, W, density, direction, signs, None, 10, False, True, False
        )
    assert not converged


def test_extended_iter0_loss(monkeypatch):
    """Test that iteration 0 in extended mode uses true signs for loss."""
    from picard import _core_picard

    N, T = 4, 2000
    rng = np.random.RandomState(0)
    S = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(N, T))
    A = rng.randn(N, N)
    X = A @ S
    X -= X.mean(axis=1, keepdims=True)
    u, d, _ = np.linalg.svd(X, full_matrices=False)
    X_white = ((u / d).T * np.sqrt(T)) @ X

    density = Tanh()
    orig_ls = _core_picard._line_search
    for ortho in [True, False]:
        seen = []

        def wrapped_ls(Y, W, dens, direction, signs, current_loss, *args):
            true_loss = _core_picard._loss(
                Y, W, dens, signs, ortho, extended=True
            )
            seen.append((current_loss, true_loss, signs.copy()))
            return orig_ls(Y, W, dens, direction, signs, current_loss, *args)

        monkeypatch.setattr(_core_picard, "_line_search", wrapped_ls)
        Y_out, W_out, infos = _core_picard.core_picard(
            X_white, density=density, ortho=ortho, extended=True, max_iter=1
        )
        assert len(seen) >= 1
        passed_loss, true_loss, signs = seen[0]
        assert np.any(signs < 0)
        assert passed_loss is None or np.isclose(passed_loss, true_loss)
        new_loss = _core_picard._loss(
            Y_out, W_out, density, signs, ortho, extended=True
        )
        assert new_loss < true_loss


def test_hessian_diagonal_regularization_and_solve():
    """Test diagonal regularization and singularity-free _solve_hessian."""
    from picard._core_picard import _regularize_hessian, _solve_hessian

    h = np.array([[1.0, 2.0], [2.0, -1.5]])
    h_off = np.ones(2)
    lambda_min = 0.01
    G = np.array([[0.5, 0.1], [0.2, 0.5]])

    h_reg = _regularize_hessian(h.copy(), h_off, lambda_min)
    assert_allclose(np.diag(h_reg) + h_off, [2.0, lambda_min])

    with np.errstate(divide='raise', invalid='raise'):
        out = _solve_hessian(h_reg, h_off, G)

    assert np.all(np.isfinite(out))
    assert_allclose(out[0, 0], G[0, 0] / 2.0)
    assert_allclose(out[1, 1], G[1, 1] / lambda_min)
    # Off-diagonal 2x2 block solves [[2, 1], [1, 2]] @ [x, y] = [0.1, 0.2]
    assert_allclose(out[0, 1], (2.0 * 0.1 - 0.2) / 3.0)
    assert_allclose(out[1, 0], (2.0 * 0.2 - 0.1) / 3.0)


def test_line_search_fallback_failure():
    """Test that failed line search preserves state and does not corrupt W."""
    from picard._core_picard import _line_search, _loss, core_picard

    N, T = 3, 50
    rng = np.random.RandomState(0)
    Y = rng.randn(N, T)
    W = np.eye(N)
    density = Tanh()
    signs = np.ones(N)
    init_loss = _loss(Y, W, density, signs, False, False)

    # ls_tries=0 should not raise UnboundLocalError and should keep state
    converged, Y_ret, W_ret, loss_ret, step = _line_search(
        Y, W, density, np.eye(N), signs, init_loss, 0, False, False, False
    )
    assert not converged
    assert_allclose(Y_ret, Y)
    assert_allclose(W_ret, W)
    assert loss_ret == init_loss
    assert_allclose(step, 0)

    # When even the gradient fallback fails, core_picard keeps the valid state
    class SteepDensity:
        def log_lik(self, y):
            return np.exp(y ** 2)

        def score_and_der(self, y):
            e = np.exp(y ** 2)
            return 2 * y * e, (2 + 4 * y ** 2) * e

    Y_steep = rng.randn(N, T) * 5.0
    steep = SteepDensity()
    init_steep_loss = _loss(Y_steep, np.eye(N), steep, signs, False, False)
    Y_out, W_out, infos = core_picard(
        Y_steep, density=steep, ortho=False, extended=False,
        max_iter=5, ls_tries=2
    )
    assert not infos['converged']
    assert np.all(np.isfinite(W_out))
    assert np.all(np.isfinite(Y_out))
    final_loss = _loss(Y_out, W_out, steep, signs, False, False)
    assert np.isfinite(final_loss)
    assert final_loss <= init_steep_loss
    assert_allclose(Y_out, np.dot(W_out, Y_steep))


def test_amari_distance():
    p = 3
    rng = np.random.RandomState(0)
    A = rng.randn(p, p)
    W = np.linalg.pinv(A)
    scale = rng.randn(p)
    perm = np.argsort(rng.randn(p))
    W = W[perm]
    W *= scale[:, None]
    assert amari_distance(W, A) < 1e-6


def test_lbfgs_curvature_guard(monkeypatch):
    """Test that L-BFGS skips memory updates when s^T y <= 0."""
    from picard import _core_picard

    # Zero input produces G = -I on every iteration, so y = G - G_old = 0
    X_zero = np.zeros((3, 50))
    with np.errstate(divide='raise', invalid='raise'):
        Y_out, W_out, _ = _core_picard.core_picard(
            X_zero, ortho=False, extended=False, max_iter=3
        )
    assert np.all(np.isfinite(W_out))
    assert np.all(np.isfinite(Y_out))

    # Also verify non-positive curvature pairs are never stored in r_list
    recorded_r = []
    orig_lbfgs = _core_picard._l_bfgs_direction

    def wrapped_lbfgs(G, h, h_off, s_list, y_list, r_list, ortho):
        recorded_r.extend(r_list)
        return orig_lbfgs(G, h, h_off, s_list, y_list, r_list, ortho)

    monkeypatch.setattr(_core_picard, "_l_bfgs_direction", wrapped_lbfgs)
    rng = np.random.RandomState(0)
    X = rng.randn(4, 500)
    _core_picard.core_picard(
        X, density=Exp(params={"alpha": 1.0}), ortho=False, max_iter=15
    )
    assert all(np.isfinite(r) and r > 0 for r in recorded_r)
