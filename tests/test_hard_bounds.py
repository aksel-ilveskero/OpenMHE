"""Tests for HardBounds on plant states and inputs."""

from __future__ import annotations

import numpy as np
import pytest

import openmhe as mhe


def _base(ny=1, nx=1):
    obj = mhe.ObjectiveBuilder()
    obj.add(mhe.MeasurementTerm(mhe.L2Penalty(), mhe.NoiseWeight(ny, cov=0.1)))
    obj.add(mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(nx, cov=0.01)))
    return obj


def _scalar_two_input():
    return mhe.SystemModel.from_matrices(
        np.array([[0.9]]),
        np.array([[0.1, 0.05]]),
        np.array([[1.0]]),
        None,
        is_discrete=True,
        dt=0.01,
    )


def test_hardbounds_rejects_second_instance():
    obj = _base()
    b1 = mhe.HardBounds()
    b1.set_u_bounds(indices=[0], lower=0.0)
    b2 = mhe.HardBounds()
    b2.set_u_bounds(indices=[1], lower=0.0)
    obj.add(b1)
    with pytest.raises(ValueError, match="at most one HardBounds"):
        obj.add(b2)


def test_hardbounds_known_input_conflict_raises():
    pytest.importorskip("acados_template")
    obj = _base()
    obj.add(mhe.KnownInput([0]))
    obj.add(mhe.UnknownInput([1]))
    bounds = mhe.HardBounds()
    bounds.set_u_bounds(indices=[0], lower=0.0)
    obj.add(bounds)
    with pytest.raises(ValueError, match="conflicts with KnownInput"):
        mhe.build_mhe_solver(
            _scalar_two_input(), 5, obj, dt=0.01, already_discrete=True
        )


def test_unknown_input_lower_bound():
    """Controlled UnknownInput respects lbu >= 0."""
    pytest.importorskip("acados_template")
    system = _scalar_two_input()
    obj = _base()
    obj.add(mhe.KnownInput([0]))
    obj.add(mhe.UnknownInput([1]))
    bounds = mhe.HardBounds()
    bounds.set_u_bounds(indices=[1], lower=0.0)
    obj.add(bounds)
    N = 5
    solver = mhe.build_mhe_solver(
        system, N, obj, dt=0.01, already_discrete=True
    )
    assert solver._nbu == 2  # pin on 0 + hard on 1
    assert solver._pin_slots == [0]
    np.testing.assert_allclose(solver._lbu_template[1], 0.0)

    n = 40
    # True load is negative — unconstrained MHE would go negative
    u1_true = -np.linspace(0.5, 1.5, n)
    u0 = np.zeros(n)
    x = np.zeros(n)
    A, B = system.A, system.B
    for k in range(1, n):
        x[k] = A[0, 0] * x[k - 1] + B[0, 0] * u0[k - 1] + B[0, 1] * u1_true[k - 1]
    y = x.reshape(1, -1) + np.random.default_rng(0).normal(0, 0.01, (1, n))
    u = np.vstack([u0, np.zeros(n)])
    uh, _ = mhe.run_solver(solver, y, u)
    finite = uh[1, np.isfinite(uh[1])]
    assert finite.size > 0
    assert np.min(finite) >= -1e-6


def test_random_walk_input_lower_bound():
    """InputRandomWalk plant-index bound maps to RW state lbx."""
    pytest.importorskip("acados_template")
    system = _scalar_two_input()
    obj = _base()
    obj.add(mhe.KnownInput([0]))
    obj.add(mhe.InputRandomWalk([1], lambda_u=1.0))
    bounds = mhe.HardBounds()
    bounds.set_u_bounds(indices=[1], lower=0.0)
    obj.add(bounds)
    N = 5
    solver = mhe.build_mhe_solver(
        system, N, obj, dt=0.01, already_discrete=True
    )
    # RW bound is state-side; only KnownInput pin on idxbu
    assert solver._nbu == 1
    assert solver._load_state_col[1] == system.nx  # nx_base

    n = 40
    u1_true = -np.linspace(0.5, 1.5, n)
    u0 = np.zeros(n)
    x = np.zeros(n)
    A, B = system.A, system.B
    for k in range(1, n):
        x[k] = A[0, 0] * x[k - 1] + B[0, 0] * u0[k - 1] + B[0, 1] * u1_true[k - 1]
    y = x.reshape(1, -1) + np.random.default_rng(1).normal(0, 0.01, (1, n))
    u = np.vstack([u0, np.zeros(n)])
    uh, _ = mhe.run_solver(solver, y, u)
    finite = uh[1, np.isfinite(uh[1])]
    assert finite.size > 0
    assert np.min(finite) >= -1e-6


def test_state_bound_active():
    """Plant state HardBounds write idxbx on the OCP."""
    pytest.importorskip("acados_template")
    system = _scalar_two_input()
    obj = _base()
    obj.add(mhe.KnownInput([0]))
    obj.add(mhe.UnknownInput([1]))
    bounds = mhe.HardBounds()
    bounds.set_x_bounds(indices=[0], lower=-0.5, upper=0.5)
    obj.add(bounds)
    solver = mhe.build_mhe_solver(
        system, 5, obj, dt=0.01, already_discrete=True
    )
    n = 30
    u0 = np.ones(n)
    u1 = np.zeros(n)
    x = np.zeros(n)
    A, B = system.A, system.B
    for k in range(1, n):
        x[k] = A[0, 0] * x[k - 1] + B[0, 0] * u0[k - 1] + B[0, 1] * u1[k - 1]
    y = x.reshape(1, -1)
    u = np.vstack([u0, u1])
    _, xh = mhe.run_solver(solver, y, u)
    finite = xh[0, np.isfinite(xh[0])]
    assert finite.size > 0
    assert np.min(finite) >= -0.5 - 1e-5
    assert np.max(finite) <= 0.5 + 1e-5


def test_c_parity_with_rw_bound():
    """Python and C agree when RandomWalk input has a lower bound."""
    pytest.importorskip("acados_template")
    system = _scalar_two_input()
    obj = _base()
    obj.add(mhe.KnownInput([0]))
    obj.add(mhe.InputRandomWalk([1], lambda_u=1.0))
    bounds = mhe.HardBounds()
    bounds.set_u_bounds(indices=[1], lower=0.0)
    obj.add(bounds)
    N = 5
    solver = mhe.build_mhe_solver(
        system, N, obj, dt=0.01, already_discrete=True
    )
    rng = np.random.default_rng(2)
    n_steps = N + 15
    y = rng.normal(size=(1, n_steps))
    u = np.vstack([rng.normal(size=n_steps), np.zeros(n_steps)])
    u_py, x_py = mhe.run_solver(solver, y, u)
    u_c, x_c = mhe.run_c_solver(solver, y, u, rebuild=True)
    mask = np.isfinite(u_py) & np.isfinite(u_c)
    assert np.any(mask)
    np.testing.assert_allclose(u_c[mask], u_py[mask], rtol=1e-5, atol=1e-5)
    mask_x = np.isfinite(x_py) & np.isfinite(x_c)
    np.testing.assert_allclose(x_c[mask_x], x_py[mask_x], rtol=1e-4, atol=0.05)
    finite = u_py[1, np.isfinite(u_py[1])]
    assert np.min(finite) >= -1e-6
