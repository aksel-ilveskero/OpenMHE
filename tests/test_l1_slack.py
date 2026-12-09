"""Exact L1 penalties via soft-constraint slacks (``L1Penalty(epsilon=0)``)."""

from __future__ import annotations

import gc

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, minimize

import openmhe as mhe

N = 5


def test_l1_penalty_modes():
    assert mhe.L1Penalty().uses_slack
    assert not mhe.L1Penalty().requires_nonlinear_cost
    assert not mhe.L1Penalty(epsilon=0.1).uses_slack
    assert mhe.L1Penalty(epsilon=0.1).requires_nonlinear_cost
    assert not mhe.L2Penalty().uses_slack


def _tiny_problem(l1_on: str):
    """1-state plant, one unknown input; L1 on the input difference or measurement."""
    A = np.array([[0.9]])
    B = np.array([[0.2]])
    C = np.array([[1.0]])
    D = np.zeros((1, 1))
    system = mhe.SystemModel.from_matrices(A, B, C, D, is_discrete=True, dt=0.1)
    meas_pen = mhe.L1Penalty() if l1_on == "measurement" else mhe.L2Penalty()
    reg_pen = mhe.L1Penalty() if l1_on == "input" else mhe.L2Penalty()
    builder = mhe.ObjectiveBuilder()
    builder.add(mhe.MeasurementTerm(meas_pen, mhe.NoiseWeight(dim=1, cov=0.05)))
    builder.add(mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=1, cov=0.01)))
    builder.add(mhe.InputFirstDiffReg(target_idx=[0], lambda_u=3.0, penalty=reg_pen))
    # Steady-state arrival (x_bar = 0) behaves identically in run_solver and
    # run_c_solver; a fixed P_arrival does not (Python centres it on the warm start).
    builder.add(mhe.SteadyStateArrivalCost())
    solver = mhe.build_mhe_solver(
        system, N, builder, dt=0.1, already_discrete=True, hpipm_mode="ROBUST",
    )
    return solver


def _data(n_steps):
    rng = np.random.default_rng(1)
    u_true = np.where(np.arange(n_steps) < n_steps // 2, 0.0, 1.0)
    x = np.zeros(n_steps)
    for k in range(1, n_steps):
        x[k] = 0.9 * x[k - 1] + 0.2 * u_true[k - 1]
    y = (x + 0.05 * rng.standard_normal(n_steps)).reshape(1, -1)
    y[0, n_steps // 3] += 1.0  # outlier
    return y, np.zeros((1, n_steps))


def _reference_window0(solver, y):
    """Re-solve window 0 from the exported OCP data with SciPy (independent of HPIPM).

    Variables ``z = [x_0..x_N, u_0..u_{N-1}, s_l, s_u]``; cost
    ``0.5 z'Hz + g'z + c`` with acados' ``cost_scaling`` per stage, dynamics and
    soft rows ``C x + D u - ref = s_u - s_l`` as equalities, slacks >= 0.
    """
    ocp = solver.acados_ocp
    A, B = solver._A_aug, solver._B_aug
    nx, nu = B.shape
    scale = np.asarray(ocp.solver_options.cost_scaling, dtype=float)
    Cg, Dg, zl = ocp.constraints.C, ocp.constraints.D, ocp.cost.zl
    ng = Cg.shape[0]
    full = mhe.builder.solver._precompute_yrefs(
        solver._builder, y, np.zeros((1, y.shape[1])), solver._nx_base,
        solver._nu, solver._nw, y.shape[1],
    )
    mask = solver._l1_mask
    yref, gref = full[:, ~mask], full[:, mask]

    ix = lambda j: slice(j * nx, (j + 1) * nx)
    iu = lambda j: slice((N + 1) * nx + j * nu, (N + 1) * nx + (j + 1) * nu)
    s0 = (N + 1) * nx + N * nu
    isl = lambda j: slice(s0 + j * ng, s0 + (j + 1) * ng)
    isu = lambda j: slice(s0 + (N + j) * ng, s0 + (N + j + 1) * ng)
    n_z = s0 + 2 * N * ng

    H = np.zeros((n_z, n_z)); g = np.zeros(n_z); c = 0.0
    for j in range(N):
        if j == 0:
            Vx, Vu, W = ocp.cost.Vx_0, ocp.cost.Vu_0, ocp.cost.W_0
            ref = np.concatenate([yref[0], np.zeros(Vx.shape[0] - yref.shape[1])])
        else:
            Vx, Vu, W = ocp.cost.Vx, ocp.cost.Vu, ocp.cost.W
            ref = yref[j]
        M = np.zeros((Vx.shape[0], n_z)); M[:, ix(j)] = Vx; M[:, iu(j)] = Vu
        H += scale[j] * M.T @ W @ M
        g += -scale[j] * M.T @ W @ ref
        c += 0.5 * scale[j] * ref @ W @ ref
        g[isl(j)] += scale[j] * zl
        g[isu(j)] += scale[j] * zl

    rows, rhs = [], []
    for j in range(N):
        R = np.zeros((nx, n_z)); R[:, ix(j + 1)] = np.eye(nx); R[:, ix(j)] = -A; R[:, iu(j)] = -B
        rows.append(R); rhs.append(np.zeros(nx))
        G = np.zeros((ng, n_z)); G[:, ix(j)] = Cg; G[:, iu(j)] = Dg
        G[:, isu(j)] = -np.eye(ng); G[:, isl(j)] = np.eye(ng)
        rows.append(G); rhs.append(gref[j])
    Aeq, beq = np.vstack(rows), np.concatenate(rhs)

    lb = np.r_[np.full(s0, -np.inf), np.zeros(2 * N * ng)]
    res = minimize(
        lambda z: 0.5 * z @ H @ z + g @ z + c, np.zeros(n_z),
        jac=lambda z: H @ z + g, hess=lambda z: H,
        method="trust-constr",
        bounds=Bounds(lb, np.full(n_z, np.inf)),
        constraints=[LinearConstraint(Aeq, beq, beq)],
        options={"gtol": 1e-12, "xtol": 1e-14, "maxiter": 20000},
    )
    assert res.status in (1, 2), res.message
    X = res.x[: (N + 1) * nx].reshape(N + 1, nx)
    U = res.x[(N + 1) * nx : s0].reshape(N, nu)
    return X, U, res.fun


@pytest.mark.parametrize("l1_on", ["input", "measurement"])
def test_exact_l1_matches_reference(l1_on):
    solver = _tiny_problem(l1_on)
    assert solver._n_l1 == 1
    assert solver._cost_mode == "ls_l1"
    # Vector-only QP assembly stays on; the C driver never reuses the LHS.
    assert solver._lti_linear_ls_fast

    y, u = _data(N + 1)
    sol = {}

    def capture(ctx):
        # Post-steps run before the warm-start shift.
        sol["X"] = np.array([solver.get(j, "x") for j in range(N + 1)])
        sol["U"] = np.array([solver.get(j, "u") for j in range(N)])
        sol["f"] = solver.get_cost()

    mhe.run_solver(solver, y, u, post_steps=[capture], stop_at_idx=0, require_success=True)
    X_ref, U_ref, f_ref = _reference_window0(solver, y)
    np.testing.assert_allclose(sol["X"], X_ref, atol=1e-4)
    np.testing.assert_allclose(sol["U"], U_ref, atol=1e-4)
    np.testing.assert_allclose(sol["f"], f_ref, rtol=1e-5, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("l1_on", ["input", "measurement"])
def test_exact_l1_c_matches_python(l1_on):
    solver = _tiny_problem(l1_on)
    y, u = _data(40)
    u_py, x_py = mhe.run_solver(solver, y, u)
    u_c, x_c = mhe.run_c_solver(solver, y, u, rebuild=True)
    assert np.isfinite(x_c).all() and np.isfinite(x_py).all()
    np.testing.assert_allclose(x_c, x_py, atol=1e-6)
    np.testing.assert_allclose(u_c, u_py, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("l1_on", ["input", "measurement"])
def test_exact_l1_vector_only_matches_full_c(l1_on):
    """Skipping constant Jacobians/Hessians must not change the L1 solution."""
    solver = _tiny_problem(l1_on)
    y, u = _data(40)
    u_full, x_full = mhe.run_c_solver(solver, y, u, rebuild=True, lti_linear_ls_fast=False)
    u_fast, x_fast = mhe.run_c_solver(solver, y, u, lti_linear_ls_fast=True)
    np.testing.assert_allclose(x_fast, x_full, atol=1e-10)
    np.testing.assert_allclose(u_fast, u_full, atol=1e-10)


def test_exact_l1_measurement_rejects_outlier_with_lag():
    """L1 on the measurement bounds an outlier's influence once the output stage
    has look-ahead.  At the window end (stage N-1) the newest sample has no
    redundancy, so neither penalty can tell an outlier from a real change."""
    n, k_out, stage = 60, 20, 5
    rng = np.random.default_rng(1)
    u_true = np.where(np.arange(n) < 30, 0.0, 1.0)
    x = np.zeros(n)
    for k in range(1, n):
        x[k] = 0.9 * x[k - 1] + 0.2 * u_true[k - 1]
    y = (x + 0.05 * rng.standard_normal(n)).reshape(1, -1)
    y[0, k_out] += 1.0
    err = {}
    for pen in ("l1", "l2"):
        system = mhe.SystemModel.from_matrices(
            np.array([[0.9]]), np.array([[0.2]]), np.eye(1), np.zeros((1, 1)),
            is_discrete=True, dt=0.1,
        )
        builder = mhe.ObjectiveBuilder()
        builder.add(mhe.MeasurementTerm(
            mhe.L1Penalty() if pen == "l1" else mhe.L2Penalty(),
            mhe.NoiseWeight(dim=1, cov=0.05**2),
        ))
        builder.add(mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=1, cov=1e-4)))
        builder.add(mhe.InputFirstDiffReg(target_idx=[0], lambda_u=10.0))
        builder.add(mhe.SteadyStateArrivalCost())
        solver = mhe.build_mhe_solver(system, 10, builder, dt=0.1, already_discrete=True)
        _, x_hat = mhe.run_solver(solver, y, np.zeros((1, n)), output_stage=stage)
        assert np.isfinite(x_hat).all()
        err[pen] = abs(x_hat[0, k_out - stage] - x[k_out])
        # Solvers share the ``openmhe_mhe`` library name; free this one before
        # building a differently shaped problem.
        del solver
        gc.collect()
    assert err["l1"] < 0.75 * err["l2"]
