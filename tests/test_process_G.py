"""ProcessTerm with a user noise-input matrix ``G``."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import openmhe as mhe

A = np.array([[0.95, 0.10, 0.0], [-0.10, 0.90, 0.05], [0.0, 0.02, 0.85]])
B = np.array([[0.0, 0.1], [0.1, 0.0], [0.05, 0.05]])
C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
D = np.zeros((2, 2))
N = 8


def _data(n=50):
    rng = np.random.default_rng(3)
    u = np.vstack([np.sin(0.2 * np.arange(n)), np.zeros(n)])
    x = np.zeros(3)
    y = np.zeros((2, n))
    load = np.where(np.arange(n) > 20, 0.5, 0.0)
    for k in range(n):
        y[:, k] = C @ x + 0.01 * rng.standard_normal(2)
        x = A @ x + B @ np.array([u[0, k], load[k]]) + 0.01 * rng.standard_normal(3)
    return y, u


def _run(A_, B_, C_, process_term, y, u, arrival, P0=None):
    system = mhe.SystemModel.from_matrices(A_, B_, C_, D, is_discrete=True, dt=0.1)
    b = mhe.ObjectiveBuilder()
    b.add(mhe.MeasurementTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=2, cov=1e-4)))
    b.add(process_term)
    b.add(mhe.KnownInput([0]))
    b.add(mhe.InputRandomWalk([1], lambda_u=100.0))
    b.add(arrival(system, b, P0=P0) if arrival is mhe.EKFArrivalCost else arrival())
    solver = mhe.build_mhe_solver(system, N, b, dt=0.1, already_discrete=True)
    u_hat, x_hat = mhe.run_solver(solver, y, u)
    del solver
    gc.collect()
    return u_hat, x_hat


def test_selection_G_matches_sparse_cov():
    """G selecting states 0 and 2 == diagonal cov with a zero on state 1."""
    y, u = _data()
    cov = np.array([1e-3, 0.0, 2e-3])
    ref = _run(A, B, C, mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=3, cov=cov)),
               y, u, mhe.SteadyStateArrivalCost)
    G = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    got = _run(A, B, C, mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=2, cov=cov[[0, 2]]), G=G),
               y, u, mhe.SteadyStateArrivalCost)
    np.testing.assert_allclose(got[1], ref[1], atol=1e-8)
    np.testing.assert_allclose(got[0], ref[0], atol=1e-8)


@pytest.mark.parametrize("arrival", [mhe.SteadyStateArrivalCost, mhe.EKFArrivalCost])
def test_estimates_invariant_under_state_transform(arrival):
    """x = T z with G = T^-1: output and input estimates must not change."""
    y, u = _data()
    cov = 1e-3 * np.ones(3)
    T = np.array([[1.0, 0.3, -0.2], [0.1, 2.0, 0.4], [-0.5, 0.0, 0.7]])
    Ti = np.linalg.inv(T)
    # EKFArrivalCost's default P0 = diag(diag(Q)) is coordinate dependent, so
    # pass the same initial covariance in both coordinate systems.
    P0 = 1e-3 * np.eye(3)
    u_ref, x_ref = _run(A, B, C, mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=3, cov=cov)),
                        y, u, arrival, P0=P0)
    term = mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=3, cov=cov), G=Ti)
    u_z, z_hat = _run(Ti @ A @ T, Ti @ B, C @ T, term, y, u, arrival, P0=Ti @ P0 @ Ti.T)
    np.testing.assert_allclose(T @ z_hat, x_ref, atol=1e-6)
    np.testing.assert_allclose(u_z, u_ref, atol=1e-6)


def test_G_shape_checked():
    with pytest.raises(ValueError):
        mhe.ProcessTerm(mhe.L2Penalty(), mhe.NoiseWeight(dim=2, cov=1e-3), G=np.eye(3))
