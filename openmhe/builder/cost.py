"""Acados LINEAR_LS vs CONVEX_OVER_NONLINEAR cost assembly for MHE."""

from __future__ import annotations

import casadi as ca
import numpy as np
from acados_template import AcadosOcp

from openmhe.builder.input_regs import cost_terms
from openmhe.mhe_strategies import ObjectiveBuilder
from openmhe.mhe_strategies.arrival_cost import invert_arrival_covariance
from openmhe.mhe_strategies.penalties import BasePenalty, L2Penalty, _quadratic_form


def _term_penalty(term) -> BasePenalty:
    """Return the outer penalty for a cost term (default L2 if omitted)."""
    if not hasattr(term, "penalty"):
        return L2Penalty()
    penalty = term.penalty
    if not isinstance(penalty, BasePenalty):
        raise TypeError(
            f"Term {type(term).__name__} must use a BasePenalty, got {type(penalty)}."
        )
    return penalty


def needs_conl(builder: ObjectiveBuilder) -> bool:
    """True if any term requires CONVEX_OVER_NONLINEAR (non-L2 outer penalty)."""
    return any(
        _term_penalty(term).requires_nonlinear_cost for term in cost_terms(builder)
    )


def validate_term_penalties(builder: ObjectiveBuilder) -> None:
    """Ensure every stage-cost term uses a :class:`~openmhe.BasePenalty` instance."""
    for term in cost_terms(builder):
        _term_penalty(term)


def uses_slack(term) -> bool:
    """True if the term's rows are exact-L1 soft constraints, not stage-cost rows."""
    return bool(getattr(_term_penalty(term), "uses_slack", False))


def stage_cost_terms(builder: ObjectiveBuilder) -> list:
    """Cost terms that keep rows in the Acados stage cost (``yref`` / ``W``)."""
    return [t for t in cost_terms(builder) if not uses_slack(t)]


def slack_row_mask(builder: ObjectiveBuilder) -> np.ndarray:
    """Boolean mask over the full residual stack; True for exact-L1 slack rows."""
    return np.concatenate(
        [np.full(t.weight.dim, uses_slack(t)) for t in cost_terms(builder)]
    ).astype(bool)


def slack_weights(builder: ObjectiveBuilder) -> np.ndarray:
    """Per-row L1 weights for the slack rows (stacked in residual order)."""
    parts = [
        np.diag(np.asarray(t.weight.W, dtype=float))
        for t in cost_terms(builder)
        if uses_slack(t)
    ]
    return np.concatenate(parts) if parts else np.zeros(0)


def build_slack_l1_constraints(
    ocp: AcadosOcp, Vx_l1: np.ndarray, Vu_l1: np.ndarray, w_l1: np.ndarray
) -> None:
    """Exact L1 rows as soft general constraints ``lg <= C x + D u <= ug``.

    ``lg = ug`` holds the per-stage reference (set at runtime); both slacks
    get the linear cost ``w`` and no quadratic term, so the stage contributes
    ``w * |C x + D u - ref|``.  Acados applies general constraints on stages
    ``0 .. N-1``, matching the stage-cost rows.
    """
    n_l1 = Vx_l1.shape[0]
    ocp.constraints.C = Vx_l1
    ocp.constraints.D = Vu_l1
    ocp.constraints.lg = np.zeros(n_l1)
    ocp.constraints.ug = np.zeros(n_l1)
    ocp.constraints.idxsg = np.arange(n_l1)
    ocp.cost.zl = w_l1.copy()
    ocp.cost.zu = w_l1.copy()
    ocp.cost.Zl = np.zeros(n_l1)
    ocp.cost.Zu = np.zeros(n_l1)


def stack_weights(builder: ObjectiveBuilder, include_slack: bool = True) -> np.ndarray:
    """Block-diagonal stack of per-term inverse-covariance matrices.

    ``include_slack=False`` keeps only rows that stay in the stage cost.
    """
    terms = cost_terms(builder) if include_slack else stage_cost_terms(builder)
    blocks = [term.weight.W for term in terms]
    if not blocks:
        raise ValueError("ObjectiveBuilder must contain at least one term.")
    n = sum(b.shape[0] for b in blocks)
    W = np.zeros((n, n))
    i = 0
    for block in blocks:
        s = block.shape[0]
        W[i : i + s, i : i + s] = block
        i += s
    return W


def build_psi_expr(builder: ObjectiveBuilder, r: ca.SX) -> ca.SX:
    """Sum per-term outer penalties on residual slice ``r`` (stage-cost rows only)."""
    expr = ca.SX(0)
    row = 0
    for term in stage_cost_terms(builder):
        d = term.weight.dim
        expr += _term_penalty(term).psi_contribution(r[row : row + d], term.weight.W)
        row += d
    return expr


def cost_mode_tag(builder: ObjectiveBuilder) -> str:
    """Return ``'ls'`` or ``'conl'`` for Acados JSON naming and cost assembly."""
    return "conl" if needs_conl(builder) else "ls"


def build_linear_ls_cost(
    ocp: AcadosOcp,
    Vx: np.ndarray,
    Vu: np.ndarray,
    builder: ObjectiveBuilder,
    n_residual: int,
    nx: int,
    nx_base: int,
    P_arrival: np.ndarray | None,
    arrival_state_idx: np.ndarray | None = None,
) -> tuple[slice | None, int, np.ndarray | None]:
    """Configure LINEAR_LS path and terminal cost. Returns arrival_slice, n_residual_0, W_0."""
    from openmhe.mhe_strategies.arrival_cost import arrival_covariance_submatrix

    ocp.cost.cost_type = "LINEAR_LS"
    ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.Vx = Vx
    ocp.cost.Vu = Vu
    ocp.cost.W = stack_weights(builder, include_slack=False)
    ocp.cost.yref = np.zeros(n_residual)

    if P_arrival is not None:
        n_arrival = (
            nx_base
            if arrival_state_idx is None
            else int(np.asarray(arrival_state_idx).size)
        )
        ny0 = n_residual + n_arrival
        Vx_arrival = np.zeros((n_arrival, nx))
        if arrival_state_idx is None:
            Vx_arrival[:, :nx_base] = np.eye(nx_base)
        else:
            for i, si in enumerate(arrival_state_idx):
                Vx_arrival[i, int(si)] = 1.0
        ocp.cost.cost_type_0 = "LINEAR_LS"
        ocp.cost.Vx_0 = np.vstack([Vx, Vx_arrival])
        ocp.cost.Vu_0 = np.vstack([Vu, np.zeros((n_arrival, Vu.shape[1]))])
        W0 = np.zeros((ny0, ny0))
        W0[:n_residual, :n_residual] = ocp.cost.W
        P_arr = arrival_covariance_submatrix(P_arrival, arrival_state_idx)
        W0[n_residual:, n_residual:] = invert_arrival_covariance(P_arr)
        ocp.cost.W_0 = W0
        ocp.cost.yref_0 = np.zeros(ny0)
        arrival_slice = slice(n_residual, ny0)
        n_residual_0 = ny0
    else:
        ocp.cost.cost_type_0 = "LINEAR_LS"
        ocp.cost.Vx_0 = Vx
        ocp.cost.Vu_0 = Vu
        ocp.cost.W_0 = ocp.cost.W
        ocp.cost.yref_0 = np.zeros(n_residual)
        arrival_slice = None
        n_residual_0 = n_residual

    configure_negligible_terminal_cost(ocp, nx)
    W0 = np.array(ocp.cost.W_0, dtype=float).copy() if P_arrival is not None else None
    return arrival_slice, n_residual_0, W0


def build_conl_cost(
    ocp: AcadosOcp,
    model,
    Vx: np.ndarray,
    Vu: np.ndarray,
    builder: ObjectiveBuilder,
    n_residual: int,
    nx_base: int,
    P_arrival: np.ndarray | None,
    arrival_state_idx: np.ndarray | None = None,
) -> tuple[slice | None, int, np.ndarray | None]:
    """Configure CONVEX_OVER_NONLINEAR path and terminal cost."""
    from openmhe.mhe_strategies.arrival_cost import arrival_covariance_submatrix

    y_expr = ca.DM(Vx) @ model.x + ca.DM(Vu) @ model.u
    model.cost_y_expr = y_expr

    r = ca.SX.sym("r_mhe", n_residual)
    model.cost_r_in_psi_expr = r
    model.cost_psi_expr = build_psi_expr(builder, r)

    ocp.cost.cost_type = "CONVEX_OVER_NONLINEAR"
    ocp.cost.yref = np.zeros(n_residual)

    if P_arrival is not None:
        n_arrival = (
            nx_base
            if arrival_state_idx is None
            else int(np.asarray(arrival_state_idx).size)
        )
        ny0 = n_residual + n_arrival
        r0 = ca.SX.sym("r0_mhe", ny0)
        if arrival_state_idx is None:
            x_arrival = model.x[:nx_base]
        else:
            x_arrival = ca.vertcat(*[model.x[int(si)] for si in arrival_state_idx])
        model.cost_y_expr_0 = ca.vertcat(y_expr, x_arrival)
        model.cost_r_in_psi_expr_0 = r0
        P_arr = arrival_covariance_submatrix(P_arrival, arrival_state_idx)
        W_arr = invert_arrival_covariance(P_arr)
        psi_arr = _quadratic_form(r0[n_residual:], W_arr)
        model.cost_psi_expr_0 = build_psi_expr(builder, r0[:n_residual]) + psi_arr
        ocp.cost.cost_type_0 = "CONVEX_OVER_NONLINEAR"
        ocp.cost.yref_0 = np.zeros(ny0)
        arrival_slice = slice(n_residual, ny0)
        n_residual_0 = ny0
    else:
        model.cost_y_expr_0 = y_expr
        model.cost_r_in_psi_expr_0 = r
        model.cost_psi_expr_0 = model.cost_psi_expr
        ocp.cost.cost_type_0 = "CONVEX_OVER_NONLINEAR"
        ocp.cost.yref_0 = np.zeros(n_residual)
        arrival_slice = None
        n_residual_0 = n_residual

    configure_negligible_terminal_cost(ocp, model.x.shape[0])
    W0 = None
    if P_arrival is not None and ocp.cost.cost_type_0 == "LINEAR_LS":
        W0 = np.array(ocp.cost.W_0, dtype=float).copy()
    return arrival_slice, n_residual_0, W0


def configure_negligible_terminal_cost(ocp: AcadosOcp, nx: int) -> None:
    """Avoid pinning augmented states at the terminal node."""
    ocp.cost.cost_type_e = "LINEAR_LS"
    ocp.cost.Vx_e = np.zeros((1, nx))
    ocp.cost.W_e = np.eye(1) * 1e-12
    ocp.cost.yref_e = np.zeros(1)
