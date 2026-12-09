"""Build and run Acados sliding-window MHE solvers from :class:`~openmhe.ObjectiveBuilder`."""

import hashlib
import os
import warnings
from dataclasses import dataclass

import casadi as ca
import numpy as np
import scipy.signal as signal
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

from openmhe.frontend.system import SystemModel
from openmhe.mhe_strategies import ObjectiveBuilder
from openmhe.mhe_strategies.arrival_cost import (
    EKFArrivalCost,
    UKFArrivalCost,
    arrival_covariance_submatrix,
    invert_arrival_covariance,
    noise_covs_from_builder,
)
from openmhe.frontend.acados_runtime import acados_root, ensure_acados_environment
from openmhe.paths import get_codegen_dir, mhe_json_path
from openmhe.builder.cost import (
    build_conl_cost,
    build_linear_ls_cost,
    build_slack_l1_constraints,
    cost_mode_tag,
    needs_conl,
    slack_row_mask,
    slack_weights,
    stack_weights,
    validate_term_penalties,
)
from openmhe.builder.input_regs import (
    collect_fd_indices,
    collect_rw_indices,
    collect_sd_indices,
    collect_unknown_indices,
    cost_terms,
    merge_process_weight,
    plant_arrival_state_indices,
    sparse_process_noise_config,
    seed_reg_state_prior,
    term_kind,
    unmeasured_input_indices,
    validate_input_models,
    validate_input_partition,
)
from openmhe.mhe_strategies.constraints import HardBounds


def _apply_hard_bounds(
    ocp: AcadosOcp,
    hard_bounds: HardBounds | None,
    *,
    nx_base: int,
    nu: int,
    controlled_idx: list[int],
    col_rw: dict[int, int],
    known_inputs: list[int],
    pin_u_idx: list[int],
) -> tuple[list[int], np.ndarray, np.ndarray, list[int]]:
    """Merge KnownInput pins with HardBounds into Acados box constraints.

    Returns
    -------
    idxbu
        OCP control indices with input bounds (pins ∪ hard controlled-u).
    lbu_template, ubu_template
        Length-``nbu`` templates; pin slots are placeholders (0), hard slots
        hold static limits.
    pin_slots
        Positions inside ``idxbu`` that correspond to KnownInput pins (same
        order as ``pin_u_idx``).
    """
    x_lb: dict[int, float] = {}
    x_ub: dict[int, float] = {}
    hard_u_ocp: dict[int, tuple[float, float]] = {}

    if hard_bounds is not None:
        for xi, (lo, hi) in hard_bounds.resolved_x().items():
            if not (0 <= xi < nx_base):
                raise ValueError(
                    f"State bound index {xi} out of range [0, {nx_base - 1}]."
                )
            x_lb[xi] = lo
            x_ub[xi] = hi

        known_set = set(known_inputs)
        for ui, (lo, hi) in hard_bounds.resolved_u().items():
            if not (0 <= ui < nu):
                raise ValueError(
                    f"Input bound index {ui} out of range [0, {nu - 1}]."
                )
            if ui in known_set:
                raise ValueError(
                    f"HardBounds on input {ui} conflicts with KnownInput pin."
                )
            if ui in col_rw:
                col = col_rw[ui]
                x_lb[col] = lo
                x_ub[col] = hi
            elif ui in controlled_idx:
                hard_u_ocp[controlled_idx.index(ui)] = (lo, hi)
            else:
                raise ValueError(
                    f"Input {ui} is neither controlled nor RandomWalk; "
                    "cannot apply HardBounds."
                )

    if x_lb:
        idxbx = np.asarray(sorted(x_lb.keys()), dtype=int)
        lbx = np.asarray([x_lb[i] for i in idxbx], dtype=float)
        ubx = np.asarray([x_ub[i] for i in idxbx], dtype=float)
        ocp.constraints.idxbx = idxbx
        ocp.constraints.lbx = lbx
        ocp.constraints.ubx = ubx
        ocp.constraints.idxbx_0 = idxbx.copy()
        ocp.constraints.lbx_0 = lbx.copy()
        ocp.constraints.ubx_0 = ubx.copy()
        ocp.constraints.idxbx_e = idxbx.copy()
        ocp.constraints.lbx_e = lbx.copy()
        ocp.constraints.ubx_e = ubx.copy()

    pin_set = set(pin_u_idx)
    hard_set = set(hard_u_ocp.keys())
    idxbu = sorted(pin_set | hard_set)
    pin_slots: list[int] = []
    if not idxbu:
        empty = np.zeros(0, dtype=float)
        return [], empty, empty, []

    lbu = np.zeros(len(idxbu), dtype=float)
    ubu = np.zeros(len(idxbu), dtype=float)
    for k, ocp_ui in enumerate(idxbu):
        if ocp_ui in hard_u_ocp:
            lo, hi = hard_u_ocp[ocp_ui]
            lbu[k] = lo
            ubu[k] = hi
        if ocp_ui in pin_set:
            pin_slots.append(k)
    ocp.constraints.idxbu = np.asarray(idxbu, dtype=int)
    ocp.constraints.lbu = lbu.copy()
    ocp.constraints.ubu = ubu.copy()
    return idxbu, lbu, ubu, pin_slots


def _runtime_input_bounds(
    solver,
    u: np.ndarray | None,
    n_steps: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build ``(n_steps, nbu)`` ``lbu``/``ubu`` tables when KnownInput pins exist.

    Hard-only input bounds are baked into the OCP at build time and need no
    per-window updates. When pins are present, the full merged ``nbu`` vector
    must be rewritten each stage (pin slots = measured ``u``, hard slots =
    static template values).
    """
    pin_u_idx = getattr(solver, "_pin_u_idx", None) or []
    if not pin_u_idx or u is None:
        return None, None
    nbu = int(getattr(solver, "_nbu", 0))
    if nbu <= 0:
        return None, None
    lbu_t = np.asarray(solver._lbu_template, dtype=float).copy()
    ubu_t = np.asarray(solver._ubu_template, dtype=float).copy()
    pin_slots = list(solver._pin_slots)
    known_inputs = np.asarray(solver._known_inputs, dtype=int)
    pin_meas = u[known_inputs, :].T  # (n_steps, n_pin)
    lbu_all = np.tile(lbu_t, (n_steps, 1))
    ubu_all = np.tile(ubu_t, (n_steps, 1))
    for s, slot in enumerate(pin_slots):
        lbu_all[:, slot] = pin_meas[:, s]
        ubu_all[:, slot] = pin_meas[:, s]
    return lbu_all, ubu_all


def _c_array(name: str, data: np.ndarray) -> str:
    """Format a row-major ``double`` initializer list for exported C arrays."""
    flat = np.asarray(data, dtype=float).ravel(order="C")
    lines = [f"const double {name}[{flat.size}] = {{"]
    chunk = []
    for i, val in enumerate(flat):
        chunk.append(f"{val:.17g}")
        if len(chunk) == 4 or i == flat.size - 1:
            lines.append("    " + ", ".join(chunk) + ("," if i < flat.size - 1 else ""))
            chunk = []
    lines.append("};")
    return "\n".join(lines)


def _write_codegen_extra(
    *,
    linear_ls: bool,
    nx: int,
    nu_ocp: int,
    ny_stage: int,
    A_aug: np.ndarray,
    B_aug: np.ndarray,
    Vx: np.ndarray,
    Vu: np.ndarray,
    W: np.ndarray,
) -> None:
    """Emit constant LTI matrices to ``c_generated_code/openmhe_mhe_extra.{h,c}``.

    Written when the solver uses ``LINEAR_LS`` (all L2 penalties).  Exports the
    augmented discrete ``A``, ``B``, measurement Jacobians ``Vx``/``Vu``, and
    stage weight ``W`` for tooling and future standalone QP assembly.  The
    current fast path still uses Acados submodules; these arrays are not
    required at runtime for ``run_c_solver``.
    """
    codegen = get_codegen_dir()
    header = codegen / "openmhe_mhe_extra.h"
    source = codegen / "openmhe_mhe_extra.c"
    ls_flag = 1 if linear_ls else 0
    header.write_text(
        f"""#ifndef OPENMHE_MHE_EXTRA_H_
#define OPENMHE_MHE_EXTRA_H_

#define OPENMHE_MHE_LINEAR_LS {ls_flag}
#define OPENMHE_MHE_NY_STAGE {ny_stage}
#define OPENMHE_MHE_NU_OCP {nu_ocp}

extern const double OPENMHE_MHE_A[{nx * nx}];
extern const double OPENMHE_MHE_B[{nx * nu_ocp}];
extern const double OPENMHE_MHE_Vx[{ny_stage * nx}];
extern const double OPENMHE_MHE_Vu[{ny_stage * nu_ocp}];
extern const double OPENMHE_MHE_W[{ny_stage * ny_stage}];

#endif
""",
        encoding="utf-8",
    )
    source.write_text(
        "#include \"openmhe_mhe_extra.h\"\n\n"
        + _c_array("OPENMHE_MHE_A", A_aug)
        + "\n\n"
        + _c_array("OPENMHE_MHE_B", B_aug)
        + "\n\n"
        + _c_array("OPENMHE_MHE_Vx", Vx)
        + "\n\n"
        + _c_array("OPENMHE_MHE_Vu", Vu)
        + "\n\n"
        + _c_array("OPENMHE_MHE_W", W)
        + "\n",
        encoding="utf-8",
    )


def _configure_acados_codegen(ocp: AcadosOcp) -> None:
    """Point Acados codegen at the local install and OpenMHE output directories."""
    acados_path = acados_root()
    lib_dir = os.path.join(acados_path, "lib")
    opts = ocp.code_gen_opts
    opts.acados_lib_path = lib_dir
    opts._AcadosCodeGenOpts__acados_include_path = os.path.join(
        acados_path, "include"
    ).replace(os.sep, "/")
    opts.code_export_directory = str(get_codegen_dir()).replace(os.sep, "/")


def _u_expr(ui, controlled_idx, u_ctrl, x, col_rw):
    """CasADi expression for physical input ``ui`` (control or random-walk state)."""
    if ui in controlled_idx:
        return u_ctrl[controlled_idx.index(ui)]
    return x[col_rw[ui]]


def _build_yref_stack(builder, y_meas, u_known, nx_base, nu, nw):
    """Stack per-term measurement references for one horizon stage."""
    parts = []
    for term in builder.terms:
        kind = term_kind(term)
        if kind == "MEASUREMENT":
            parts.append(np.asarray(y_meas).ravel())
        elif kind == "PROCESS":
            parts.append(np.zeros(nw))
        elif kind == "INPUT_TRACKING":
            idx = np.asarray(term.target_idx, dtype=int)
            ref = np.zeros(len(idx))
            for i, ui in enumerate(idx):
                if getattr(term, "reference", "measured") == "measured":
                    ref[i] = u_known[ui]
                elif term.reference == "zero":
                    ref[i] = 0.0
                else:
                    ref[i] = float(term.reference)
            parts.append(ref)
        elif kind == "INPUT_REG":
            parts.append(np.zeros(len(term.target_idx)))
        elif kind in ("INPUT_RANDOM_WALK", "KNOWN_INPUT", "UNKNOWN_INPUT"):
            continue
        else:
            raise ValueError(f"Unsupported term type: {kind}")
    return np.concatenate(parts)


def _precompute_yrefs(builder, y, u, nx_base, nu, nw, n_steps):
    """Build the stacked ``yref`` vector for every time index once."""
    y_2d = y if y.ndim > 1 else y.reshape(1, -1)
    u_2d = u if u.ndim > 1 else u.reshape(1, -1)
    first = _build_yref_stack(builder, y_2d[:, 0], u_2d[:, 0], nx_base, nu, nw)
    yrefs = np.empty((n_steps, first.size))
    yrefs[0] = first
    for t_idx in range(1, n_steps):
        yrefs[t_idx] = _build_yref_stack(
            builder, y_2d[:, t_idx], u_2d[:, t_idx], nx_base, nu, nw
        )
    return yrefs


def _split_yrefs(solver, yrefs, *, drop_zero_l1: bool = True):
    """Split the full residual references into stage-cost ``yref`` rows and
    exact-L1 constraint references.

    Returns ``(yrefs_cost, l1_refs)``.  ``l1_refs`` is ``None`` without L1
    slack rows, or with ``drop_zero_l1`` when they are all zero: the C driver
    starts from a fresh capsule holding the build-time ``lg = ug = 0``.  The
    Python loop reuses one solver object, so it keeps zeros to overwrite
    references left by an earlier run.
    """
    mask = getattr(solver, "_l1_mask", None)
    if mask is None or not mask.any():
        return yrefs, None
    l1_refs = np.ascontiguousarray(yrefs[:, mask])
    yrefs_cost = np.ascontiguousarray(yrefs[:, ~mask])
    if drop_zero_l1 and not np.any(l1_refs):
        l1_refs = None
    return yrefs_cost, l1_refs


def _lti_fast_enabled(
    lti_linear_ls_fast: bool,
    linear_ls: bool,
    nlp_solver_type: str,
    *,
    stacklevel: int = 1,
) -> bool:
    """Return whether ``run_c_solver`` may use the LTI vector-only fast path.

    Requires all-L2 (``LINEAR_LS``) penalties and ``nlp_solver_type='SQP_RTI'``.
    Emits a :class:`UserWarning` and returns ``False`` when the solver type is
    not RTI, so the C driver falls back to a full Acados solve each window.
    """
    if not (lti_linear_ls_fast and linear_ls):
        return False
    if nlp_solver_type != "SQP_RTI":
        warnings.warn(
            "lti_linear_ls_fast requires nlp_solver_type='SQP_RTI' "
            f"(got {nlp_solver_type!r}); using the full acados solve instead.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return False
    return True


def _configure_nlp_solver(
    ocp: AcadosOcp,
    *,
    nlp_solver_type: str,
    nlp_solver_max_iter: int | None,
    qp_solver: str,
    N_horizon: int,
    hpipm_mode: str = "SPEED_ABS",
) -> None:
    """Apply NLP/QP options tuned for warm-started sliding-window MHE."""
    ocp.solver_options.nlp_solver_type = nlp_solver_type
    if nlp_solver_max_iter is None:
        nlp_solver_max_iter = 1 if nlp_solver_type == "SQP_RTI" else 50
    ocp.solver_options.nlp_solver_max_iter = nlp_solver_max_iter
    ocp.solver_options.qp_solver = qp_solver
    if qp_solver == "PARTIAL_CONDENSING_HPIPM":
        ocp.solver_options.hpipm_mode = hpipm_mode
        ocp.solver_options.qp_solver_cond_N = N_horizon
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.nlp_solver_warm_start_first_qp = True
    else:
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.nlp_solver_warm_start_first_qp_from_nlp = False
    ocp.solver_options.nlp_solver_tol_stat = 1e-4
    ocp.solver_options.nlp_solver_tol_eq = 1e-4
    ocp.solver_options.nlp_solver_tol_ineq = 1e-4


@dataclass
class WindowStep:
    """Context passed to each post-step callable after a window solve.

    Fields
    ------
    idx : int
        Column index into ``x_hat`` / ``u_hat`` for the current window.
    t_start : int
        Time index of the first stage in this window (``k - N``).
    k : int
        Time index one past the last stage (``k - 1`` is the last stage).
    N : int
        Horizon length.
    dt : float
        Sample period in seconds.
    nx_base : int
        Number of plant state variables (excludes augmented input states).
    nu : int
        Total number of physical inputs.
    x_hat : np.ndarray
        Full ``(nx_base, n_est)`` state estimate array, **mutable in place**.
    u_hat : np.ndarray
        Full ``(nu, n_est)`` input estimate array, **mutable in place**.
    x_full : np.ndarray
        Augmented state vector at the last horizon stage (length ``nx``).
    y : np.ndarray
        Raw measurement sequence ``(ny, n_steps)``.
    u : np.ndarray
        Raw known-input sequence ``(nu, n_steps)``.
    """

    idx: int
    t_start: int
    k: int
    N: int
    dt: float
    nx_base: int
    nu: int
    x_hat: np.ndarray
    u_hat: np.ndarray
    x_full: np.ndarray
    y: np.ndarray
    u: np.ndarray


def build_mhe_solver(
    mhe_system: SystemModel,
    N_horizon,
    builder: ObjectiveBuilder,
    dt: float = 0.001,
    P_arrival: np.ndarray | None = None,
    already_discrete: bool = False,
    input_as_state: list[int] | None = None,
    nlp_solver_type: str = "SQP_RTI",
    nlp_solver_max_iter: int | None = None,
    qp_solver: str = "PARTIAL_CONDENSING_HPIPM",
    lti_linear_ls_fast: bool = True,
    hpipm_mode: str | None = None,
    verbose: bool = False,
):
    """Build an Acados MHE solver from an objective.

    Uses ``LINEAR_LS`` when every term has :class:`~openmhe.L2Penalty`; otherwise
    ``CONVEX_OVER_NONLINEAR`` for L1, Huber, or dead-zone penalties.

    Unknown inputs can be modeled with :class:`~openmhe.InputRandomWalk` (smooth
    random walk), :class:`~openmhe.InputFirstDiffReg` / :class:`~openmhe.InputSecondDiffReg`
    (trend penalties), or :class:`~openmhe.UnknownInput` (no input penalty; free
    OCP control).

    Each column of ``B`` must be assigned exactly once via regulated terms
    (RW/FD/SD), :class:`~openmhe.KnownInput`, :class:`~openmhe.UnknownInput`, or
    :class:`~openmhe.InputTrackingTerm`.

    Arrival cost at the first stage of each window can be supplied either as a
    fixed matrix ``P_arrival`` or via ``builder.arrival_cost``
    (:class:`~openmhe.SteadyStateArrivalCost`, :class:`~openmhe.EKFArrivalCost`,
    :class:`~openmhe.UKFArrivalCost`). Pass only one of ``P_arrival`` or
    ``builder.arrival_cost``.

    Parameters
    ----------
    nlp_solver_type : str
        ``'SQP_RTI'`` (default) for real-time iteration; ``'SQP'`` for multi-iter
        debugging.  The C fast path (``lti_linear_ls_fast``) requires ``SQP_RTI``.
    lti_linear_ls_fast : bool
        When ``True`` (default) and the cost is ``LINEAR_LS``, enable the
        vector-only fast solve in :func:`~openmhe.run_c_solver` after the first
        window.  Stored on the solver as ``solver._lti_linear_ls_fast``.  Has no
        effect on :func:`~openmhe.run_solver` (Python loop always uses full
        Acados solves).
    hpipm_mode : str or None
        HPIPM mode for ``PARTIAL_CONDENSING_HPIPM``.  ``None`` picks
        ``'SPEED_ABS'`` without exact-L1 rows and ``'SPEED'`` with them: the
        slack inequalities need the interior-point residual checks that
        ``SPEED_ABS`` skips (its loose stop gave ~5e-2 state errors on the
        shaft-line bench, ``SPEED`` ~3e-3 for ~10% more time).
    verbose : bool
        If ``True``, print Acados code-generation and ``make`` output. Default
        ``False``.
    """
    arrival_cost = builder.arrival_cost
    if P_arrival is not None and arrival_cost is not None:
        raise ValueError("Pass only one of P_arrival or builder.arrival_cost.")
    if arrival_cost is not None:
        P_arrival = arrival_cost.initial_covariance(mhe_system, builder)
        if arrival_cost.is_dynamic and needs_conl(builder):
            raise ValueError(
                "Dynamic arrival costs require LINEAR_LS (all L2 penalties)."
            )
    validate_term_penalties(builder)
    ensure_acados_environment()

    A = np.asarray(mhe_system.A, dtype=float)
    B = np.asarray(mhe_system.B, dtype=float)
    C = np.asarray(mhe_system.C, dtype=float)
    D = np.asarray(mhe_system.D, dtype=float) if mhe_system.D is not None else np.zeros((C.shape[0], B.shape[1]))

    nx_base = A.shape[0]
    nu = B.shape[1]
    ny = C.shape[0]

    if already_discrete:
        A_d, B_d, C_d, D_d = A, B, C, D
    else:
        A_d, B_d, C_d, D_d, _ = signal.cont2discrete((A, B, C, D), dt=dt)

    rw_indices, rw_lambdas = collect_rw_indices(builder, input_as_state)
    fd_indices = collect_fd_indices(builder)
    sd_indices = collect_sd_indices(builder)
    validate_input_models(rw_indices, fd_indices, sd_indices)
    known_inputs = validate_input_partition(
        builder, nu, rw_indices, fd_indices, sd_indices
    )
    unknown_inputs = collect_unknown_indices(builder)

    n_rw = len(rw_indices)
    n_fd = len(fd_indices)
    n_sd = len(sd_indices)
    input_as_state = rw_indices
    controlled_idx = [i for i in range(nu) if i not in input_as_state]
    nu_ctrl = len(controlled_idx)

    col_rw = {ui: nx_base + j for j, ui in enumerate(rw_indices)}
    col_fd1 = {ui: nx_base + n_rw + j for j, ui in enumerate(fd_indices)}
    col_sd1 = {ui: nx_base + n_rw + n_fd + j for j, ui in enumerate(sd_indices)}
    col_sd2 = {
        ui: nx_base + n_rw + n_fd + n_sd + j for j, ui in enumerate(sd_indices)
    }

    nw_full = nx_base + n_rw
    process_terms = [t for t in builder.terms if term_kind(t) == "PROCESS"]
    if len(process_terms) != 1:
        raise ValueError("Objective must contain exactly one ProcessTerm.")
    G_user = getattr(process_terms[0], "G", None)
    if G_user is not None:
        # User noise-input matrix: channels [G w; RW increments].
        if G_user.shape[0] != nx_base:
            raise ValueError(
                f"ProcessTerm G has {G_user.shape[0]} rows; the plant has {nx_base} states."
            )
        nw_user = G_user.shape[1]
        W_proc = np.zeros((nw_user + n_rw, nw_user + n_rw))
        W_proc[:nw_user, :nw_user] = process_terms[0].weight.W
        G_proc = np.zeros((nx_base + n_rw, nw_user + n_rw))
        G_proc[:nx_base, :nw_user] = G_user
        for j in range(n_rw):
            W_proc[nw_user + j, nw_user + j] = rw_lambdas[j]
            G_proc[nx_base + j, nw_user + j] = 1.0
        nw = nw_user + n_rw
    elif n_rw:
        W_proc = merge_process_weight(
            process_terms[0], nx_base, rw_indices, rw_lambdas
        )
        process_terms[0].weight.W = W_proc
    elif process_terms[0].weight.dim != nx_base:
        raise ValueError(
            f"ProcessTerm weight dim {process_terms[0].weight.dim} must equal "
            f"nx={nx_base} when no InputRandomWalk terms are present."
        )
    else:
        W_proc = np.asarray(process_terms[0].weight.W, dtype=float)
    if G_user is None:
        nw, W_proc, G_proc = sparse_process_noise_config(W_proc, nx_base, n_rw)
    process_terms[0].weight.W = W_proc
    process_terms[0].weight.dim = nw
    process_terms[0]._G_proc = G_proc

    nx = nx_base + n_rw + n_fd + 2 * n_sd
    x_base = ca.SX.sym("x_base", nx_base)
    parts = [x_base]
    if n_rw:
        parts.append(ca.SX.sym("x_rw", n_rw))
    if n_fd:
        parts.append(ca.SX.sym("x_fd1", n_fd))
    if n_sd:
        parts.append(ca.SX.sym("x_sd1", n_sd))
        parts.append(ca.SX.sym("x_sd2", n_sd))
    x = ca.vertcat(*parts) if len(parts) > 1 else x_base

    nu_err = nu_ctrl + nw
    u = ca.SX.sym("u", nu_err)
    u_ctrl = u[:nu_ctrl]
    w = u[nu_ctrl:nu_err]

    dyn_base = A_d @ x_base
    for ui in controlled_idx:
        dyn_base += B_d[:, ui] * u_ctrl[controlled_idx.index(ui)]
    for ui in rw_indices:
        dyn_base += B_d[:, ui] * x[col_rw[ui]]
    G_dm = ca.DM(G_proc)
    dyn_base += G_dm[:nx_base, :] @ w

    dyn_parts = [dyn_base]
    if n_rw:
        dyn_parts.append(x[nx_base : nx_base + n_rw] + G_dm[nx_base:, :] @ w)
    if n_fd:
        fd_next = [
            _u_expr(ui, controlled_idx, u_ctrl, x, col_rw) for ui in fd_indices
        ]
        dyn_parts.append(ca.vertcat(*fd_next))
    if n_sd:
        sd_d1_next = [
            _u_expr(ui, controlled_idx, u_ctrl, x, col_rw) for ui in sd_indices
        ]
        sd_d2_next = [x[col_sd1[ui]] for ui in sd_indices]
        dyn_parts.append(ca.vertcat(*sd_d1_next, *sd_d2_next))

    disc_dyn_expr = ca.vertcat(*dyn_parts) if len(dyn_parts) > 1 else dyn_parts[0]
    A_aug = np.array(ca.DM(ca.jacobian(disc_dyn_expr, x)).full(), dtype=float)
    B_aug = np.array(ca.DM(ca.jacobian(disc_dyn_expr, u)).full(), dtype=float)

    model = AcadosModel()
    model.name = "openmhe_mhe"
    model.x = x
    model.u = u
    model.disc_dyn_expr = disc_dyn_expr

    def _residual_dim(term):
        """Row count for one term in the stacked LS / CONL residual."""
        if term_kind(term) == "PROCESS":
            return nw
        return term.weight.dim

    n_residual_full = sum(_residual_dim(t) for t in cost_terms(builder))
    Vx = np.zeros((n_residual_full, nx))
    Vu = np.zeros((n_residual_full, nu_err))
    row = 0

    for term in builder.terms:
        kind = term_kind(term)
        if kind == "MEASUREMENT":
            Vx[row : row + ny, :nx_base] = C_d
            if D_d is not None and np.any(D_d != 0):
                for ui in range(nu):
                    d_col = D_d[:, ui]
                    if not np.any(d_col != 0):
                        continue
                    if ui in controlled_idx:
                        Vu[row : row + ny, controlled_idx.index(ui)] = d_col
                    elif ui in col_rw:
                        Vx[row : row + ny, col_rw[ui]] = d_col
                    else:
                        raise ValueError(
                            f"D[:, {ui}] is nonzero but input {ui} is neither "
                            "controlled nor modeled with InputRandomWalk."
                        )
            row += ny
        elif kind == "PROCESS":
            Vu[row : row + nw, nu_ctrl : nu_ctrl + nw] = np.eye(nw)
            row += nw
        elif kind == "INPUT_TRACKING":
            idx = np.asarray(term.target_idx, dtype=int)
            for i, ui in enumerate(idx):
                if ui in input_as_state:
                    raise ValueError(
                        f"Cannot track input {ui} as measured; it is modeled as a state."
                    )
                if ui in known_inputs:
                    raise ValueError(
                        f"Cannot track input {ui}; it is declared as KnownInput."
                    )
                if ui in unknown_inputs:
                    raise ValueError(
                        f"Cannot track input {ui}; it is declared as UnknownInput."
                    )
                Vu[row + i, controlled_idx.index(ui)] = 1.0
            row += len(idx)
        elif kind == "KNOWN_INPUT":
            continue
        elif kind == "UNKNOWN_INPUT":
            continue
        elif kind == "INPUT_REG":
            trend = str(term.trend).upper()
            idx = np.asarray(term.target_idx, dtype=int)
            for ui in idx:
                if ui not in controlled_idx:
                    raise ValueError(
                        f"Input regulator on index {ui} requires a controlled input."
                    )
                ci = controlled_idx.index(ui)
                Vu[row, ci] = 1.0
                if trend in ("FIRST_DIFF", "FIRST"):
                    Vx[row, col_fd1[ui]] = -1.0
                elif trend == "SECOND_DIFF":
                    Vx[row, col_sd1[ui]] = -2.0
                    Vx[row, col_sd2[ui]] = 1.0
                else:
                    raise ValueError(f"Unsupported INPUT_REG trend: {term.trend}")
                row += 1
        elif kind == "INPUT_RANDOM_WALK":
            continue
        else:
            raise ValueError(f"Unsupported term type: {kind}")

    # Exact-L1 rows leave the stage cost and become soft general constraints.
    l1_mask = slack_row_mask(builder)
    n_l1 = int(l1_mask.sum())
    Vx_l1, Vu_l1 = Vx[l1_mask], Vu[l1_mask]
    Vx, Vu = Vx[~l1_mask], Vu[~l1_mask]
    n_residual = Vx.shape[0]
    if n_residual == 0:
        raise ValueError(
            "At least one cost term must stay in the stage cost "
            "(not every term can use exact L1Penalty)."
        )

    ocp = AcadosOcp()
    _configure_acados_codegen(ocp)
    ocp.model = model
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = N_horizon * dt
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    if hpipm_mode is None:
        hpipm_mode = "SPEED" if n_l1 else "SPEED_ABS"
    _configure_nlp_solver(
        ocp,
        nlp_solver_type=nlp_solver_type,
        nlp_solver_max_iter=nlp_solver_max_iter,
        qp_solver=qp_solver,
        N_horizon=N_horizon,
        hpipm_mode=hpipm_mode,
    )

    pin_u_idx: list[int] = []
    if known_inputs:
        pin_u_idx = [controlled_idx.index(ui) for ui in known_inputs]
        pin_u_idx = sorted(pin_u_idx)

    idxbu, lbu_template, ubu_template, pin_slots = _apply_hard_bounds(
        ocp,
        getattr(builder, "hard_bounds", None),
        nx_base=nx_base,
        nu=nu,
        controlled_idx=controlled_idx,
        col_rw=col_rw,
        known_inputs=known_inputs,
        pin_u_idx=pin_u_idx,
    )

    arrival_state_idx = (
        plant_arrival_state_indices(G_proc, nx_base) if P_arrival is not None else None
    )
    n_arrival = (
        nx_base
        if arrival_state_idx is None
        else int(arrival_state_idx.size)
    )

    use_conl = needs_conl(builder)
    if use_conl:
        arrival_slice, n_residual_0, W0_template = build_conl_cost(
            ocp,
            model,
            Vx,
            Vu,
            builder,
            n_residual,
            nx_base,
            P_arrival,
            arrival_state_idx,
        )
    else:
        arrival_slice, n_residual_0, W0_template = build_linear_ls_cost(
            ocp,
            Vx,
            Vu,
            builder,
            n_residual,
            nx,
            nx_base,
            P_arrival,
            arrival_state_idx,
        )

    if n_l1:
        build_slack_l1_constraints(ocp, Vx_l1, Vu_l1, slack_weights(builder))

    mode = cost_mode_tag(builder)
    linear_ls = mode == "ls"
    if n_l1:
        mode = f"{mode}_l1"
    if linear_ls:
        _write_codegen_extra(
            linear_ls=True,
            nx=nx,
            nu_ocp=nu_err,
            ny_stage=n_residual,
            A_aug=A_aug,
            B_aug=B_aug,
            Vx=Vx,
            Vu=Vu,
            W=stack_weights(builder, include_slack=False),
        )
    n_known = len(known_inputs)
    w_tag = hashlib.sha1(
        np.ascontiguousarray(stack_weights(builder), dtype=np.float64).tobytes()
    ).hexdigest()[:10]
    json_name = (
        f"mhe_{mode}_{nlp_solver_type.lower()}_nr{n_residual_full}_nx{nx}_nu{nu}"
        f"_nrw{n_rw}_nfd{n_fd}_nsd{n_sd}_nk{n_known}_N{N_horizon}_w{w_tag}.json"
    )
    solver = AcadosOcpSolver(ocp, json_file=mhe_json_path(json_name), verbose=verbose)
    solver._nu = nu
    solver._nu_ctrl = nu_ctrl
    solver._nx = nx
    solver._nx_base = nx_base
    solver._nw = nw
    solver._nw_full = nw_full
    solver._G_proc = G_proc
    solver._A_aug = A_aug
    solver._B_aug = B_aug
    solver._N = N_horizon
    solver._builder = builder
    solver._arrival_slice = arrival_slice
    solver._n_residual_0 = n_residual_0
    solver._l1_mask = l1_mask
    solver._n_l1 = n_l1
    solver._rw_indices = rw_indices
    solver._fd_indices = fd_indices
    solver._sd_indices = sd_indices
    solver._load_state_col = col_rw
    solver._col_fd1 = col_fd1
    solver._col_sd1 = col_sd1
    solver._col_sd2 = col_sd2
    solver._controlled_idx = controlled_idx
    solver._controlled_map = {ui: i for i, ui in enumerate(controlled_idx)}
    solver._known_inputs = known_inputs
    solver._unknown_inputs = unknown_inputs
    solver._pin_u_idx = pin_u_idx
    solver._idxbu = idxbu
    solver._nbu = len(idxbu)
    solver._lbu_template = lbu_template
    solver._ubu_template = ubu_template
    solver._pin_slots = pin_slots
    solver._cost_mode = mode
    solver._arrival_cost = arrival_cost
    solver._W0_template = W0_template
    solver._W0_template_f = (
        np.asfortranarray(W0_template, dtype=np.float64)
        if W0_template is not None
        else None
    )
    solver._arrival_state_idx = arrival_state_idx
    solver._n_arrival = n_arrival
    solver._arrival_W_slice = (
        slice(n_residual, n_residual + n_arrival) if arrival_slice is not None else None
    )
    solver._dt = dt
    solver._system = mhe_system
    solver._nlp_solver_type = nlp_solver_type
    solver._linear_ls = linear_ls
    solver._filter_kind = None
    if isinstance(arrival_cost, (EKFArrivalCost, UKFArrivalCost)):
        Q_f, R_f = noise_covs_from_builder(builder, nx_base, mhe_system.ny)
        D_f = (
            np.asarray(mhe_system.D, dtype=float)
            if mhe_system.D is not None
            else np.zeros((mhe_system.ny, mhe_system.nu))
        )
        solver._filter_kind = (
            "ekf" if isinstance(arrival_cost, EKFArrivalCost) else "ukf"
        )
        solver._filter_A = np.ascontiguousarray(mhe_system.A, dtype=np.float64)
        solver._filter_B = np.ascontiguousarray(mhe_system.B, dtype=np.float64)
        solver._filter_C = np.ascontiguousarray(mhe_system.C, dtype=np.float64)
        solver._filter_D = np.ascontiguousarray(D_f, dtype=np.float64)
        solver._filter_Q = np.ascontiguousarray(Q_f, dtype=np.float64)
        solver._filter_R = np.ascontiguousarray(R_f, dtype=np.float64)
        if isinstance(arrival_cost, UKFArrivalCost):
            solver._filter_alpha = float(arrival_cost._alpha)
            solver._filter_beta = float(arrival_cost._beta)
            solver._filter_kappa = float(arrival_cost._kappa)
    # With exact-L1 rows the C driver keeps vector-only QP assembly but does
    # not reuse the condensed LHS (the slack inequalities change it).
    solver._lti_linear_ls_fast = _lti_fast_enabled(
        lti_linear_ls_fast, linear_ls, nlp_solver_type, stacklevel=2
    )
    return solver


def _fill_arrival_inputs(
    u_arrival,
    u_hat,
    t_start,
    unmeasured,
    output_stage,
    window_idx,
    filled,
):
    """Copy causal estimates of unmeasured inputs into the arrival-filter ``u``.

    Column ``t - output_stage`` of ``u_hat`` is the estimate at time ``t``. It
    is available once that window has finished, i.e. while its index is below
    ``window_idx``. Returns the last time index considered.
    """
    t = filled + 1
    while t <= t_start:
        col = t - output_stage
        if col >= window_idx:
            break
        if col >= 0:
            for ui in unmeasured:
                value = u_hat[ui, col]
                if np.isfinite(value):
                    u_arrival[ui, t] = value
        filled = t
        t += 1
    return filled


def run_solver(solver, y, u, post_steps=None, *, output_stage=None, stop_at_idx=None, require_success=False):
    """Run sliding-window MHE over a measurement sequence.

    Each window covers time indices ``[k - N, …, k - 1]``. Returned
    ``u_hat[:, idx]`` and ``x_hat[:, idx]`` are the solution at the last
    stage of that window (time ``k - 1``), not ``k``. Align ground truth as
    ``u[:, N - 1 : N - 1 + n_est]`` (and the same for ``x``).

    Parameters
    ----------
    post_steps : list, optional
        Callables invoked once per window **after** the estimates for that
        window are written to ``u_hat`` / ``x_hat``. Each callable receives a
        :class:`WindowStep` context and may modify ``ctx.u_hat[:, ctx.idx]``
        or ``ctx.x_hat[:, ctx.idx]`` in place. The raw MHE output is always
        used for regulator-state seeding of the next window, so post-step
        corrections affect only the returned arrays and are never fed back into
        the solver. Steps are skipped on failed solves (the corresponding
        column stays ``NaN``). If a step exposes a ``reset()`` method it is
        called once before the loop starts.
    output_stage : int, optional
        Horizon stage ``j ∈ {0, …, N-1}`` whose state/control is stored in
        ``x_hat`` / ``u_hat`` for each window. Defaults to ``N - 1`` (trailing /
        causal estimate). Use ``N // 2`` for a fixed-lag interior estimate that
        uses later measurements inside the same window. Physical time index for
        column ``idx`` is ``idx + output_stage``.
    stop_at_idx : int, optional
        When set, stop after successfully solving window ``stop_at_idx``
        (inclusive). The solver object retains warm-start state and stage-0
        ``W`` from that window.
    require_success : bool
        When ``True`` with ``stop_at_idx``, raise ``RuntimeError`` if that
        window's solve fails.
    """
    n_steps = y.shape[1] if y.ndim > 1 else len(y)
    nu = solver._nu
    nx_base = solver._nx_base
    N = solver._N
    out_stage = (N - 1) if output_stage is None else int(output_stage)
    if not (0 <= out_stage < N):
        raise ValueError(f"output_stage must be in [0, {N - 1}], got {out_stage}.")
    builder = solver._builder
    load_state_col = solver._load_state_col
    controlled_idx = solver._controlled_idx
    nw = solver._nw

    n_est = n_steps - N
    if n_est <= 0:
        raise ValueError(
            f"Measurement sequence has {n_steps} samples but horizon is N={N}; "
            "need at least N+1 samples."
        )

    u_hat = np.full((nu, n_est), np.nan)
    x_hat = np.full((nx_base, n_est), np.nan)
    # Keeps raw MHE output for regulator-state seeding so that post-step
    # corrections to u_hat are never fed back into the solver.
    _u_hat_raw = np.full((nu, n_est), np.nan)
    x_prior = np.zeros(solver._nx)
    controlled_map = getattr(solver, "_controlled_map", None)
    if controlled_map is None:
        controlled_map = {ui: i for i, ui in enumerate(controlled_idx)}
    unmeasured = unmeasured_input_indices(
        builder, solver._rw_indices, solver._fd_indices, solver._sd_indices
    )

    yrefs, l1_refs = _split_yrefs(
        solver,
        _precompute_yrefs(builder, y, u, nx_base, nu, nw, n_steps),
        drop_zero_l1=False,
    )
    lbu_all, ubu_all = _runtime_input_bounds(solver, u, n_steps)

    arrival_cost = getattr(solver, "_arrival_cost", None)
    if arrival_cost is not None:
        arrival_cost.reset()
    u_arrival = None
    arrival_filled = -1
    if arrival_cost is not None and unmeasured and u is not None:
        u_arrival = np.array(u, dtype=float, copy=True)

    _post_steps = list(post_steps) if post_steps is not None else []
    for step in _post_steps:
        if callable(getattr(step, "reset", None)):
            step.reset()

    has_arrival = solver._arrival_slice is not None
    yref0 = np.zeros(solver._n_residual_0) if has_arrival else None
    arrival_slice = solver._arrival_slice
    n_residual_0 = solver._n_residual_0
    W0_template = solver._W0_template
    arrival_W_slice = solver._arrival_W_slice
    dynamic_arrival = (
        arrival_cost is not None
        and arrival_cost.is_dynamic
        and W0_template is not None
    )

    for idx, k in enumerate(range(N, n_steps)):
        t_start = k - N
        x_bar = x_prior[:nx_base]
        P_arr = None
        if arrival_cost is not None:
            u_filter = u
            if u_arrival is not None:
                arrival_filled = _fill_arrival_inputs(
                    u_arrival,
                    _u_hat_raw,
                    t_start,
                    unmeasured,
                    out_stage,
                    idx,
                    arrival_filled,
                )
                u_filter = u_arrival
            x_bar, P_arr = arrival_cost.window_prior(t_start, y, u_filter)

        u_seed = seed_reg_state_prior(
            x_prior,
            rw_col=load_state_col,
            fd_col=solver._col_fd1,
            sd1_col=solver._col_sd1,
            sd2_col=solver._col_sd2,
            rw_indices=solver._rw_indices,
            fd_indices=solver._fd_indices,
            sd_indices=solver._sd_indices,
            unknown_indices=solver._unknown_inputs,
            u_hat=_u_hat_raw,
            window_idx=idx,
            unmeasured=unmeasured,
            u=u,
            t_start=t_start,
        )
        solver.set(0, "x", x_prior)

        if idx > 0 and u_seed:
            u_guess = np.array(solver.get(0, "u")).ravel()
            for ui, val in u_seed.items():
                ci = controlled_map.get(ui)
                if ci is not None and ui in unmeasured:
                    u_guess[ci] = val
            solver.set(0, "u", u_guess)

        for j in range(N):
            t_idx = k - N + j
            yref = yrefs[t_idx]

            if lbu_all is not None and ubu_all is not None:
                solver.set(j, "lbu", lbu_all[t_idx])
                solver.set(j, "ubu", ubu_all[t_idx])
            if l1_refs is not None:
                solver.constraints_set(j, "lg", l1_refs[t_idx])
                solver.constraints_set(j, "ug", l1_refs[t_idx])

            if j == 0 and has_arrival:
                yref0[: yref.size] = yref
                if arrival_cost is not None:
                    arr_idx = solver._arrival_state_idx
                    yref0[arrival_slice] = (
                        x_bar if arr_idx is None else x_bar[arr_idx]
                    )
                else:
                    arr_idx = solver._arrival_state_idx
                    x_ref = x_prior[:nx_base]
                    yref0[arrival_slice] = x_ref if arr_idx is None else x_ref[arr_idx]
                solver.set(0, "yref", yref0)
                if dynamic_arrival:
                    W0 = W0_template.copy()
                    P_sub = arrival_covariance_submatrix(P_arr, solver._arrival_state_idx)
                    W0[arrival_W_slice, arrival_W_slice] = invert_arrival_covariance(
                        P_sub
                    )
                    solver.cost_set(0, "W", W0, api="new")
            else:
                solver.set(j, "yref", yref)

        if solver.solve() != 0:
            if require_success and stop_at_idx is not None and idx == stop_at_idx:
                raise RuntimeError(f"MHE solve failed at window_idx={idx}.")
            continue

        x_out = np.array(solver.get(out_stage, "x")).ravel()
        u_full = np.array(solver.get(out_stage, "u")).ravel()
        x_hat[:, idx] = x_out[:nx_base]
        for ui in controlled_idx:
            u_hat[ui, idx] = u_full[controlled_map[ui]]
        for ui, col in load_state_col.items():
            u_hat[ui, idx] = x_out[col]
        for ui, col in solver._col_sd1.items():
            if ui not in controlled_map:
                u_hat[ui, idx] = x_out[col]
        for ui, col in solver._col_fd1.items():
            if ui not in controlled_map and ui not in load_state_col:
                u_hat[ui, idx] = x_out[col]

        _u_hat_raw[:, idx] = u_hat[:, idx]

        if _post_steps:
            ctx = WindowStep(
                idx=idx,
                t_start=t_start,
                k=k,
                N=N,
                dt=solver._dt,
                nx_base=nx_base,
                nu=nu,
                x_hat=x_hat,
                u_hat=u_hat,
                x_full=x_out,
                y=y,
                u=u,
            )
            for step in _post_steps:
                step(ctx)

        if has_arrival:
            x_prior = np.array(solver.get(1, "x")).ravel()
        else:
            x_prior = np.array(solver.get(0, "x")).ravel()

        for j in range(N - 1):
            solver.set(j, "x", np.array(solver.get(j + 1, "x")).ravel())
            solver.set(j, "u", np.array(solver.get(j + 1, "u")).ravel())

        if stop_at_idx is not None and idx >= stop_at_idx:
            break

    return u_hat, x_hat


run_sliding_mhe = run_solver
