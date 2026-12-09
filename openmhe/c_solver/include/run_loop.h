#ifndef OPENMHE_RUN_LOOP_H_
#define OPENMHE_RUN_LOOP_H_

#include "acados_solver_openmhe_mhe.h"
#include "filter_arrival.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPENMHE_MAX_U_EXTRACT 16
#define OPENMHE_MAX_PIN 8
#define OPENMHE_MAX_NU_PHY 16

/** One row of ``u_hat`` filled from the NLP solution at a stage. */
typedef struct {
    int out_ui;
    int from_u; /* 1: u_full[src_idx]; 0: x_end[src_idx] */
    int src_idx;
} openmhe_u_extract_t;

/** Runtime layout (must match the generated Acados problem). */
typedef struct {
    int n_steps;
    int N;
    int nx;       /* augmented state dimension (must match OPENMHE_MHE_NX) */
    int nx_base;
    int nu;
    int nu_ocp;   /* Acados control dimension (must match OPENMHE_MHE_NU) */
    int nu_ctrl;
    int ny_stage;
    int ny0;
    int n_arrival; /* plant arrival residual rows (<= nx_base) */
    int has_arrival;
    int arrival_off;     /* row offset of arrival block inside stage-0 ``yref`` */
    int dynamic_arrival; /* 1 when stage-0 ``W`` changes each window (EKF/UKF) */
    int n_pin; /* length of idxbu / per-stage lbu,ubu (KnownInput + hard u) */
    int n_u_extract;
    int n_rw;
    int n_fd;
    int n_sd;
    int n_unmeasured;
    /** Enable LTI vector-only solves after window 0 (see ``lti_fast.h``). */
    int lti_linear_ls_fast;
    /** 1 when the problem was built with all-L2 ``LINEAR_LS`` penalties. */
    int linear_ls;
    /** Horizon stage written to ``x_hat`` / ``u_hat`` (default ``N - 1`` when < 0). */
    int output_stage;
    /** Exact-L1 slack rows per stage (soft general constraints ``lg = ug = ref``). */
    int n_l1;
} openmhe_run_config_t;

/**
 * Plant-side Kalman filter matrices and stage-0 weight template for in-C arrival cost.
 *
 * Passed from ``c_runner.run_c_solver`` when ``solver._filter_kind`` is ``"ekf"``
 * or ``"ukf"``.  ``NULL`` disables the live filter.
 *
 * ``y_meas`` (separate argument to ``openmhe_mhe_run_sliding``) must be
 * ``(n_steps, ny)`` row-major raw measurements for ``openmhe_filter_assimilate``.
 */
typedef struct {
    openmhe_filter_kind_t kind;
    int nx_base;
    int ny;
    int nu;
    int n_arrival;
    int arrival_w_off;
    const double *A;
    const double *B;
    const double *C;
    const double *D;
    const double *Q;
    const double *R;
    /** Fixed stage-0 weight from codegen; arrival block overwritten each window. */
    const double *W0_template;
    /** UKF tuning (ignored for EKF).  Defaults match ``UKFArrivalCost`` in Python. */
    double alpha;
    double beta;
    double kappa;
} openmhe_arrival_filter_setup_t;

/** Allocate and set up the Acados NLP solver inside ``capsule``. */
int openmhe_mhe_init_solver(openmhe_mhe_solver_capsule *capsule);

/** Tear down the Acados NLP solver; safe if init was not called or failed. */
int openmhe_mhe_free_solver(openmhe_mhe_solver_capsule *capsule);

/**
 * Sliding-window MHE driver (C counterpart of ``run_solver``).
 *
 * Requires a prior successful call to ``openmhe_mhe_init_solver``.
 *
 * ``yrefs``: ``(n_steps, ny_stage)`` row-major; the driver advances a pointer
 * by ``ny_stage`` each window (no per-window copy of the full table).
 * ``x_bar_pre``: ``(n_est, nx_base)`` row-major arrival mean, or NULL.
 * ``W0_stage_pre``: ``(n_est, ny0, ny0)`` Fortran stage-0 weights for dynamic
 * arrival, or NULL (legacy; unused when ``filter_setup`` is set).
 * ``lbu_vals`` / ``ubu_vals``: ``(n_steps, n_pin)`` row-major merged input
 * bounds (KnownInput pins + static hard ``u`` limits), or NULL when ``n_pin``
 * is 0.  State / RandomWalk hard bounds are compile-time OCP constraints.
 * ``l1_refs``: ``(n_steps, n_l1)`` row-major references for the exact-L1
 * rows, written to ``lg`` and ``ug`` per stage, or NULL when they are all zero
 * (the build-time ``lg = ug = 0`` then stays in place).
 * ``y_meas``: ``(n_steps, ny)`` row-major raw measurements for the in-C filter,
 * or NULL when ``filter_setup`` is NULL.
 * ``filter_setup``: live EKF/UKF arrival configuration, or NULL.
 */
int openmhe_mhe_run_sliding(
    openmhe_mhe_solver_capsule *capsule,
    const openmhe_run_config_t *cfg,
    const double *yrefs,
    const double *x_bar_pre,
    const double *W0_stage_pre,
    const double *lbu_vals,
    const double *ubu_vals,
    const double *l1_refs,
    const int *controlled_idx,
    const int *u_extract,
    const int *rw_idx,
    const int *rw_col,
    const int *fd_idx,
    const int *fd_col,
    const int *sd_idx,
    const int *sd1_col,
    const int *sd2_col,
    const int *unmeasured_ui,
    const int *arrival_state_idx,
    const double *u_meas,
    const double *y_meas,
    const openmhe_arrival_filter_setup_t *filter_setup,
    double *u_hat,
    double *x_hat,
    double *u_hat_raw);

#ifdef __cplusplus
}
#endif

#endif /* OPENMHE_RUN_LOOP_H_ */
