"""Hard box constraints on plant states and inputs for the MHE OCP."""

from __future__ import annotations

from typing import Iterable, Mapping

# Acados requires finite box bounds; used when a side is left unbounded.
UNBOUNDED = 1e8


def _as_index_list(indices: Iterable[int]) -> list[int]:
    idx = [int(i) for i in indices]
    if len(idx) != len(set(idx)):
        raise ValueError(f"Duplicate indices in bounds: {idx}")
    return idx


def _expand_side(
    name: str,
    indices: list[int],
    value: float | Iterable[float] | None,
) -> list[float | None]:
    if value is None:
        return [None] * len(indices)
    if isinstance(value, (int, float)):
        return [float(value)] * len(indices)
    arr = [None if v is None else float(v) for v in value]
    if len(arr) != len(indices):
        raise ValueError(
            f"{name} length {len(arr)} must match indices length {len(indices)}."
        )
    return arr


def _finite_bound(lo: float | None, hi: float | None) -> tuple[float, float]:
    lower = -UNBOUNDED if lo is None else float(lo)
    upper = UNBOUNDED if hi is None else float(hi)
    if lower > upper:
        raise ValueError(f"Bound lower {lower} exceeds upper {upper}.")
    return lower, upper


class HardBounds:
    """Hard box constraints on plant states and/or plant inputs.

    Pass via ``ObjectiveBuilder.add``. Plant-index ``set_u_bounds`` applies to
    free/controlled Acados inputs as ``lbu``/``ubu``, or to RandomWalk inputs
    as ``lbx``/``ubx`` on the corresponding augmented state. ``set_x_bounds``
    constrains plant states ``0 … nx_base-1`` on every horizon stage.
    """

    def __init__(self):
        """Create empty plant-index bound maps."""
        # plant_idx -> (lower, upper); None means unbounded on that side
        self._x_bounds: dict[int, tuple[float | None, float | None]] = {}
        self._u_bounds: dict[int, tuple[float | None, float | None]] = {}

    @property
    def x_bounds(self) -> Mapping[int, tuple[float | None, float | None]]:
        """Plant state index → ``(lower, upper)`` (``None`` = unbounded side)."""
        return self._x_bounds

    @property
    def u_bounds(self) -> Mapping[int, tuple[float | None, float | None]]:
        """Plant input index → ``(lower, upper)`` (``None`` = unbounded side)."""
        return self._u_bounds

    def set_x_bounds(
        self,
        indices: Iterable[int],
        lower: float | Iterable[float] | None = None,
        upper: float | Iterable[float] | None = None,
    ) -> None:
        """Set box bounds on plant state indices ``0 … nx_base-1``."""
        self._set_bounds(self._x_bounds, indices, lower, upper, kind="state")

    def set_u_bounds(
        self,
        indices: Iterable[int],
        lower: float | Iterable[float] | None = None,
        upper: float | Iterable[float] | None = None,
    ) -> None:
        """Set box bounds on plant input indices ``0 … nu-1``."""
        self._set_bounds(self._u_bounds, indices, lower, upper, kind="input")

    def _set_bounds(
        self,
        store: dict[int, tuple[float | None, float | None]],
        indices: Iterable[int],
        lower: float | Iterable[float] | None,
        upper: float | Iterable[float] | None,
        *,
        kind: str,
    ) -> None:
        idx = _as_index_list(indices)
        if not idx:
            raise ValueError(f"{kind} bound indices must be non-empty.")
        if lower is None and upper is None:
            raise ValueError(f"{kind} bounds require at least one of lower, upper.")
        los = _expand_side("lower", idx, lower)
        his = _expand_side("upper", idx, upper)
        for i, lo, hi in zip(idx, los, his):
            if i < 0:
                raise ValueError(f"Negative {kind} index {i}.")
            if lo is None and hi is None:
                raise ValueError(
                    f"{kind} index {i}: both lower and upper are None."
                )
            # Validate finite ordering without storing the ±UNBOUNDED fill yet
            _finite_bound(lo, hi)
            if i in store:
                raise ValueError(f"Duplicate {kind} bound for index {i}.")
            store[i] = (lo, hi)

    def resolved_x(self) -> dict[int, tuple[float, float]]:
        """Plant state bounds with ``None`` sides filled by :data:`UNBOUNDED`."""
        return {i: _finite_bound(lo, hi) for i, (lo, hi) in self._x_bounds.items()}

    def resolved_u(self) -> dict[int, tuple[float, float]]:
        """Plant input bounds with ``None`` sides filled by :data:`UNBOUNDED`."""
        return {i: _finite_bound(lo, hi) for i, (lo, hi) in self._u_bounds.items()}
