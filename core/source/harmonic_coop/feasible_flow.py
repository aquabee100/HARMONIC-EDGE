"""
feasible_flow.py
================

Construction of a *particular* feasible cooperative-offloading flow.

The cooperative-offloading requirements are

    B1 x = b      net server workload balance
                  (b_i > 0 : server i imports work; b_i < 0 : exports work)

    B2^T x = c    higher-order workflow circulation required by the faces.

Given any particular flow ``x_p`` obeying both, the fundamental
parameterisation theorem (see ``harmonic_solver``) says every feasible flow is

    x = x_p + H alpha ,   alpha in R^{beta_1} ,

with ``H`` the harmonic basis. This module produces ``x_p``.

Consistency conditions
----------------------

* ``B1 x = b`` is solvable iff ``b`` is orthogonal to the left null space of
  ``B1``. For a connected complex that means ``sum(b) == 0`` (per connected
  component): total imported work = total exported work.
* ``B2^T x = c`` is solvable iff ``c`` lies in the row space of ``B2``.

We compute the *minimum-norm* least-squares solution of the stacked system
``A x = r`` with ``A = [B1; B2^T]`` and ``r = [b; c]``. The minimum-norm
solution lies in ``row(A) = im(A^T)``, which is exactly the orthogonal
complement of ``ker(A) = ker(L1)``. Hence the returned ``x_p`` has **zero
harmonic component**, so the harmonic correction ``H alpha`` is the entire
harmonic part of the final flow -- a clean separation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell_complex import CellComplex


@dataclass
class FeasibilityReport:
    consistent: bool
    balance_residual: float
    circulation_residual: float
    harmonic_leak: float


def stacked_constraint(cx: CellComplex) -> np.ndarray:
    """Return A = [B1; B2^T]  (shape (|V|+|F|) x |E|)."""
    if cx.n_faces == 0:
        return cx.B1.copy()
    return np.vstack([cx.B1, cx.B2.T])




@dataclass(frozen=True)
class ParticularFlowOperator:
    """Reusable minimum-norm solver for a fixed cell complex.

    The stacked constraint matrix depends only on topology.  Computing its
    Moore--Penrose inverse once avoids repeated SVD/least-squares factorizations
    during online placement trials while producing the same minimum-norm flow.
    """

    A_pinv: np.ndarray
    n_nodes: int
    n_faces: int
    n_edges: int

    @classmethod
    def from_complex(cls, cx: CellComplex, rcond: float = 1e-12) -> "ParticularFlowOperator":
        A = stacked_constraint(cx)
        return cls(
            A_pinv=np.linalg.pinv(A, rcond=rcond),
            n_nodes=cx.n_nodes,
            n_faces=cx.n_faces,
            n_edges=cx.n_edges,
        )

    def solve(self, b: np.ndarray, c: np.ndarray | None = None) -> np.ndarray:
        b = np.asarray(b, dtype=float).reshape(-1)
        if b.size != self.n_nodes:
            raise ValueError("b must have length |V|.")
        if self.n_faces:
            cc = np.zeros(self.n_faces) if c is None else np.asarray(c, dtype=float).reshape(-1)
            if cc.size != self.n_faces:
                raise ValueError("c must have length |F|.")
            r = np.concatenate([b, cc])
        else:
            r = b
        return self.A_pinv @ r

    def solve_many(self, bs: np.ndarray, cs: np.ndarray | None = None) -> np.ndarray:
        bs = np.asarray(bs, dtype=float)
        if bs.ndim != 2 or bs.shape[1] != self.n_nodes:
            raise ValueError("bs must have shape (K, |V|)")
        if self.n_faces:
            if cs is None:
                cs = np.zeros((bs.shape[0], self.n_faces))
            cs = np.asarray(cs, dtype=float)
            if cs.shape != (bs.shape[0], self.n_faces):
                raise ValueError("cs must have shape (K, |F|)")
            R = np.hstack([bs, cs])
        else:
            R = bs
        return R @ self.A_pinv.T


def particular_flow(
    cx: CellComplex,
    b: np.ndarray,
    c: np.ndarray | None = None,
) -> np.ndarray:
    """Minimum-norm flow with ``B1 x = b`` and ``B2^T x = c``.

    Parameters
    ----------
    cx:
        The cell complex.
    b:
        Desired net node divergence, shape ``(|V|,)``.
    c:
        Desired workflow circulation, shape ``(|F|,)``. If ``None`` and the
        complex has faces, zero circulation is used.
    """
    b = np.asarray(b, dtype=float).reshape(-1)
    if b.shape[0] != cx.n_nodes:
        raise ValueError("b must have length |V|.")

    if cx.n_faces == 0:
        A = cx.B1
        r = b
    else:
        if c is None:
            c = np.zeros(cx.n_faces)
        c = np.asarray(c, dtype=float).reshape(-1)
        if c.shape[0] != cx.n_faces:
            raise ValueError("c must have length |F|.")
        A = np.vstack([cx.B1, cx.B2.T])
        r = np.concatenate([b, c])


    x_p, *_ = np.linalg.lstsq(A, r, rcond=None)
    return x_p


def demand_vector_from_imbalance(
    cx: CellComplex,
    supply: dict[int, float],
) -> np.ndarray:
    """Build a balanced divergence vector ``b`` from a supply/demand dict.

    ``supply[node] = +w`` means the node needs to *import* ``w`` units of work;
    negative means it exports. The vector is automatically balanced by
    subtracting the mean so that ``sum(b) == 0`` and the system is consistent.
    """
    b = np.zeros(cx.n_nodes)
    for node, w in supply.items():
        b[node] += w
    b -= b.mean()
    return b


def feasibility_report(
    cx: CellComplex,
    x_p: np.ndarray,
    b: np.ndarray,
    c: np.ndarray | None,
    H: np.ndarray | None = None,
) -> FeasibilityReport:
    """Diagnostics for a candidate particular flow."""
    b = np.asarray(b, dtype=float).reshape(-1)
    bal = float(np.linalg.norm(cx.B1 @ x_p - b))
    if cx.n_faces > 0:
        cc = np.zeros(cx.n_faces) if c is None else np.asarray(c, float).reshape(-1)
        circ = float(np.linalg.norm(cx.B2.T @ x_p - cc))
    else:
        circ = 0.0
    leak = 0.0
    if H is not None and H.shape[1] > 0:
        leak = float(np.linalg.norm(H.T @ x_p))
    consistent = bal < 1e-8 and circ < 1e-8
    return FeasibilityReport(
        consistent=consistent,
        balance_residual=bal,
        circulation_residual=circ,
        harmonic_leak=leak,
    )
