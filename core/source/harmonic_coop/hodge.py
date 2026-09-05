"""
hodge.py
========

Hodge-theoretic machinery on the edge space of a :class:`CellComplex`.

Edge (1-)Hodge Laplacian
------------------------

        L1 = B1^T B1  +  B2 B2^T
           =   L_down  +   L_up

`L_down = B1^T B1` is the *gradient* (lower) Laplacian and
`L_up   = B2 B2^T ` is the *curl*     (upper) Laplacian.

Hodge decomposition of the edge space R^{|E|}
---------------------------------------------

        R^{|E|}  =  im(B1^T)   (+)   im(B2)   (+)   ker(L1)
                    gradient          curl          harmonic

so any edge flow x splits uniquely as

        x = B1^T p  +  B2 q  +  h ,       h in ker(L1).

Offloading meaning
------------------

    B1^T p : workload moving overloaded -> underloaded server (potential flow)
    B2 q   : legitimate circulation required by real workflow loops (curl)
    h      : global routing freedom fixed by *neither* server balances nor
             workflow constraints -> the exact space HARMONIC-COOP optimises.

Harmonic subspace
-----------------

        ker(L1) = ker(B1) ∩ ker(B2^T)
                = ker( [ B1 ; B2^T ] ) ,

because for symmetric PSD L1,  x^T L1 x = ||B1 x||^2 + ||B2^T x||^2, which is
zero iff both blocks vanish. Computing the null space of the *stacked* map is
more numerically stable than eigen-decomposing L1 directly, and it is what we
do below. The number of columns of the resulting orthonormal basis H is the
first Betti number

        beta_1 = dim ker(L1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from .cell_complex import CellComplex





def lower_laplacian(cx: CellComplex) -> np.ndarray:
    """L_down = B1^T B1  (gradient / gradient-flow Laplacian)."""
    return cx.B1.T @ cx.B1


def upper_laplacian(cx: CellComplex) -> np.ndarray:
    """L_up = B2 B2^T  (curl Laplacian). Zero matrix if there are no faces."""
    if cx.n_faces == 0:
        return np.zeros((cx.n_edges, cx.n_edges))
    return cx.B2 @ cx.B2.T


def hodge_laplacian(cx: CellComplex) -> np.ndarray:
    """Edge Hodge Laplacian L1 = B1^T B1 + B2 B2^T."""
    return lower_laplacian(cx) + upper_laplacian(cx)





@dataclass
class HarmonicSpace:
    """Orthonormal basis of the harmonic subspace ker(L1).

    Attributes
    ----------
    H:
        ``|E| x beta_1`` matrix whose columns are an orthonormal basis of
        ker(L1). ``H.T @ H = I``.
    beta_1:
        First Betti number = number of independent global routing freedoms.
    """

    H: np.ndarray
    beta_1: int

    def project(self, x: np.ndarray) -> np.ndarray:
        """Orthogonal projection of an edge flow onto the harmonic subspace."""
        if self.beta_1 == 0:
            return np.zeros_like(x)
        return self.H @ (self.H.T @ x)


def harmonic_basis(cx: CellComplex, tol: float = 1e-9) -> HarmonicSpace:
    """Compute an orthonormal basis H of ker(L1) = ker([B1; B2^T]).

    Returns a :class:`HarmonicSpace`. If beta_1 == 0, ``H`` has shape
    ``(|E|, 0)``.
    """
    if cx.n_faces == 0:
        stacked = cx.B1
    else:
        stacked = np.vstack([cx.B1, cx.B2.T])
    H = null_space(stacked, rcond=tol)
    if H.size == 0:
        H = np.zeros((cx.n_edges, 0))
    return HarmonicSpace(H=H, beta_1=H.shape[1])


def betti_1(cx: CellComplex, tol: float = 1e-9) -> int:
    """First Betti number beta_1 = dim ker(L1)."""
    return harmonic_basis(cx, tol=tol).beta_1





@dataclass
class HodgeComponents:
    gradient: np.ndarray
    curl: np.ndarray
    harmonic: np.ndarray

    def recombine(self) -> np.ndarray:
        return self.gradient + self.curl + self.harmonic


def hodge_decomposition(cx: CellComplex, x: np.ndarray) -> HodgeComponents:
    """Split an edge flow ``x`` into gradient + curl + harmonic parts.

    Uses least-squares projections onto im(B1^T) and im(B2). The harmonic
    remainder is what is left. Satisfies ``recombine() == x`` to numerical
    precision.
    """
    x = np.asarray(x, dtype=float)



    p, *_ = np.linalg.lstsq(cx.B1.T, x, rcond=None)
    grad = cx.B1.T @ p


    if cx.n_faces > 0:
        q, *_ = np.linalg.lstsq(cx.B2, x, rcond=None)
        curl = cx.B2 @ q
    else:
        curl = np.zeros_like(x)

    harmonic = x - grad - curl
    return HodgeComponents(gradient=grad, curl=curl, harmonic=harmonic)
