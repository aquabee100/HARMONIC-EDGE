"""
cell_complex.py
===============

Operational cell-complex model of a cooperative-offloading IIoT cell.

We build the boundary (incidence) operators of a 2-dimensional cell complex

        X = (V, E, F)

where

    V : IIoT gateways / edge servers                       (0-cells)
    E : directed cooperative offloading links              (1-cells)
    F : operational multi-stage workflows / server         (2-cells)
        coalitions (each face is a *real* closed workflow
        loop involving >= 3 components)

and the two boundary maps

    B1  in  R^{|V| x |E|}    node-edge   incidence
    B2  in  R^{|E| x |F|}    edge-face   incidence.

The single non-negotiable algebraic law of a chain complex is

        B1 @ B2 = 0          (boundary of a boundary is empty).

This holds automatically here because every face is stored as a *closed*
oriented edge loop, so its boundary has zero net divergence at every node.
`CellComplex.check_chain_complex` verifies it numerically.

No automatic triangle filling is ever performed. A face only exists if the
caller supplies an explicit workflow loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np





@dataclass
class CellComplex:
    """A 2-dimensional cell complex with signed boundary operators.

    Parameters
    ----------
    n_nodes:
        Number of 0-cells (gateways + edge servers).
    edges:
        Sequence of directed edges ``(i, j)`` meaning the oriented link
        ``i -> j``. Edge index = position in this list.
    faces:
        Sequence of faces. Each face is an *ordered, closed* sequence of node
        ids ``(v0, v1, ..., v_{k-1})`` describing a workflow loop
        ``v0 -> v1 -> ... -> v_{k-1} -> v0``. The face is required to have at
        least three nodes (a genuine higher-order interaction).
    """

    n_nodes: int
    edges: list[tuple[int, int]]
    faces: list[tuple[int, ...]] = field(default_factory=list)


    B1: np.ndarray = field(init=False, repr=False)
    B2: np.ndarray = field(init=False, repr=False)
    _edge_index: dict[tuple[int, int], int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.edges = [tuple(e) for e in self.edges]
        self.faces = [tuple(f) for f in self.faces]
        self._edge_index = {e: k for k, e in enumerate(self.edges)}
        if len(self._edge_index) != len(self.edges):
            raise ValueError("Duplicate directed edge supplied.")
        self.B1 = self._build_B1()
        self.B2 = self._build_B2()




    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_faces(self) -> int:
        return len(self.faces)




    def _build_B1(self) -> np.ndarray:
        """Node-edge incidence. Column of edge (i->j): -1 at i, +1 at j."""
        B1 = np.zeros((self.n_nodes, self.n_edges))
        for k, (i, j) in enumerate(self.edges):
            if not (0 <= i < self.n_nodes and 0 <= j < self.n_nodes):
                raise ValueError(f"Edge {k}={i, j} references an unknown node.")
            if i == j:
                raise ValueError(f"Self-loop edge {k}={i, j} is not allowed.")
            B1[i, k] = -1.0
            B1[j, k] = +1.0
        return B1

    def _oriented_edge(self, u: int, v: int) -> tuple[int, int]:
        """Return (edge_index, sign) for the link between u and v.

        sign = +1 if the stored edge is u->v, -1 if it is v->u.
        Raises if neither orientation exists.
        """
        if (u, v) in self._edge_index:
            return self._edge_index[(u, v)], +1
        if (v, u) in self._edge_index:
            return self._edge_index[(v, u)], -1
        raise ValueError(
            f"Workflow loop uses link {u}-{v}, but no such edge exists."
        )

    def _build_B2(self) -> np.ndarray:
        """Edge-face incidence from closed oriented workflow loops."""
        B2 = np.zeros((self.n_edges, self.n_faces))
        for fidx, loop in enumerate(self.faces):
            if len(loop) < 3:
                raise ValueError(
                    f"Face {fidx}={loop} has < 3 nodes; a face must be a real "
                    "workflow of at least three components."
                )
            k = len(loop)
            for a in range(k):
                u = loop[a]
                v = loop[(a + 1) % k]
                eidx, sign = self._oriented_edge(u, v)
                B2[eidx, fidx] += sign
        return B2




    def check_chain_complex(self, tol: float = 1e-10) -> float:
        """Return ||B1 @ B2||_inf; should be ~0 for a valid complex."""
        if self.n_faces == 0:
            return 0.0
        residual = float(np.max(np.abs(self.B1 @ self.B2)))
        if residual > tol:
            raise AssertionError(
                f"B1 @ B2 != 0 (residual={residual:.2e}); a face is not a "
                "closed loop. This breaks the chain complex."
            )
        return residual




    def edge_id(self, i: int, j: int) -> int:
        return self._edge_index[(i, j)]

    def summary(self) -> str:
        return (
            f"CellComplex(|V|={self.n_nodes}, |E|={self.n_edges}, "
            f"|F|={self.n_faces})"
        )





def complex_from_graph(
    n_nodes: int,
    edges: Iterable[tuple[int, int]],
    workflow_loops: Iterable[Sequence[int]] | None = None,
) -> CellComplex:
    """Thin wrapper that validates and constructs a :class:`CellComplex`."""
    faces = [tuple(w) for w in (workflow_loops or [])]
    cx = CellComplex(n_nodes=n_nodes, edges=list(edges), faces=faces)
    cx.check_chain_complex()
    return cx


def ring_complex(n: int, n_faces: int = 0, seed: int | None = None) -> CellComplex:
    """A directed ring of ``n`` nodes 0->1->...->(n-1)->0.

    With ``n_faces == 0`` the ring has first Betti number 1 (one big hole).
    Filling the single ring face (``n_faces=1``) removes that hole
    (beta_1 -> 0), which is handy for the collapse experiments.
    """
    edges = [(i, (i + 1) % n) for i in range(n)]
    faces: list[tuple[int, ...]] = []
    if n_faces >= 1:
        faces.append(tuple(range(n)))
    return complex_from_graph(n, edges, faces)


def grid_2d_complex(
    rows: int,
    cols: int,
    fill_fraction: float = 0.0,
    seed: int | None = None,
) -> CellComplex:
    """A 2-D lattice of edge servers with optional workflow faces on cells.

    Nodes are laid out on a ``rows x cols`` grid. Horizontal edges point
    right, vertical edges point down. Each unit square can be turned into a
    workflow face (a 4-node loop). ``fill_fraction`` controls how many unit
    squares become faces, which directly controls beta_1.
    """
    rng = np.random.default_rng(seed)

    def nid(r: int, c: int) -> int:
        return r * cols + c

    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((nid(r, c), nid(r, c + 1)))
            if r + 1 < rows:
                edges.append((nid(r, c), nid(r + 1, c)))

    faces: list[tuple[int, ...]] = []
    cells = [(r, c) for r in range(rows - 1) for c in range(cols - 1)]
    n_fill = int(round(fill_fraction * len(cells)))
    if n_fill > 0:
        chosen = rng.choice(len(cells), size=n_fill, replace=False)
        for idx in chosen:
            r, c = cells[idx]

            loop = (nid(r, c), nid(r, c + 1), nid(r + 1, c + 1), nid(r + 1, c))
            faces.append(loop)

    return complex_from_graph(rows * cols, edges, faces)
