# This file is part of tad-dftd3.
# SPDX-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Pairs
=====

How the pairs of each term of a dispersion energy are enumerated within its
cutoff (see :class:`~tad_dftd3.cutoff.Cutoff`): of the coordination number
(``cn``), the two-body term (``disp2``) and the three-body term (``disp3``).
Like s-dftd3's ``get_lattice_points``, this is built eagerly, before the
energy, since which pairs lie within a cutoff depends on the values of the
positions and the lattice; the energy is then tensor algebra over it, which
survives ``torch.compile(fullgraph=True)`` and ``vmap``.

The pairs are either dense or sparse, for all terms alike:

- :class:`DensePairs`: all pairs of atoms. For a molecule there is nothing
  to build; for a periodic cell, every periodic image within the cutoff of
  each term, from one shift table per term.
- :class:`SparsePairs`: a neighbour list per term, from one shared search,
  and for the three-body term the triangles of its list. Built with a skin,
  they are reused until :meth:`SparsePairs.stale` says otherwise.

Nothing here is specific to D3: the terms and their cutoffs are those of
every dispersion model of the D3 and D4 families.

Example
-------
>>> import torch
>>> import tad_dftd3 as d3
>>> import tad_mctc as mctc
>>> numbers = mctc.convert.symbol_to_number(["O", "H", "H"])
>>> positions = torch.tensor([
...     [+0.00000000000000, +0.00000000000000, -0.73578586109551],
...     [+1.44183152868459, +0.00000000000000, +0.36789293054775],
...     [-1.44183152868459, +0.00000000000000, +0.36789293054775],
... ], dtype=torch.double)
>>> structure = mctc.Structure(numbers=numbers, positions=positions)
>>> param = {"a1": 0.4289, "s8": 0.7875, "a2": 4.4407, "s9": 1.0}
>>> pairs = d3.pairs.SparsePairs.build(structure, d3.Cutoff())
>>> sparse = d3.dftd3(structure, param, pairs=pairs)
>>> dense = d3.dftd3(structure, param, pairs=d3.pairs.DensePairs())
>>> print(torch.allclose(sparse, dense, atol=1e-14))
True
"""

from __future__ import annotations

import contextlib
from typing import TypeAlias

import torch
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor.images import PeriodicShifts, build_periodic_shifts
from tad_mctc.neighbor.list import NeighborList, StageHook, build_neighborlists
from tad_mctc.neighbor.triples import TripleList
from tad_mctc.tree import Node, child
from tad_mctc.typing import Tensor

from .cutoff import Cutoff

__all__ = [
    "DensePairs",
    "Pairs",
    "SparsePairs",
    "TermPairs",
    "TripleList",
]


TermPairs: TypeAlias = PeriodicShifts | NeighborList | TripleList | None
"""The pairs of one term: all pairs of a molecule (``None``), the shift table
of a cell, a neighbour list or, for the three-body term, the triangles of a
list. The two- and three-body terms never build the shifts of a cell; the
coordination number defers ``None`` to tad-mctc, which does."""


def _no_stage(label: str) -> contextlib.AbstractContextManager[object]:
    """The default stage hook (see
    :class:`~tad_mctc.neighbor.list.StageHook`): runs each step of a build
    as it is."""
    del label
    return contextlib.nullcontext()


class DensePairs(Node):
    """
    All pairs of atoms of each term: for a periodic cell, every periodic
    image within the term's cutoff, from its shift table; for a molecule,
    nothing (all fields ``None``).

    A field left at ``None`` for a cell has its shifts built by the model
    on each call, eagerly (see :meth:`fill`); the two- and three-body terms
    never build them. Built with :meth:`build`, the shifts are passed in, as
    needed under ``torch.compile(fullgraph=True)``, ``vmap`` over cells, or
    ``jacrev``/``jacfwd`` with respect to the lattice.

    Parameters
    ----------
    cn, disp2, disp3 : PeriodicShifts | None, optional
        Shift table of the coordination number, the two-body and the
        three-body term, each covering (at least) its cutoff.
    """

    cn: PeriodicShifts | None = child(default=None)
    disp2: PeriodicShifts | None = child(default=None)
    disp3: PeriodicShifts | None = child(default=None)

    @classmethod
    def build(
        cls,
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        stage: StageHook = _no_stage,
    ) -> DensePairs:
        """
        The shift table of each term of `structure`, at its own cutoff: one
        per term, as s-dftd3 builds its lattice points, since the dense
        two-body term takes memory linear in the number of shifts.

        Parameters
        ----------
        structure : Structure
            A molecule (nothing is built) or a periodic cell.
        cutoff : Cutoff
            Real-space cutoffs of the terms.
        three_body : bool, optional
            Whether to build the table of the three-body term. Defaults to
            ``True``.
        stage : StageHook, optional
            Entered around the build of each table, labelled
            ``"periodic shifts (<term>)"``.

        Returns
        -------
        DensePairs
            The tables, or none for a molecule.
        """
        return cls().fill(structure, cutoff, three_body=three_body, stage=stage)

    def fill(
        self,
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        stage: StageHook = _no_stage,
    ) -> DensePairs:
        """
        These pairs, with the shift table of every term of a cell that has
        none built at its cutoff, see :meth:`build`. For a molecule, or with
        every table there, they are returned as they are, so that a call on
        pairs built beforehand builds nothing.

        Parameters
        ----------
        structure, cutoff, three_body, stage
            See :meth:`build`.

        Returns
        -------
        DensePairs
            The pairs, with a table for every term of a cell.
        """
        if structure.lattice is None:
            return self

        # `Structure` fills in a mask whenever it has a lattice.
        assert structure.periodic is not None

        def shifts(term: str, reach: float) -> PeriodicShifts:
            assert structure.lattice is not None
            assert structure.periodic is not None
            with stage(f"periodic shifts ({term})"):
                return build_periodic_shifts(
                    structure.lattice, structure.periodic, reach
                )

        missing: dict[str, PeriodicShifts] = {}
        if self.cn is None:
            missing["cn"] = shifts("cn", cutoff.cn)
        if self.disp2 is None:
            missing["disp2"] = shifts("disp2", cutoff.disp2)
        if three_body and self.disp3 is None:
            missing["disp3"] = shifts("disp3", cutoff.disp3)
        return self.replace(**missing) if missing else self

    def stale(self, structure: Structure) -> Tensor:
        """
        Never: whether the shifts still cover a cutoff is checked by each
        term, which raises if not.

        Parameters
        ----------
        structure : Structure
            The current state of the system.

        Returns
        -------
        Tensor
            ``False``, as a boolean scalar.
        """
        return structure.positions.new_zeros((), dtype=torch.bool)


class SparsePairs(Node):
    """
    A neighbour list per term, and for the three-body term the triangles of
    its list (see :class:`~tad_mctc.neighbor.triples.TripleList`), which
    take memory linear in the number of atoms.

    Built with :meth:`build`, at (at least) each term's cutoff and with a
    skin, they are valid until :meth:`stale` says so, e.g. over the steps of
    a molecular dynamics; nothing else checks that the atoms have not moved
    too far for the skin.

    Parameters
    ----------
    cn, disp2 : NeighborList
        Neighbour lists of the coordination number and the two-body term.
    disp3 : TripleList | None, optional
        Triangles of the list of the three-body term, ``None`` without one.
    """

    cn: NeighborList = child()
    disp2: NeighborList = child()
    disp3: TripleList | None = child(default=None)

    @classmethod
    def build(
        cls,
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        skin: float = 0.0,
        chunk_size: int = 2_000_000,
        stage: StageHook = _no_stage,
    ) -> SparsePairs:
        """
        The lists of the terms of `structure`, each at its own cutoff, from
        one search at the largest of them, and the triangles of the list of
        the three-body term.

        The triangles grow as the sixth power of ``cutoff.disp3 + skin`` per
        atom, so for a large system a ``cutoff.disp3`` below the default may
        be needed.

        Parameters
        ----------
        structure : Structure
            A molecule, a batch or a periodic cell.
        cutoff : Cutoff
            Real-space cutoffs of the terms.
        three_body : bool, optional
            Whether to build the list and triangles of the three-body term.
            Defaults to ``True``.
        skin : float, optional
            Added to every cutoff, in Bohr, so that the lists stay valid
            while no atom has moved by more than half of it. Defaults to
            zero, which makes the lists stale at once.
        chunk_size : int, optional
            Upper bound on the candidate triples tested at once while
            building the triangles. Defaults to ``2_000_000``.
        stage : StageHook, optional
            Entered around each step of the build, labelled
            ``"nlist: <step>"`` for the search and ``"triples"``.

        Returns
        -------
        SparsePairs
            The lists of the terms.
        """

        lists = cls.search(
            structure, cutoff, three_body=three_body, skin=skin, stage=stage
        )

        disp3 = None
        if three_body:
            with stage("triples"):
                disp3 = TripleList.from_neighborlist(
                    lists["disp3"], chunk_size=chunk_size
                )

        return cls(cn=lists["cn"], disp2=lists["disp2"], disp3=disp3)

    @staticmethod
    def search(
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        skin: float = 0.0,
        stage: StageHook = _no_stage,
    ) -> dict[str, NeighborList]:
        """
        The neighbour lists of :meth:`build`, without the triangles of the
        three-body term: of the coordination number, the two-body term and,
        with `three_body`, the three-body term, in this order, from one
        search at the largest of their cutoffs.

        Parameters
        ----------
        structure, cutoff, three_body, skin
            See :meth:`build`.
        stage : StageHook, optional
            Entered around each step of the search, labelled
            ``"nlist: <step>"``.

        Returns
        -------
        dict[str, NeighborList]
            The list of each term, keyed ``"cn"``, ``"disp2"`` and, with
            `three_body`, ``"disp3"``, as :meth:`lists`.
        """

        def search_stage(
            label: str,
        ) -> contextlib.AbstractContextManager[object]:
            return stage(f"nlist: {label}")

        cutoffs: tuple[float, ...] = (cutoff.cn, cutoff.disp2)
        if three_body:
            cutoffs += (cutoff.disp3,)
        lists = build_neighborlists(
            structure, cutoffs, skin=skin, stage=search_stage
        )
        return dict(zip(("cn", "disp2", "disp3"), lists))

    def lists(self) -> dict[str, NeighborList]:
        """
        The neighbour list of each term, keyed by its name, as
        :meth:`search` returns them: for the three-body term the list its
        triangles were built from.

        Returns
        -------
        dict[str, NeighborList]
            Keyed ``"cn"``, ``"disp2"`` and, with triangles, ``"disp3"``.
        """
        lists = {"cn": self.cn, "disp2": self.disp2}
        if self.disp3 is not None:
            lists["disp3"] = self.disp3.pairs
        return lists

    def stale(self, structure: Structure) -> Tensor:
        """
        Whether any of the lists should be rebuilt, see
        :meth:`tad_mctc.neighbor.list.NeighborList.stale`.

        Parameters
        ----------
        structure : Structure
            The current state of the system the lists were built from.

        Returns
        -------
        Tensor
            Whether to rebuild, as a boolean scalar.
        """
        stale = self.cn.stale(structure) | self.disp2.stale(structure)
        if self.disp3 is not None:
            stale = stale | self.disp3.stale(structure)
        return stale


Pairs: TypeAlias = DensePairs | SparsePairs
"""How the pairs of every term are enumerated, dense or sparse."""
