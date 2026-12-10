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

:class:`Pairs` holds a neighbour list for each of the two pair terms, from
one shared search, and for the three-body term its tiles (see
:class:`~tad_dftd3.tiles.Tiles`), clusters of atoms and the pairs of
clusters within its cutoff, for a molecule, a batch or a periodic cell
alike. Built with a skin, they are reused until :meth:`Pairs.stale` says
otherwise. For ``vmap`` over the systems of a batch,
:meth:`Pairs.build_stacked` builds the pairs of each system on its own,
stacked.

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
>>> pairs = d3.pairs.Pairs.build(structure, d3.Cutoff())
>>> energy = d3.dftd3(structure, param, pairs=pairs)
>>> print(torch.allclose(energy, d3.dftd3(structure, param), atol=1e-14))
True
"""

from __future__ import annotations

import contextlib

import torch
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor.list import (
    NeighborList,
    StageHook,
    build_neighborlists,
    split_by_system,
)
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import Tensor

from .cutoff import Cutoff
from .tiles import Tiles

__all__ = ["Pairs", "Tiles"]


def _no_stage(label: str) -> contextlib.AbstractContextManager[object]:
    """The default stage hook (see
    :class:`~tad_mctc.neighbor.list.StageHook`): runs each step of a build
    as it is."""
    del label
    return contextlib.nullcontext()


def _elements(structure: Structure) -> tuple[int, ...]:
    """The elements of `structure`, sorted, as :attr:`Pairs.elements`. Read
    on the CPU: under ``jacrev``, a CUDA tensor cannot be read directly."""
    return tuple(torch.unique(structure.numbers).cpu().tolist())


def _tiles(pairs: Pairs | None) -> Tiles | None:
    """The tiles of `pairs`, if any."""
    return None if pairs is None else pairs.disp3


def _capacity(pairs: Pairs | None, term: str) -> int:
    """The capacity of the list of `term` of `pairs`, zero without."""
    return 0 if pairs is None else pairs.lists()[term].idx_i.shape[-1]


class Pairs(Node):
    """
    A neighbour list for each of the two pair terms, and the tiles of the
    three-body term (see :class:`~tad_dftd3.tiles.Tiles`), all linear in the
    number of atoms: the triangles are enumerated while the term is
    evaluated, not stored.

    Built with :meth:`build`, at (at least) each term's cutoff and with a
    skin, they are valid until :meth:`stale` says so, e.g. over the steps of
    a molecular dynamics; nothing else checks that the atoms have not moved
    too far for the skin.

    Parameters
    ----------
    cn, disp2 : NeighborList
        Neighbour lists of the coordination number and the two-body term.
    disp3 : Tiles | None, optional
        The tiles of the three-body term, ``None`` without one.
    elements : tuple[int, ...] | None, optional
        The elements of the structure the pairs were built for, sorted (with
        zero for the padding of a batch), static: for the steps that group
        the atoms by element, which cannot find them under ``vmap`` and
        ``torch.compile`` (see :func:`tad_dftd3.model.factored_c6`).
        ``None`` to find them in each call.
    """

    cn: NeighborList = child()
    disp2: NeighborList = child()
    disp3: Tiles | None = child(default=None)
    elements: tuple[int, ...] | None = context(default=None)

    @classmethod
    def build(
        cls,
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        skin: float = 0.0,
        like: Pairs | None = None,
        stage: StageHook = _no_stage,
    ) -> Pairs:
        """
        The lists of the pair terms of `structure`, each at its own cutoff,
        from one search at the larger of them, and the tiles of the
        three-body term.

        The triangles, which the three-body term enumerates, grow as the
        sixth power of ``cutoff.disp3 + skin`` per atom, so for a large
        system a ``cutoff.disp3`` below the default may be needed.

        Parameters
        ----------
        structure : Structure
            A molecule, a batch or a periodic cell.
        cutoff : Cutoff
            Real-space cutoffs of the terms.
        three_body : bool, optional
            Whether to build the tiles of the three-body term. Defaults to
            ``True``.
        skin : float, optional
            Added to every cutoff, in Bohr, so that the pairs stay valid
            while no atom has moved by more than half of it. Defaults to
            zero, which makes them stale at once.
        like : Pairs | None, optional
            Pairs whose sizes to keep where the new ones fit them, e.g.
            those of the step before in a molecular dynamics, so that a
            compiled step is not traced again: the capacities of the lists
            as the least ones (``min_capacity`` of
            :func:`~tad_mctc.neighbor.list.build_neighborlists`) and the
            sizes of the tiles (see :meth:`~tad_dftd3.tiles.Tiles.build`).
        stage : StageHook, optional
            Entered around each step of the build, labelled
            ``"nlist: <step>"`` for the search and ``"tiles"``.

        Returns
        -------
        Pairs
            The pairs of the terms.
        """
        lists = cls.search(structure, cutoff, skin=skin, like=like, stage=stage)

        disp3 = None
        if three_body:
            with stage("tiles"):
                disp3 = Tiles.build(
                    structure, cutoff.disp3, skin=skin, like=_tiles(like)
                )

        return cls(
            cn=lists["cn"],
            disp2=lists["disp2"],
            disp3=disp3,
            elements=_elements(structure),
        )

    @classmethod
    def build_stacked(
        cls,
        structure: Structure,
        cutoff: Cutoff,
        *,
        three_body: bool = True,
        skin: float = 0.0,
        like: Pairs | None = None,
    ) -> Pairs:
        """
        The pairs of each system of a batch on its own, padded to common
        sizes and stacked along a leading dimension, for ``vmap`` over the
        systems (with the pairs as one of the batched arguments).
        :meth:`build` instead builds one set of pairs for the whole batch,
        for a call on the batch as it is.

        The lists come from the one search of :meth:`build`, split by
        system (:func:`~tad_mctc.neighbor.list.split_by_system`), and the
        tiles of each system are built at once
        (:meth:`~tad_dftd3.tiles.Tiles.build_stacked`).

        Parameters
        ----------
        structure : Structure
            A batch: ``numbers`` of shape ``(nbatch, nat)``.
        cutoff, three_body, skin, like
            See :meth:`build`.

        Returns
        -------
        Pairs
            The pairs of the systems, every tensor with a leading dimension
            of ``nbatch``.
        """
        lists = {
            term: split_by_system(nbl, min_capacity=_capacity(like, term))
            for term, nbl in cls.search(structure, cutoff, skin=skin).items()
        }

        disp3 = None
        if three_body:
            disp3 = Tiles.build_stacked(
                structure, cutoff.disp3, skin=skin, like=_tiles(like)
            )
        return cls(
            cn=lists["cn"],
            disp2=lists["disp2"],
            disp3=disp3,
            elements=_elements(structure),
        )

    @staticmethod
    def search(
        structure: Structure,
        cutoff: Cutoff,
        *,
        skin: float = 0.0,
        like: Pairs | None = None,
        stage: StageHook = _no_stage,
    ) -> dict[str, NeighborList]:
        """
        The neighbour lists of :meth:`build`, of the coordination number and
        the two-body term, from one search at the larger of their cutoffs.

        Parameters
        ----------
        structure, cutoff, skin, like
            See :meth:`build`.
        stage : StageHook, optional
            Entered around each step of the search, labelled
            ``"nlist: <step>"``.

        Returns
        -------
        dict[str, NeighborList]
            The list of each term, keyed ``"cn"`` and ``"disp2"``, as
            :meth:`lists`.
        """

        def search_stage(
            label: str,
        ) -> contextlib.AbstractContextManager[object]:
            return stage(f"nlist: {label}")

        lists = build_neighborlists(
            structure,
            (cutoff.cn, cutoff.disp2),
            skin=skin,
            min_capacity=(_capacity(like, "cn"), _capacity(like, "disp2")),
            stage=search_stage,
        )
        return dict(zip(("cn", "disp2"), lists))

    def lists(self) -> dict[str, NeighborList]:
        """
        The neighbour list of each pair term, keyed by its name, as
        :meth:`search` returns them.

        Returns
        -------
        dict[str, NeighborList]
            Keyed ``"cn"`` and ``"disp2"``.
        """
        return {"cn": self.cn, "disp2": self.disp2}

    def stale(self, structure: Structure) -> Tensor:
        """
        Whether any of the pairs should be rebuilt, see
        :meth:`tad_mctc.neighbor.list.NeighborList.stale` and
        :meth:`tad_dftd3.tiles.Tiles.stale`.

        Parameters
        ----------
        structure : Structure
            The current state of the system the pairs were built from.

        Returns
        -------
        Tensor
            Whether to rebuild, as a boolean scalar.
        """
        stale = self.cn.stale(structure) | self.disp2.stale(structure)
        if self.disp3 is not None:
            stale = stale | self.disp3.stale(structure)
        return stale
