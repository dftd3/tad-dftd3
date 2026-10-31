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
Dispersion energy
=================

This module provides the dispersion energy evaluation for the pairwise interactions.

How the pairs of the terms are enumerated is a :data:`~tad_dftd3.pairs.Pairs`,
dense or sparse for all terms (see :mod:`tad_dftd3.pairs`). Each term reads
its own entry (:data:`~tad_dftd3.pairs.TermPairs`), and chooses its
evaluation by the entry's type:

- ``None``: all pairs of a molecule;
- a :class:`~tad_mctc.neighbor.images.PeriodicShifts`: all pairs of a cell,
  with every periodic image within the cutoff;
- a :class:`~tad_mctc.neighbor.list.NeighborList`: the sum over the list;
- for the three-body term also a :class:`~tad_mctc.neighbor.triples.TripleList`,
  the triangles of a list, as :class:`~tad_dftd3.pairs.SparsePairs` holds
  them.

The pairs are built before the terms, eagerly, as s-dftd3 builds its lattice
points: by :class:`D3Model` if not given, or beforehand (see
:mod:`tad_dftd3.pairs`), as needed under ``torch.func`` and
``torch.compile``. The two- and three-body terms never build them, so for
them a cell needs its shifts.

The evaluations themselves live with their term, in :mod:`tad_dftd3.twobody`
and :mod:`tad_dftd3.threebody`; this module is the flow of the model.

Example
-------
>>> import torch
>>> import tad_dftd3 as d3
>>> import tad_mctc as mctc
>>> numbers = torch.tensor([  # define fragments by setting atomic numbers to zero
...     [8, 1, 1, 8, 1, 6, 1, 1, 1],
...     [0, 0, 0, 8, 1, 6, 1, 1, 1],
...     [8, 1, 1, 0, 0, 0, 0, 0, 0],
... ])
>>> positions = torch.tensor([  # define coordinates once
...     [-4.224363834, +0.270465696, +0.527578960],
...     [-5.011768887, +1.780116228, +1.143194385],
...     [-2.468758653, +0.479766200, +0.982905589],
...     [+1.146167671, +0.452771215, +1.257722311],
...     [+1.841554378, -0.628298322, +2.538065200],
...     [+2.024899840, -0.438480095, -1.127412563],
...     [+1.210773578, +0.791908575, -2.550591723],
...     [+4.077073644, -0.342495506, -1.267841745],
...     [+1.404422261, -2.365753991, -1.503620411],
... ], dtype=torch.double).repeat(numbers.shape[0], 1, 1)
>>> ref = d3.reference.Reference.load(dtype=torch.double)
>>> param = dict( # r²SCAN-D3(BJ)
...     a1=torch.tensor(0.49484001, dtype=torch.double),
...     s8=torch.tensor(0.78981345, dtype=torch.double),
...     a2=torch.tensor(5.73083694, dtype=torch.double),
... )
>>> structure = mctc.Structure(numbers=numbers, positions=positions)
>>> cn_model = d3.ncoord.cn_d3.replace(cutoff=d3.defaults.D3_CN_CUTOFF)
>>> cn = cn_model(structure)
>>> weights = d3.model.weight_references(numbers, cn, ref)
>>> c6 = d3.model.atomic_c6(numbers, weights, ref)
>>> energy = d3.disp.dispersion(structure, param, c6)
>>> print(f"{torch.sum(energy[0] - energy[1] - energy[2]):.7f}")  # Hartree
-0.0003964
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple, TypeAlias

from tad_mctc import Structure
from tad_mctc.neighbor.images import PeriodicShifts
from tad_mctc.neighbor.list import NeighborList
from tad_mctc.neighbor.triples import TripleList
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import CountingFunction, TableFunction, Tensor

from . import model, ncoord
from .cutoff import Cutoff
from .damping import (
    Damping,
    DampingParam,
    ThreeBodyDamping,
    TwoBodyDamping,
    ZeroThreeBodyD3,
    as_damping_param,
    damping_from_name,
)
from .data.table import element_table
from .model.c6 import AtomicC6
from .model.weights import WeightingFunction
from .pairs import DensePairs, Pairs, SparsePairs, TermPairs
from .reference import Reference, _default_reference
from .threebody import (
    dispersion_atm,
    dispersion_atm_periodic,
    dispersion_atm_sparse,
)
from .twobody import _dispersion2_dense, dispersion2_sparse

__all__ = [
    "D3Model",
    "Environment",
    "default_damping",
    "dftd3",
    "dispersion",
    "dispersion2",
    "dispersion3",
]


Param: TypeAlias = DampingParam | Mapping[str, Any]
"""Damping parameters, or a dictionary of them, see :func:`dftd3`."""


class Environment(NamedTuple):
    """
    The per-atom descriptors the coefficients of a dispersion model depend
    on: for D3, the coordination number (D4 adds the partial charges).
    """

    cn: Tensor
    """Coordination number of each atom, of the shape of the numbers."""


class D3Model(Node):
    """
    A DFT-D3 model as a value, like :data:`tad_mctc.ncoord.cn_d3` for the
    coordination number and like s-dftd3's ``DispersionModel``, except that
    it does not hold a structure: it is the *configuration* of the model,
    and is called on a structure (single or batch).

    ``D3Model()(structure, param)`` is :func:`dftd3`, which builds a model
    from its keyword arguments. Another variant is obtained with
    :meth:`replace`, e.g. ``model.replace(cutoff=Cutoff(disp2=50.0))``.

    Calling the model runs its steps in the order of s-dftd3's
    ``get_dispersion``: :meth:`environment`, :meth:`weights`,
    :meth:`coefficients`, :meth:`dispersion2` and :meth:`dispersion3`. Each
    is a public method, which can also be called on its own, e.g. to inspect
    or time a step.

    A frozen :class:`~tad_mctc.tree.Node`, compared and hashed by identity. A
    tensor in one of the tables is a pytree leaf, so it can be differentiated
    or batched with ``torch.func``, and moved with :meth:`to`; a table
    function and the settings are static.

    Parameters
    ----------
    rcov_table : Tensor | TableFunction | None, optional
        Covalent radii per element, of shape ``(119,)``. ``None`` is
        :func:`tad_mctc.data.radii.COV_D3`.
    rvdw_table : Tensor | TableFunction | None, optional
        Van der Waals radii per element pair, of shape ``(104, 104)``.
        ``None`` is :func:`tad_mctc.data.radii.VDW_PAIRWISE`.
    r4r2_table : Tensor | TableFunction | None, optional
        r⁴ over r² expectation values per element, of shape ``(119,)``.
        ``None`` is :func:`tad_dftd3.data.R4R2`.
    ref : Reference | None, optional
        Reference C6 coefficients. ``None`` is the default reference on the
        device and dtype of the structure.
    cutoff : Cutoff, optional
        Real-space cutoffs, one per part of the model.
    counting_function : CountingFunction, optional
        Counting function of the coordination number.
    weighting_function : WeightingFunction, optional
        Logarithm of the weight of a reference system, see
        :data:`tad_dftd3.model.WeightingFunction`.
    max_triples : int, optional
        For the three-body term of a cell or over a neighbour list, the
        upper bound on the triples evaluated at once, see :func:`dftd3`.
    checkpoint : bool, optional
        Recompute each chunk of pairs and triples in the backward pass, see
        :func:`dftd3`.
    """

    rcov_table: Tensor | TableFunction | None = child(default=None)
    rvdw_table: Tensor | TableFunction | None = child(default=None)
    r4r2_table: Tensor | TableFunction | None = child(default=None)
    ref: Reference | None = child(default=None)
    cutoff: Cutoff = context(default_factory=Cutoff)
    counting_function: CountingFunction = context(default=ncoord.exp_count)
    weighting_function: WeightingFunction = context(
        default=model.gaussian_log_weight
    )
    max_triples: int = context(default=2_000_000)
    checkpoint: bool = context(default=False)

    def __call__(
        self,
        structure: Structure,
        param: Param,
        *,
        damping: Damping | None = None,
        pairs: Pairs | None = None,
    ) -> Tensor:
        """
        Atom-resolved DFT-D3 dispersion energy, see :func:`dftd3`, whose
        arguments these are.

        Returns
        -------
        Tensor
            Energy of each atom, of the shape of ``structure.numbers``.
        """
        param, damping, pairs = self._prepare(structure, param, damping, pairs)

        env = self.environment(structure, pairs.cn)
        weights = self.weights(structure, env)
        c6: Tensor | AtomicC6 = self.coefficients(structure, weights)
        if isinstance(pairs, DensePairs):
            # The dense terms read the matrix: built once for both.
            c6 = _matrix(c6)

        energy = self.dispersion2(
            structure, param, c6, pairs.disp2, damping.two
        )
        if damping.three is not None:
            # Not added in place: under `vmap` over `s9`, only the
            # three-body term is batched, and the two-body energy cannot
            # take its batch dimension.
            energy = energy + self.dispersion3(
                structure, param, c6, pairs.disp3, damping.three
            )
        return energy

    def environment(
        self,
        structure: Structure,
        pairs: PeriodicShifts | NeighborList | None = None,
    ) -> Environment:
        """
        The atomic environment of `structure`: its D3 coordination number.

        Parameters
        ----------
        structure : Structure
            The system, a molecule or a periodic cell, see :func:`dftd3`.
        pairs : PeriodicShifts | NeighborList | None, optional
            How the pairs of the coordination number are enumerated: the
            ``cn`` entry of a :data:`~tad_dftd3.pairs.Pairs`, see
            :class:`tad_mctc.ncoord.common.CNModel`. With :attr:`checkpoint`,
            each chunk of a neighbour list is recomputed in the backward
            pass (mode ``"recompute"`` of
            :class:`~tad_mctc.ncoord.common.CNModel`).

        Returns
        -------
        Environment
            The coordination number of each atom.
        """
        cn_model = ncoord.cn_d3.replace(
            count=self.counting_function,
            cutoff=self.cutoff.cn,
            rcov=element_table(
                self.rcov_table, "rcov_table", structure.positions
            ),
        )
        # `CNModel` takes the mode for a neighbour list only.
        recompute = self.checkpoint and isinstance(pairs, NeighborList)
        cn = cn_model(
            structure, pairs, mode="recompute" if recompute else "graph"
        )
        return Environment(cn=cn)

    def weights(self, structure: Structure, environment: Environment) -> Tensor:
        """
        Weights of the reference systems of every atom in its `environment`,
        see :func:`tad_dftd3.model.weight_references`.

        Returns
        -------
        Tensor
            Weights, of shape ``(..., nat, 7)``.
        """
        return model.weight_references(
            structure.numbers,
            environment.cn,
            self._reference(structure),
            self.weighting_function,
        )

    def coefficients(self, structure: Structure, weights: Tensor) -> AtomicC6:
        """
        Atomic C6 coefficients from the reference `weights`, factored per
        atom (see :class:`~tad_dftd3.model.AtomicC6`); ``.dense()`` is the
        ``(..., nat, nat)`` matrix.

        Returns
        -------
        AtomicC6
            C6 coefficients for all pairs of atoms.
        """
        return model.factored_c6(
            structure.numbers, weights, self._reference(structure)
        )

    def dispersion2(
        self,
        structure: Structure,
        param: DampingParam,
        c6: Tensor | AtomicC6,
        pairs: PeriodicShifts | NeighborList | None,
        damping: TwoBodyDamping,
    ) -> Tensor:
        """
        The two-body term with the tables and settings of this model, see
        :func:`tad_dftd3.disp.dispersion2`.
        """
        return dispersion2(
            structure,
            param,
            c6,
            pairs=pairs,
            damping=damping,
            rvdw_table=self.rvdw_table,
            r4r2_table=self.r4r2_table,
            cutoff=self.cutoff,
            checkpoint=self.checkpoint,
        )

    def dispersion3(
        self,
        structure: Structure,
        param: DampingParam,
        c6: Tensor | AtomicC6,
        pairs: TermPairs,
        damping: ThreeBodyDamping,
    ) -> Tensor:
        """
        The three-body term with the tables and settings of this model, see
        :func:`tad_dftd3.disp.dispersion3`.
        """
        return dispersion3(
            structure,
            param,
            c6,
            pairs=pairs,
            damping=damping,
            rvdw_table=self.rvdw_table,
            r4r2_table=self.r4r2_table,
            cutoff=self.cutoff,
            max_triples=self.max_triples,
            checkpoint=self.checkpoint,
        )

    def _reference(self, structure: Structure) -> Reference:
        """The reference systems, by default on the device and dtype of
        `structure` (cached, see :func:`~tad_dftd3.reference._default_reference`).
        """
        if self.ref is not None:
            return self.ref
        return _default_reference(structure.positions)

    def _prepare(
        self,
        structure: Structure,
        param: Param,
        damping: Damping | None,
        pairs: Pairs | None,
    ) -> tuple[DampingParam, Damping, Pairs]:
        """
        The damping parameters, the damping (by default that of the
        parameters) and the pairs of an evaluation, like s-dftd3's
        ``get_lattice_points`` before each term. Which pairs lie within a
        cutoff is data dependent, so they are built here, eagerly, and never
        by a term: without `pairs`, sparse ones for a cell, whose dense
        three-body term loops over its atoms in Python, and dense ones for a
        molecule; dense pairs of a cell get the shift tables they lack (see
        :meth:`~tad_dftd3.pairs.DensePairs.fill`).

        Raises
        ------
        ValueError
            If the damping has a three-body part and sparse `pairs` have no
            triples for it: their ``disp3`` of ``None`` would be read as all
            triples of a molecule.
        """
        param = as_damping_param(param)
        if damping is None:
            damping = default_damping(param)
        three_body = damping.three is not None

        if pairs is None:
            if structure.lattice is None:
                pairs = DensePairs()
            else:
                pairs = SparsePairs.build(
                    structure,
                    self.cutoff,
                    three_body=three_body,
                    chunk_size=self.max_triples,
                )
        if isinstance(pairs, DensePairs):
            pairs = pairs.fill(structure, self.cutoff, three_body=three_body)

        if (
            isinstance(pairs, SparsePairs)
            and three_body
            and pairs.disp3 is None
        ):
            raise ValueError(
                "The damping has a three-body term, but 'pairs' were "
                "built without it ('three_body=False')."
            )
        return param, damping, pairs


def dftd3(
    structure: Structure,
    param: Param,
    *,
    damping: Damping | None = None,
    pairs: Pairs | None = None,
    max_triples: int = 2_000_000,
    checkpoint: bool = False,
    ref: Reference | None = None,
    rcov_table: Tensor | TableFunction | None = None,
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: Cutoff = Cutoff(),
    counting_function: CountingFunction = ncoord.exp_count,
    weighting_function: WeightingFunction = model.gaussian_log_weight,
) -> Tensor:
    """
    Evaluate DFT-D3 dispersion energy for a batch of geometries.

    **Periodic cells.** If `structure` has a ``lattice``, it is a periodic
    cell along the axes of its ``periodic`` mask: the coordination number
    and the two-body energy sum over every periodic image within their
    cutoff, and the three-body term over the triples of an atom of the cell
    with two images, as in s-dftd3. Atoms need not lie inside the cell.

    **Pairs.** How the pairs of each term are enumerated within its cutoff
    is a :data:`~tad_dftd3.pairs.Pairs`, dense or sparse for all terms (see
    :mod:`tad_dftd3.pairs`). Which pairs lie within a cutoff depends on the
    values of the positions and the lattice, so the pairs are built
    eagerly; by default on each call, sparse for a cell and dense for a
    molecule. The sparse pairs (:class:`~tad_dftd3.pairs.SparsePairs`), a
    neighbour list per term, scale linearly with the number of atoms; the
    triples of the three-body term grow as ``cutoff**6`` per atom, so for a
    large system a ``cutoff.disp3`` below the default may be needed. The
    dense three-body term of a molecule needs memory cubic in the number of
    atoms, whatever the cutoff, and that of a cell loops over its atoms.

    Under ``torch.compile(fullgraph=True)``, ``vmap`` over cells, or
    ``jacrev``/``jacfwd`` with respect to the lattice, build the pairs
    beforehand and pass them as `pairs`. To reuse sparse pairs, e.g. over
    the steps of a molecular dynamics, build them with a skin and rebuild
    them when they are stale: nothing else checks that the atoms have not
    moved too far for the skin::

        from tad_dftd3.pairs import SparsePairs

        cutoff = Cutoff()
        pairs = SparsePairs.build(structure, cutoff, skin=1.0)
        for step in trajectory:
            if pairs.stale(structure):
                pairs = SparsePairs.build(structure, cutoff, skin=1.0)
            energy = dftd3(structure, param, cutoff=cutoff, pairs=pairs)
            ...

    To differentiate with respect to the positions or the lattice with
    ``torch.func``, replace them in the structure inside the function, e.g.
    ``jacrev(lambda pos: dftd3(structure.replace(positions=pos), param))``.

    Parameters
    ----------
    structure : Structure
        The system: atomic numbers, of shape ``(nat,)``, and Cartesian
        coordinates in Bohr, of shape ``(nat, 3)``; for a batch with a
        leading ``nbatch`` dimension, padded with zeros (e.g. by
        :func:`tad_mctc.io.structure.pack_structures`). A periodic cell
        also has a ``lattice`` (vectors as rows, in Bohr, ``(3, 3)`` or
        ``(nbatch, 3, 3)``) and its ``periodic`` axes.
    param : DampingParam | Mapping[str, Tensor | float]
        DFT-D3 damping parameters. A dictionary is unpacked into a
        :class:`~tad_dftd3.damping.DampingParam`.
    damping : Damping | None, optional
        The damping of the two- and three-body term. Defaults to the one
        named by ``param.damping`` (rational damping if unset), with the
        zero-damped three-body term if `s9` is set and not the Python number
        zero. A tensor `s9` always gets the three-body term, even at zero:
        the choice must be static under ``torch.compile`` and ``vmap``, and
        the derivative with respect to `s9` is the three-body energy.
    pairs : DensePairs | SparsePairs | None, optional
        How the pairs of each term are enumerated, built (at least) at the
        cutoffs of `cutoff`; sparse pairs need the triples of the three-body
        term if the damping has one. Defaults to building them on each
        call: sparse for a cell, dense for a molecule.
    max_triples : int, optional
        For the three-body term of a cell or over a neighbour list, the
        upper bound on the triples evaluated at once in the forward pass.
        Over a list, the indices of all its triangles are held for the
        whole call. Defaults to ``2_000_000``.
    checkpoint : bool, optional
        Recompute each chunk of pairs (over a neighbour list) and of
        triples (of a cell or over a neighbour list) in the backward pass
        instead of keeping its intermediates, so that autograd holds the
        intermediates of one chunk at a time. Any derivative order, but not
        ``vmap`` or ``torch.compile``. Defaults to ``False``.
    ref : Reference | None, optional
        Reference C6 coefficients.
    rcov_table : Tensor | TableFunction | None, optional
        Covalent radii per element, of shape ``(119,)``. Defaults to
        :func:`tad_mctc.data.radii.COV_D3`.
    rvdw_table : Tensor | TableFunction | None, optional
        Van der Waals radii per element pair, of shape ``(104, 104)``.
        Defaults to :func:`tad_mctc.data.radii.VDW_PAIRWISE`.
    r4r2_table : Tensor | TableFunction | None, optional
        r⁴ over r² expectation values per element, of shape ``(119,)``.
        Defaults to :func:`tad_dftd3.data.R4R2`.
    cutoff : Cutoff, optional
        Real-space cutoffs, one per part of the model.
    counting_function : CountingFunction, optional
        Calculates counting value in range 0 to 1 for each atom pair.
    weighting_function : WeightingFunction, optional
        Logarithm of the weight of a reference system, see
        :data:`tad_dftd3.model.WeightingFunction`.

    The element tables are indexed by atomic number (entry 0 is the dummy),
    not per-atom values. Gradients with respect to them come out per
    element, summed over all atoms and systems.

    Returns
    -------
    Tensor
        Atom-resolved DFT-D3 dispersion energy for each geometry, of the
        shape of ``structure.numbers``.

    Raises
    ------
    ValueError
        If an element table does not have the shape of its default, a
        parameter the damping needs is not set, or `pairs` do not match
        the structure or its cutoffs.
    """
    return D3Model(
        rcov_table=rcov_table,
        rvdw_table=rvdw_table,
        r4r2_table=r4r2_table,
        ref=ref,
        cutoff=cutoff,
        counting_function=counting_function,
        weighting_function=weighting_function,
        max_triples=max_triples,
        checkpoint=checkpoint,
    )(structure, param, damping=damping, pairs=pairs)


def default_damping(param: DampingParam) -> Damping:
    """
    The damping named by ``param.damping`` (rational damping if unset), with
    the zero damping of the three-body term if `s9` is set and not the
    Python number zero.

    This is a static choice: a Python number is a constant, also to
    ``torch.compile``, and a tensor `s9` always gets the three-body term.
    """
    s9 = param.s9
    three_body = s9 is not None and (isinstance(s9, Tensor) or s9 != 0.0)
    return damping_from_name(param.damping or "rational", three_body)


def dispersion(
    structure: Structure,
    param: Param,
    c6: Tensor | AtomicC6,
    *,
    damping: Damping | None = None,
    pairs: Pairs | None = None,
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: Cutoff = Cutoff(),
    max_triples: int = 2_000_000,
    checkpoint: bool = False,
) -> Tensor:
    """
    Dispersion energy from given C6 coefficients: the two-body term, and the
    three-body term if `damping` has one.

    Parameters
    ----------
    structure : Structure
        The system, a molecule or a periodic cell, see :func:`dftd3`.
    param : DampingParam | Mapping[str, Tensor | float]
        DFT-D3 damping parameters.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, as the ``(..., nat, nat)`` matrix
        or factored per atom (:class:`~tad_dftd3.model.AtomicC6`, as from
        :meth:`D3Model.coefficients`). With sparse pairs, the factored form
        takes no memory quadratic in the number of atoms.
    damping : Damping | None, optional
        The damping. Defaults to :func:`default_damping` of `param`.
    pairs : DensePairs | SparsePairs | None, optional
        How the pairs of each term are enumerated, see :func:`dftd3`.
        Defaults to dense pairs; dense pairs of a cell get the shift tables
        they lack built on each call.
    rvdw_table, r4r2_table : Tensor | TableFunction | None, optional
        Element tables, see :func:`dftd3`.
    cutoff : Cutoff, optional
        Real-space cutoffs, one per part of the model.
    max_triples, checkpoint
        See :func:`dftd3`.

    Returns
    -------
    Tensor
        Atom-resolved DFT-D3 dispersion energy for each geometry.

    Raises
    ------
    ValueError
        If `damping` has a three-body part and sparse `pairs` have no
        triples for it.
    """
    d3 = D3Model(
        rvdw_table=rvdw_table,
        r4r2_table=r4r2_table,
        cutoff=cutoff,
        max_triples=max_triples,
        checkpoint=checkpoint,
    )
    if pairs is None:
        pairs = DensePairs()
    param, damping, pairs = d3._prepare(structure, param, damping, pairs)

    if isinstance(pairs, DensePairs):
        c6 = _matrix(c6)

    energy = d3.dispersion2(structure, param, c6, pairs.disp2, damping.two)
    if damping.three is not None:
        energy = energy + d3.dispersion3(
            structure, param, c6, pairs.disp3, damping.three
        )
    return energy


def dispersion2(
    structure: Structure,
    param: Param,
    c6: Tensor | AtomicC6,
    *,
    pairs: PeriodicShifts | NeighborList | None = None,
    damping: TwoBodyDamping | None = None,
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: Cutoff = Cutoff(),
    checkpoint: bool = False,
) -> Tensor:
    """
    Two-body dispersion energy.

    Densely, every atom of a cell is paired with every periodic image of
    every atom within ``cutoff.disp2``, including the images of the atom
    itself, which takes ``O(nat**2 * n_shift)`` memory; over a neighbour
    list, see :func:`tad_dftd3.twobody.dispersion2_sparse`.

    Parameters
    ----------
    structure : Structure
        The system, a molecule or a periodic cell, see :func:`dftd3`.
    param : DampingParam | Mapping[str, Tensor | float]
        DFT-D3 damping parameters.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, see :func:`dispersion`.
    pairs : PeriodicShifts | NeighborList | None, optional
        How the pairs are enumerated, see the module docstring: ``None`` for
        all pairs of a molecule, the shifts of a cell, or a neighbour list,
        built at least at ``cutoff.disp2``.
    damping : TwoBodyDamping | None, optional
        The damping. Defaults to the two-body part of
        :func:`default_damping` of `param`.
    rvdw_table : Tensor | TableFunction | None, optional
        Van der Waals radii per element pair, of shape ``(104, 104)``, or
        ``None`` for :func:`tad_mctc.data.radii.VDW_PAIRWISE`. Used by the
        zero damping.
    r4r2_table : Tensor | TableFunction | None, optional
        r⁴ over r² expectation values per element, of shape ``(119,)``, or
        ``None`` for :func:`tad_dftd3.data.R4R2`.
    cutoff : Cutoff, optional
        Real-space cutoffs, of which `disp2` and `width2` are used: the
        contribution of a pair is scaled down to zero over the last `width2`
        below `disp2`, see :mod:`tad_dftd3.cutoff`.
    checkpoint : bool, optional
        For a neighbour list, recompute each chunk of pairs in the backward
        pass instead of keeping its intermediates. Not under ``vmap`` or
        ``torch.compile``. Defaults to ``False``.

    Returns
    -------
    Tensor
        Atom-resolved two-body dispersion energy.

    Raises
    ------
    ValueError
        If `pairs` does not match `structure` or does not cover the cutoff,
        or `structure` is a periodic cell and `pairs` is ``None``.
    """
    param = as_damping_param(param)
    if damping is None:
        damping = default_damping(param).two

    if isinstance(pairs, NeighborList):
        return dispersion2_sparse(
            structure,
            param,
            c6,
            pairs,
            damping=damping,
            rvdw_table=rvdw_table,
            r4r2_table=r4r2_table,
            cutoff=cutoff.disp2,
            width=cutoff.width2,
            checkpoint=checkpoint,
        )

    return _dispersion2_dense(
        structure,
        param,
        _matrix(c6),
        pairs,
        damping=damping,
        rvdw_table=rvdw_table,
        r4r2_table=r4r2_table,
        cutoff=cutoff.disp2,
        width=cutoff.width2,
    )


def _matrix(c6: Tensor | AtomicC6) -> Tensor:
    """The ``(..., nat, nat)`` C6 matrix, which the dense terms need."""
    return c6.dense() if isinstance(c6, AtomicC6) else c6


def dispersion3(
    structure: Structure,
    param: Param,
    c6: Tensor | AtomicC6,
    *,
    pairs: TermPairs = None,
    damping: ThreeBodyDamping = ZeroThreeBodyD3(),
    rvdw_table: Tensor | TableFunction | None = None,
    r4r2_table: Tensor | TableFunction | None = None,
    cutoff: Cutoff = Cutoff(),
    max_triples: int = 2_000_000,
    checkpoint: bool = False,
) -> Tensor:
    """
    Three-body dispersion term, the Axilrod-Teller-Muto term. Evaluated by
    one of :func:`tad_dftd3.threebody.dispersion_atm` (molecule),
    :func:`tad_dftd3.threebody.dispersion_atm_periodic` (cell) or
    :func:`tad_dftd3.threebody.dispersion_atm_sparse` (neighbour list).

    Parameters
    ----------
    structure : Structure
        The system, a molecule or a periodic cell (see :func:`dftd3`).
    param : DampingParam | Mapping[str, Tensor | float]
        DFT-D3 damping parameters.
    c6 : Tensor | AtomicC6
        Atomic C6 dispersion coefficients, see :func:`dispersion`.
    pairs : PeriodicShifts | NeighborList | TripleList | None, optional
        How the triples are enumerated, see the module docstring: ``None``
        for all triples of a molecule, the shifts of a cell, a neighbour
        list or its triangles, built at least at ``cutoff.disp3``.
    damping : ThreeBodyDamping, optional
        The damping, called for every triple. Defaults to zero damping.
    rvdw_table : Tensor | TableFunction | None, optional
        Van der Waals radii per element pair, of shape ``(104, 104)``, or
        ``None`` for :func:`tad_mctc.data.radii.VDW_PAIRWISE`.
    r4r2_table : Tensor | TableFunction | None, optional
        r⁴ over r² expectation values per element, of shape ``(119,)``, or
        ``None`` for :func:`tad_dftd3.data.R4R2`. Both tables give the radii
        of the pairs, see :func:`tad_dftd3.pairvalues.pair_radii`.
    cutoff : Cutoff, optional
        Real-space cutoffs, of which `disp3` and `width3` are used, see
        :func:`dispersion2`. A triple is scaled by the switch of each of its
        three distances.
    max_triples : int, optional
        For a cell or a neighbour list, the upper bound on the triples
        evaluated at once in the forward pass. Over a list, the indices of
        all its triangles are held for the whole call. Defaults to
        ``2_000_000``.
    checkpoint : bool, optional
        For a cell or a neighbour list, recompute each block of triples in
        the backward pass instead of keeping its intermediates. Defaults to
        ``False``.

    Returns
    -------
    Tensor
        Atom-resolved three-body dispersion energy.

    Raises
    ------
    ValueError
        If `pairs` does not match `structure` or does not cover the cutoff,
        or `structure` is a periodic cell and `pairs` is ``None``.
    """
    param = as_damping_param(param)
    cut, width = cutoff.disp3, cutoff.width3

    if isinstance(pairs, (NeighborList, TripleList)):
        return dispersion_atm_sparse(
            structure,
            c6,
            param,
            pairs,
            damping=damping,
            rvdw_table=rvdw_table,
            r4r2_table=r4r2_table,
            cutoff=cut,
            width=width,
            max_triples=max_triples,
            checkpoint=checkpoint,
        )

    # Shifts for a molecule are rejected there, and so is a cell without.
    if isinstance(pairs, PeriodicShifts):
        return dispersion_atm_periodic(
            structure,
            _matrix(c6),
            param,
            pairs,
            damping=damping,
            rvdw_table=rvdw_table,
            r4r2_table=r4r2_table,
            cutoff=cut,
            width=width,
            max_triples=max_triples,
            checkpoint=checkpoint,
        )

    return dispersion_atm(
        structure,
        _matrix(c6),
        param,
        damping=damping,
        rvdw_table=rvdw_table,
        r4r2_table=r4r2_table,
        cutoff=cut,
        width=width,
    )
