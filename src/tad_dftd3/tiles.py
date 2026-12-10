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
Tiles
=====

The pairs of a three-body term in clusters of atoms, over which
:func:`tad_dftd3.threebody.dispersion_atm` evaluates it: in Triton kernels
on a GPU, elsewhere in the same blocks in PyTorch.

The atoms are split into clusters of at most eight, by recursive coordinate
bisection within each system. A *tile* is a pair of clusters, with an image
shift, of which some pair of atoms lies within the cutoff (plus skin). The
tiles are the pairs of a graph on the clusters, whose triangles are
enumerated as those of atoms are, by a
:class:`~tad_mctc.neighbor.triangles.Triangles` index. A triangle of atoms
is then one entry of an ``8 x 8 x 8`` block: of a triangle of clusters, of a
tile with two of its atoms in one of its clusters, or of a single cluster.
The blocks are dense and of a fixed size, which suits a GPU kernel; in a
solid at the default cutoff, about a third of the triangles of a block are
real ones.

The number of clusters follows from the number of atoms alone, and that of
the tiles is rounded up (the entries of the index beyond the tiles are
padding, which points at cluster 0, a cluster of padding atoms only), and
so is the number of triangles of clusters. Rebuilt with the sizes of the
tiles before where they fit (``like``), as over the steps of a molecular
dynamics, the sizes only grow, and a compiled step is not traced again for
a few tiles less. For ``vmap`` over the systems of a
batch, :meth:`Tiles.build_stacked` builds the tiles of each system on its
own, stacked.

The clusters are fixed when built: the tiles hold every pair within
``cutoff + skin`` then, and stay valid while no atom has moved by more than
``skin / 2`` and the cell has not changed (see :meth:`Tiles.stale`), as a
neighbour list does.

Nothing here is specific to D3.
"""

from __future__ import annotations

import torch
from tad_mctc.batch import rank_in_groups
from tad_mctc.io.structure import Structure
from tad_mctc.neighbor.list import build_neighborlist
from tad_mctc.neighbor.triangles import Triangles
from tad_mctc.tree import Node, child, context
from tad_mctc.typing import Tensor

__all__ = ["Tiles"]


CLUSTER_SIZE = 8
"""Atoms per cluster, at most."""

_PRUNE_CHUNK = 1 << 16
"""Tiles whose pair distances are formed at once, when pruning."""


class Tiles(Node):
    """
    Clusters of atoms and the tiles between them (the pairs of clusters,
    with an image shift, with some pair of atoms within the cutoff), with
    the :class:`~tad_mctc.neighbor.triangles.Triangles` index of their
    graph, see the module docstring. Built by :meth:`build` (or
    :meth:`build_stacked`), eagerly; a frozen :class:`~tad_mctc.tree.Node`
    without a gradient.

    Attributes
    ----------
    clusters : Tensor
        ``(n_cluster, 8)``, the flat indices of the atoms of each cluster
        (atom ``i`` of system ``b`` of a batch is ``b * nat + i``), the
        number of atoms for padding; cluster 0 is padding only.
    index : Triangles
        The index of the tile graph, whose points are the clusters and whose
        entries are the tiles, from the smaller cluster point to the larger,
        then padding (between cluster 0 and itself).
    shift : Tensor
        ``(n_tile, 3)``, the image shift of the other cluster of each entry
        relative to its centre, zeros for a molecule and for padding.
    build_positions : Tensor
        The positions the tiles were built at.
    build_lattice : Tensor | None
        The lattice the tiles were built at, ``None`` for a molecule.
    cutoff : float
        The cutoff the tiles were built for, in Bohr, without the skin.
    skin : float
        The skin, in Bohr.
    n_atom : int
        The number of atoms, of all systems of a batch (stacked, of each).
    """

    clusters: Tensor = child()
    index: Triangles = child()
    shift: Tensor = child()
    build_positions: Tensor = child()
    build_lattice: Tensor | None = child(default=None)
    cutoff: float = context(default=0.0)
    skin: float = context(default=0.0)
    n_atom: int = context(default=0)

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        structure: Structure,
        cutoff: float,
        *,
        skin: float = 0.0,
        like: Tiles | None = None,
    ) -> Tiles:
        """
        The clusters and tiles of `structure` at `cutoff`. Data dependent,
        so eagerly, outside any transform.

        Parameters
        ----------
        structure : Structure
            A molecule, a batch or a periodic cell.
        cutoff : float
            The cutoff of the term, in Bohr.
        skin : float, optional
            Added to the cutoff, in Bohr, so that the tiles stay valid while
            no atom has moved by more than half of it. Defaults to zero,
            which makes them stale at once.
        like : Tiles | None, optional
            Tiles whose sizes to keep where the new ones fit them, e.g. those
            of the step before in a molecular dynamics, so that the sizes
            only grow, and a compiled step is not traced again for a few
            tiles less. Defaults to the sizes of the tiles, rounded up.

        Returns
        -------
        Tiles
            The tiles.
        """
        n = structure.numbers.numel()
        clusters, _, i, j, shift = _graph(structure, cutoff + skin)

        # cluster 0 is padding, which the padding of the index points at
        clusters = torch.cat(
            [clusters.new_full((1, CLUSTER_SIZE), n), clusters]
        )
        index = _index(
            i + 1,
            j + 1,
            shift if structure.lattice is not None else None,
            like,
            n_point=clusters.shape[0],
        )
        return cls._of(
            structure, structure.lattice, clusters, index, n, cutoff, skin
        )

    @classmethod
    @torch.no_grad()
    def build_stacked(
        cls,
        structure: Structure,
        cutoff: float,
        *,
        skin: float = 0.0,
        like: Tiles | None = None,
    ) -> Tiles:
        """
        The tiles of each system of a batch on its own, padded to common
        sizes and stacked along a leading dimension, for ``vmap`` over the
        systems: each system's atoms and clusters numbered from zero, and
        cluster 0 of each its padding. :meth:`build` instead builds the
        tiles of the whole batch, for a call on the batch as it is.

        Parameters
        ----------
        structure : Structure
            A batch: ``numbers`` of shape ``(nbatch, nat)``.
        cutoff, skin, like
            See :meth:`build`.

        Returns
        -------
        Tiles
            The tiles of the systems, every tensor with a leading dimension
            of ``nbatch``.
        """
        n_system, nat = structure.numbers.shape
        clusters, system, i, j, shift = _graph(structure, cutoff + skin)

        # each system's clusters from one, after its padding cluster 0
        per = torch.bincount(system, minlength=n_system)
        local = rank_in_groups(system, per) + 1
        own = torch.where(clusters < n_system * nat, clusters % nat, nat)
        stacked = clusters.new_full(
            (n_system, int(per.max()) + 1, CLUSTER_SIZE), nat
        )
        stacked[system, local] = own

        lattice = structure.lattice
        index = _index(
            local.index_select(0, i),
            local.index_select(0, j),
            shift if lattice is not None else None,
            like,
            n_point=stacked.shape[1],
            system=system.index_select(0, i),
            n_system=n_system,
        )

        # a lattice shared by the batch, as that of each system
        if lattice is not None and lattice.dim() == 2:
            lattice = lattice.expand(n_system, 3, 3)
        return cls._of(structure, lattice, stacked, index, nat, cutoff, skin)

    @classmethod
    def _of(
        cls,
        structure: Structure,
        lattice: Tensor | None,
        clusters: Tensor,
        index: Triangles,
        n_atom: int,
        cutoff: float,
        skin: float,
    ) -> Tiles:
        """The tiles of :meth:`build` and :meth:`build_stacked`, of the
        `n_atom` atoms of `structure` (stacked, of each system) at its
        positions, and at `lattice`."""
        return cls(
            clusters=clusters,
            index=index,
            shift=_shift(index),
            build_positions=structure.positions.detach().clone(),
            build_lattice=None if lattice is None else lattice.detach().clone(),
            cutoff=float(cutoff),
            skin=float(skin),
            n_atom=n_atom,
        )

    def check_compatible(self, structure: Structure, cutoff: float) -> None:
        """
        Raise if these tiles cannot be those of `structure` at `cutoff`.

        Raises
        ------
        ValueError
            The number of atoms or the periodicity differs, or the tiles
            were built for a smaller cutoff.
        """
        if structure.numbers.numel() != self.n_atom:
            raise ValueError(
                f"The tiles are of {self.n_atom} atoms, the structure has "
                f"{structure.numbers.numel()}."
            )
        if (structure.lattice is None) != (self.build_lattice is None):
            raise ValueError(
                "The tiles and the structure differ in periodicity."
            )
        if cutoff > self.cutoff:
            raise ValueError(
                f"`tiles.cutoff` ({self.cutoff}) is smaller than the "
                f"consumer's cutoff ({cutoff}); such tiles are missing "
                "pairs. Rebuild them with at least this cutoff."
            )

    def stale(self, structure: Structure) -> Tensor:
        """
        Whether the tiles should be rebuilt: any atom has moved by more
        than ``skin / 2`` since they were built, or the cell has changed at
        all. Always with a skin of zero.

        Parameters
        ----------
        structure : Structure
            The current state of the system the tiles were built from.

        Returns
        -------
        Tensor
            Scalar boolean.
        """
        positions = structure.positions
        if self.skin == 0.0 or positions.shape != self.build_positions.shape:
            return torch.tensor(True, device=positions.device)
        moved = (positions - self.build_positions).norm(dim=-1).amax()
        stale = moved > 0.5 * self.skin
        if self.build_lattice is not None and structure.lattice is not None:
            stale = stale | (structure.lattice != self.build_lattice).any()
        return stale


def _index(
    i: Tensor,
    j: Tensor,
    shift: Tensor | None,
    like: Tiles | None,
    *,
    n_point: int,
    system: Tensor | None = None,
    n_system: int = 1,
) -> Triangles:
    """The index of the tiles ``(i, j, shift)`` (see
    :meth:`~tad_mctc.neighbor.triangles.Triangles.from_pairs`), at the sizes
    of the index of `like` where they fit."""
    if like is None:
        return Triangles.from_pairs(
            i, j, shift, n_point=n_point, system=system, n_system=n_system
        )

    # its slots if the tiles (of the system with the most) fit them, else
    # those of the tiles, rounded up
    most = i.shape[0]
    if system is not None and most > 0:
        most = int(torch.bincount(system, minlength=n_system).max())
    n_slot = like.index.slot.shape[-1]
    index = Triangles.from_pairs(
        i,
        j,
        shift,
        n_point=n_point,
        n_slot=n_slot if most <= n_slot else None,
        system=system,
        n_system=n_system,
    )

    # the capacity is only a bound, which no tensor of the index depends on
    return index.replace(capacity=max(index.capacity, like.index.capacity))


def _shift(index: Triangles) -> Tensor:
    """The image shift of each entry of `index`, from its code (see
    :class:`~tad_mctc.neighbor.triangles.Triangles`), whose digits in the
    base of the index are the shift's components, ``(..., n_slot, 3)``;
    zero for padding and for a molecule."""
    base = index.base.unsqueeze(-1)
    half = (base - 1) // 2
    code = index.code + half * (base * base + base + 1)
    digits = []
    for _ in range(3):
        digits.append(code % base - half)
        code = code // base
    return torch.stack(digits[::-1], dim=-1)


def _graph(
    structure: Structure, reach: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    The clusters of `structure` and the tiles between them within `reach`.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
        The clusters, ``(n_cluster, 8)`` (flat atom indices, the number of
        atoms for padding), the system of each, and the two clusters and
        the shift of each tile, ``(n,)``, ``(n,)`` and ``(n, 3)``.
    """
    numbers = structure.numbers
    n = numbers.numel()
    positions = structure.positions.reshape(-1, 3)
    system = torch.arange(n, device=positions.device) // numbers.shape[-1]
    clusters = _bisect(positions, system, numbers.reshape(-1) != 0)
    cluster_system = system[clusters[:, 0]]

    i, j, shift, certain = _cluster_pairs(
        structure, clusters, cluster_system, reach
    )

    # the distances of the atoms only where the bounds leave it open
    doubt = (~certain).nonzero().squeeze(-1)
    keep = certain.clone()
    keep[doubt] = _within(
        structure,
        clusters,
        cluster_system,
        i[doubt],
        j[doubt],
        shift[doubt],
        reach,
    )
    return clusters, cluster_system, i[keep], j[keep], shift[keep]


def _bisect(positions: Tensor, system: Tensor, real: Tensor) -> Tensor:
    """
    Clusters of at most :data:`CLUSTER_SIZE` real atoms, by recursive
    coordinate bisection within each system: a segment of more atoms is
    split at a multiple of the size along its widest axis.

    Returns
    -------
    Tensor
        ``(n_cluster, 8)``, flat atom indices, the number of atoms for
        padding.
    """
    size = CLUSTER_SIZE
    n = positions.shape[0]
    idx = real.nonzero().squeeze(-1)
    pos, seg = positions[idx], system[idx]
    _, seg = torch.unique(seg, return_inverse=True)
    order = torch.argsort(seg, stable=True)
    pos, seg, idx = pos[order], seg[order], idx[order]

    while True:
        counts = torch.bincount(seg)
        if counts.numel() == 0 or int(counts.max()) <= size:
            break
        n_seg = counts.shape[0]
        expand = seg.unsqueeze(-1).expand(-1, 3)
        inf = pos.new_full((n_seg, 3), float("inf"))
        low = inf.scatter_reduce(0, expand, pos, "amin")
        high = (-inf).scatter_reduce(0, expand, pos, "amax")
        axis = (high - low).argmax(-1)
        coord = pos.gather(1, axis[seg].unsqueeze(-1)).squeeze(-1)

        # by segment, and by the coordinate within each
        order = torch.argsort(coord, stable=True)
        order = order[torch.argsort(seg[order], stable=True)]
        pos, seg, idx = pos[order], seg[order], idx[order]

        rank = rank_in_groups(seg, counts)
        half = size * torch.clamp(torch.round(counts / (2 * size)), min=1)
        split = torch.where(counts > size, half.long(), counts)
        new = 2 * seg + (rank >= split[seg]).long()
        seg = torch.cat(
            [new.new_zeros(1), torch.cumsum(new[1:] != new[:-1], 0)]
        )

    counts = torch.bincount(seg)
    out = torch.full(
        (counts.shape[0], size), n, dtype=torch.long, device=idx.device
    )
    out[seg, rank_in_groups(seg, counts)] = idx
    return out


def _cluster_pairs(
    structure: Structure,
    clusters: Tensor,
    cluster_system: Tensor,
    reach: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Every pair of clusters, with an image shift, whose atoms may come within
    `reach`: from a neighbour list of the clusters' centres at `reach` plus
    the two largest radii, cut by the distance of the centres less the two
    radii, a lower bound of the distance of their atoms. Each pair once.
    The distance of the centres plus the two radii, an upper bound, tells
    the pairs whose atoms all are within `reach`.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor]
        The two clusters and the shift of the second, ``(n,)``, ``(n,)``
        and ``(n, 3)``, and whether the pair is certainly within `reach`,
        ``(n,)``.
    """
    numbers = structure.numbers
    positions = structure.positions.reshape(-1, 3)
    device = positions.device
    n = positions.shape[0]
    n_cluster = clusters.shape[0]

    real = clusters < n
    members = torch.cat([positions, positions.new_zeros(1, 3)])[clusters]
    count = real.sum(-1, keepdim=True)
    centre = (members * real[..., None]).sum(1) / count
    radius = torch.where(
        real, (members - centre[:, None]).norm(dim=-1), 0
    ).amax(-1)

    if numbers.dim() > 1:
        # one structure of the clusters of each system, padded
        n_system = numbers.shape[0]
        per = torch.bincount(cluster_system, minlength=n_system)
        width = int(per.max())
        local = rank_in_groups(
            cluster_system, per
        )  # the clusters are by system
        cpos = positions.new_zeros(n_system, width, 3)
        cpos[cluster_system, local] = centre
        cnum = torch.zeros(n_system, width, dtype=torch.long, device=device)
        cnum[cluster_system, local] = 1
        flat = torch.full(
            (n_system * width,), -1, dtype=torch.long, device=device
        )
        flat[cluster_system * width + local] = torch.arange(
            n_cluster, device=device
        )
    else:
        cpos = centre
        cnum = torch.ones(n_cluster, dtype=torch.long, device=device)
        flat = torch.arange(n_cluster, device=device)

    centres = Structure(
        numbers=cnum,
        positions=cpos,
        lattice=structure.lattice,
        periodic=structure.periodic,
    )
    nbl = build_neighborlist(centres, reach + 2.0 * float(radius.max()))
    i, j, shift = nbl.real_entries()
    i, j, shift = flat[i.long()], flat[j.long()], shift.long()

    d = (
        centre[j]
        - centre[i]
        + _translation(structure, shift, cluster_system[i])
    )
    distance, size = d.norm(dim=-1), radius[i] + radius[j]
    keep = distance - size <= reach
    certain = distance + size <= reach
    return i[keep], j[keep], shift[keep], certain[keep]


def _translation(structure: Structure, shift: Tensor, system: Tensor) -> Tensor:
    """The translations of the image shifts, of the lattice of each pair's
    system, ``(n, 3)``; zeros for a molecule."""
    lattice = structure.lattice
    if lattice is None:
        return shift.new_zeros(shift.shape, dtype=structure.positions.dtype)
    shift = shift.to(lattice.dtype)
    if lattice.dim() == 3:
        return torch.einsum(
            "ei,eij->ej", shift, lattice.index_select(0, system)
        )
    return shift @ lattice


def _within(
    structure: Structure,
    clusters: Tensor,
    cluster_system: Tensor,
    i: Tensor,
    j: Tensor,
    shift: Tensor,
    reach: float,
) -> Tensor:
    """Which cluster pairs have a pair of atoms within `reach`, from their
    distances, a chunk of pairs at a time."""
    positions = structure.positions.reshape(-1, 3)
    n = positions.shape[0]
    padded = torch.cat([positions, positions.new_zeros(1, 3)])
    keep = torch.zeros(i.shape[0], dtype=torch.bool, device=positions.device)
    for start in range(0, i.shape[0], _PRUNE_CHUNK):
        sl = slice(start, start + _PRUNE_CHUNK)
        a, b = clusters[i[sl]], clusters[j[sl]]
        trans = _translation(structure, shift[sl], cluster_system[i[sl]])
        v = padded[b].unsqueeze(1) - padded[a].unsqueeze(2)
        r2 = (v + trans[:, None, None, :]).square().sum(-1)
        live = (a < n).unsqueeze(2) & (b < n).unsqueeze(1)
        live = live & (r2 <= reach * reach)
        keep[sl] = live.flatten(1).any(-1)
    return keep
