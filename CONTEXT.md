# tad-dftd3

PyTorch implementation of the D3 dispersion correction, written so that its
model-neutral parts can become a shared tad-dftd for the D3 and D4 families,
as the Fortran dftd project is.

## Language

### Dispersion models

**Dispersion model**:
A recipe that turns a structure into atomic dispersion coefficients (C6, and
from them C8 and C9) from tabulated reference systems and the atomic
environment. D3 here; D4 to follow.
_Avoid_: method, correction (for the model itself)

**Atomic environment**:
The per-atom descriptors a dispersion model's coefficients depend on: the
coordination number and, for D4, the partial charge.
_Avoid_: descriptors, features

**Step**:
One stage of a dispersion model, in the order of s-dftd3's `get_dispersion`:
environment, weights, coefficients, two-body
term, three-body term. Each is a public method of the model, usable on its
own; calling the model runs them in this order.
_Avoid_: stage (for the model's steps; a *stage* is a timed region of a build)

**Charge model**:
The model a charge-dependent dispersion model (D4) uses to obtain partial
charges, e.g. EEQ. It enumerates its own pairs, with its own cutoff, outside
of **Pairs**.

### Terms and their pairs

**Term**:
One of the three parts of a dispersion energy that sums over atoms within a
real-space cutoff: the coordination number (`cn`), the two-body term
(`disp2`) and the three-body, Axilrod-Teller-Muto term (`disp3`). The same
three for every dispersion model.
_Avoid_: part, contribution (for the term itself)

**Cutoff**:
How far each term reaches: one real-space cutoff per term, and the widths of
the smooth cutoff of the two- and three-body terms (`tad_dftd3.Cutoff`,
dftd's `realspace_cutoff`).

**Pairs**:
The pairs of every term within its cutoff, built eagerly before the energy,
as dftd's `get_lattice_points`: a neighbour list for each pair term from one
shared search, and for the three-body term its **Tiles**
(`tad_dftd3.pairs.Pairs`), reused for as long as they are not stale.
There is no all-pairs (dense) evaluation.
_Avoid_: enumeration, lattice points (for the value); sparse pairs (there
are no others)

**Tiles**:
The pairs of the three-body term (`tad_dftd3.tiles.Tiles`): clusters of at
most eight atoms and the pairs of clusters (with an image shift) with a pair
of atoms within the cutoff, whose triangles are dense blocks, evaluated in
Triton kernels on a GPU (`threebody.dispersion_atm`), or where those cannot
run (a CPU, another damping, a `torch.func` transform, forward mode, a second
derivative) in the same blocks in PyTorch. The triangles of the clusters'
graph are an index of its pairs (`tad_mctc.neighbor.triangles.Triangles`).
_Avoid_: tile list (there is no list of atom pairs)

**Triangles**:
The triples whose three sides are all pairs of a graph, of the clusters of
the **Tiles**, or of a neighbour list for tad-mctc's native sum on a CPU.
Not stored: an index of the pairs (`tad_mctc.neighbor.triangles.Triangles`),
linear in their number, from which they are enumerated in chunks.
_Avoid_: triple list (for the index)

**Term pairs**:
The entry of **Pairs** that one term reads: a neighbour list, or for the
three-body term its **Tiles**. The pairs are complete before the first
term, as s-dftd3 builds its lattice points in `get_dispersion`: the terms
never search (but for tad-mctc's native sum, which searches for its own
list).

**Pair values**:
What the two- and three-body terms read of a pair besides its distance: its
C6 coefficient and its radii (`PairRadii`: `qq`, the model's damping radius
`rdamp`, the van-der-Waals radius `rvdw`, `znum`), formed in one place
(`tad_dftd3.pairvalues`) for every enumeration, all pairs or the slots of a
list. A three-body damping reads only `rdamp` and `rvdw` of each side.
_Avoid_: slot values (for the concept; a *slot* is one entry of a list)

**Pair factors**:
What the three-body term forms once per pair of its list, of which the
energy of a triple is the product over its three pairs, times its angular
factor (`tad_dftd3.threebody.PairFactors`): the squared distance `u`,
`g = sqrt(|c6|) / r**3` (with the switch, zero beyond the cutoff) and the
factors of the three-body damping, which is separable over the pairs of a
triple (`ThreeBodyDamping.factors`, combined by its `__call__`). A triple
only multiplies the factors of its three sides.
_Avoid_: triple data (nothing but products is formed per triple)
