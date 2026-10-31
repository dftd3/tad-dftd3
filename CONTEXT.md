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
environment, weights, coefficients, (C6 matrix, dense pairs only), two-body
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
How the pairs of every term are enumerated within its cutoff, built eagerly
before the energy, as dftd's `get_lattice_points`. Either **dense** or
**sparse** for all terms, never mixed.
_Avoid_: enumeration, lattice points (for the value)

**Dense pairs**:
All pairs of atoms: of a molecule, nothing to build; of a periodic cell,
every periodic image within the cutoff of each term, one shift table per
term.

**Sparse pairs**:
A neighbour list per term from one shared search, and for the three-body term
the triangles of its list (a `TripleList`), reused for as long as the lists
are not stale.

**Term pairs**:
The entry of **Pairs** that one term reads: nothing (all pairs of a
molecule), a shift table, a neighbour list or a triple list. The pairs are
complete before the first term, as s-dftd3 builds its lattice points in
`get_dispersion`: the two- and three-body terms never build shifts (the
coordination number, given nothing for a cell, defers to tad-mctc, which
does).

**Pair values**:
What the two- and three-body terms read of a pair besides its distance: its
C6 coefficient and its radii (`PairRadii`: `qq`, the model's damping radius
`rdamp`, the van-der-Waals radius `rvdw`, `znum`), formed in one place
(`tad_dftd3.pairvalues`) for every enumeration, all pairs or the slots of a
list. A three-body damping reads only `rdamp` and `rvdw` of each side.
_Avoid_: slot values (for the concept; a *slot* is one entry of a list)
