# Exetasis Peira

Structure-preservation validation for the Symplectic Cayley Clutch.

A scheme that claims to preserve structure has to be tested against that claim, not against a
reference trajectory. Trajectory matching cannot separate a correct integrator from a wrong one
that happens to shadow the truth for a while, and it cannot tell a stepping artefact from a
defect in the construction. So this harness tests invariants, scaling and shadowing, and it
records enough provenance that any number it produces can be re-derived by someone else.

Current validation results, ruled-out explanations, figures, and SHA-256 traceability are recorded in [RESULTS.md](RESULTS.md) and `figures/`. The v2 protocol (`exetasis-peira-protocol-v2.txt`, `runs/`) is preserved unmodified alongside v3 (`exetasis-peira-protocol-v3.txt`, `runs_v3/`).

## Two things this does

**It validates structure preservation.** A scheme that claims an invariant either keeps it or it
does not, and the arms below are built to make that answer hard to fake.

**It maps the boundary where the claim holds.** A pass or fail on one configuration says almost
nothing. What is worth having is the edge: sweep the parameter that controls stiffness or
degeneracy, and record where each gate flips. The output of that arm is a map of the region in
which the clutch can be trusted, not a single verdict. The same shape of question applies to the
n-body side, where the useful object is the regime map across n and across coupling, not any one
trajectory.

Mapping is the part that survives contact with other people. A number can be argued with; a
reproducible map of where the number stops being true is much harder to dismiss.

## What is being tested

The clutch applies a Cayley step

    Cay(S) = (I - S/2)^-1 (I + S/2),    S skew

to a skew generator on the 12-dimensional space, between an 8-dimensional and a 4-dimensional
representation. For a quadratic Hamiltonian the Cayley transform is exactly structure
preserving. That case proves nothing, so it is a harness check, not evidence. The questions
that matter are what happens when the flow is nonlinear, and what happens near degeneracy.

## Arms

**A1 — linear sanity.** Quadratic Hamiltonian on the 12-dimensional space, Cayley step only.
Establishes that the harness, the invariant measurement and the reporting are correct. Expected
to pass by construction.

**A2 — nonlinear against a reference.** The clutch coupled to a non-quadratic term, compared
against implicit midpoint and against velocity Verlet at matched step size. The discriminator is
bounded oscillation of the energy against secular drift, not pointwise agreement.

**A3 — stiff / near-degenerate.** The clutch driven into a near-degenerate region, with and
without step-size regularization. Near-degenerate eigenvalues play the role a close encounter
plays in celestial mechanics: a fixed-step scheme loses its guarantee there, and the failure
looks like a defect in the clutch when it is a defect in the stepping. This arm exists so that
distinction is made before anyone draws a conclusion.

**A4 — kernel parity.** A batched Cayley solve on the GPU against the numpy path on identical
inputs. The kernel is the scale-up path and the second implementation in one step; it runs only
after A1-A3 are closed.

**A5 — boundary map.** Sweep the stiffness parameter and the eigenvalue separation across their
ranges, and record for every point whether G2, G3 and G4 hold. The output is a map: the region in
which the clutch keeps its invariant, the region where it degrades gracefully, and the edge
between them. This arm is the point of the project, and it is the one whose result is worth
publishing.

## Controls

Every arm runs a positive control that must pass and a negative control that must fail. If a
negative control passes, that arm is inconclusive and the harness is at fault, because a test
that cannot fail is not a test.

## The code under test

The clutch lives in `clutch/` and belongs to this repository. Its provenance and file hashes are
in `clutch/PROVENANCE.json`. Nothing imports from an external checkout at run time, so a result
belongs to a hash rather than to whatever was on disk that evening. When the clutch changes,
`PROVENANCE.json` is updated deliberately and every arm is re-run.

## Gates

| Gate | Arm | Pass condition |
|---|---|---|
| G1 | A1 | Relative invariant error stays at rounding level over 10^5 steps |
| G2 | A2 | max abs energy error is bounded and non-growing over the full run |
| G3 | A2 | Halving the step reduces the energy error by about 4x (second order); first order means the scheme is not symplectic |
| G4 | A3 | Bounded oscillation with regularization. Without regularization the arm records a stepping failure, not a clutch failure |
| G5 | A4 | Kernel matches numpy to the stated tolerance on identical inputs |
| G6 | A5 | The boundary map is complete over the stated grid, with no point recorded as a pass without its artifact hash |
| G7 | all | Every positive control passes and every negative control fails |
| G8 | all | The clutch files match the hashes recorded in `clutch/PROVENANCE.json` |

A gate that cannot be evaluated is recorded as inconclusive, never as a pass.

## Provenance

- Settings are frozen and hashed before the run, not after.
- One ledger row per arm, carrying each gate outcome and the sha256 of the artifact that
  produced it.
- Every output file is hashed, and the hash sits beside the number it supports.
- The commit, the script hash and the exact command are recorded with the results.
- No number from this harness is quotable without its hash.

## What this will and will not establish

Metrics captured every step: the joint norm, the quadratic and full energy, per-mode positions,
momenta and energies, the power spectrum of each mode with its peak and leakage, angular
momentum where the symmetry holds, and the envelope. Derived per arm: drift slope, oscillation
amplitude and the measured order.

It will establish whether the clutch preserves what it claims to preserve under nonlinear flow,
whether it degrades gracefully near degeneracy, whether it operates without an eigenbasis on
defective generators (verified at `cond(eigvecs) = 3.24e+33`, residual `1.11e-16`), whether the
full `64 → 24 → 8 → 4` composition preserves its joint norm (`1.776e-15`), and whether a GPU
implementation reproduces the reference.

It will not establish that the clutch is a good model of anything. That is a separate claim,
tested elsewhere.

## Running it

The protocol companion states the exact settings, the run command and the expected runtime for
each arm. Nothing in this repository starts a run on its own.

## Viewers

Static 3D / 4D / 6D point-cloud SVG views (pure numpy, zero matplotlib dependency; see [`docs/viewer-encoding.md`](docs/viewer-encoding.md)):

```bash
python3 exetasis_view.py --source boundary --views 3d,4d,6d
python3 exetasis_view.py --source pole --views 3d,4d,6d
python3 exetasis_view.py --source demo --views 3d,4d,6d
```

Each figure prints `distance kept: r = ..., mean distance ... x the true one`, where `r` is the Pearson correlation between pairwise Euclidean distance over all surviving standardised axes and over the axes drawn by the view (`r = 1.000` in 6D by construction whenever every declared axis varies).
