"""The symplectic Cayley clutch. First-party code of this repository.

The modules here were cloned from Stratum-Research-Group/imf at 334d889a and
are maintained here from that point on; see PROVENANCE.json. Nothing in this
package imports from, or is compared against, imf.
"""
from clutch.cuda_cayley_solve_d import fused_cayley_solve_batched
from clutch.symplectic_clutch import SymplecticCayleyClutch

__all__ = ["fused_cayley_solve_batched", "SymplecticCayleyClutch"]
