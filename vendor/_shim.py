"""
Makes the vendored copies importable under their original IMF module names,
without touching either file and without an IMF checkout on the path.

Both vendored files are byte-identical to their IMF originals; their sha256s are
recorded in VENDORED.json and checked by gate G8. This shim only changes where
Python looks, not what it loads.

Usage, before importing the clutch:

    from vendor._shim import install
    install()
    from imf.symplectic_clutch import SymplecticCayleyClutch   # resolves to vendor/
"""
import sys
import types
from pathlib import Path

VENDOR = Path(__file__).resolve().parent


def install() -> None:
    pkg = sys.modules.get("imf")
    if pkg is None:
        pkg = types.ModuleType("imf")
        pkg.__path__ = [str(VENDOR)]
        sys.modules["imf"] = pkg
    elif str(VENDOR) not in getattr(pkg, "__path__", []):
        pkg.__path__.insert(0, str(VENDOR))
