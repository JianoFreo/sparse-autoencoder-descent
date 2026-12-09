"""Toy model from "Superposition, Memorization, and Double Descent" (Henighan et al., 2023)."""

import os

# Some Windows installs ship two copies of the Intel OpenMP runtime (torch + numpy/MKL).
# Without this, importing torch aborts. Set before torch is imported anywhere.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
