import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import toymodel  # noqa: E402,F401  (sets the OpenMP workaround before torch loads)
