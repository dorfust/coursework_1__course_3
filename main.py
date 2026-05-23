from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from experiments.run_all import main


if __name__ == "__main__":
    main()
