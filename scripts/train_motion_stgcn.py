"""Canonical motion training entry point for the grouped ST-GCN pipeline."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_motion_stgcn_grouped_v2 import main


if __name__ == "__main__":
    main()
