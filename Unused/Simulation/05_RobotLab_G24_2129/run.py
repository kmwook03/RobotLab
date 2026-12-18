"""Model-specific entry point for WSL."""

from pathlib import Path
import sys

folder = Path(__file__).resolve().parent
sys.path[:0] = [
    str(folder.parent / "robust"),
    str(folder.parent / "02_RobotLab_SAC_Release"),
]
from experiment import main

if __name__ == "__main__":
    main(folder, "G24_2129")
