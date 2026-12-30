"""Simple top-level entry point: run `python main.py` to screen resumes."""

import sys

from src.cli import main

if __name__ == "__main__":
    sys.exit(main())
