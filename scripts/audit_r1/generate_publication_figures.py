"""Compatibility entry point for the current publication figures."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parents[1]/"generate_publication_figures.py"),run_name="__main__")
