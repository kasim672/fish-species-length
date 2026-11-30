"""Length evaluation entry point. Same as `python -m src.size.evaluate`; see that module for the three modes.

Usage: python scripts/evaluate_length.py synthetic --n 50 --out results/length/synthetic.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.size.evaluate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
