"""Localize manipulations in a single image: python scripts/localize_image.py IMAGE [options] (see --help)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from periodic_localization.cli import main  # noqa: E402

main()
