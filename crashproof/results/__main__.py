r"""``python -m crashproof.results RUN_DIR [--json]``: compact summary of a run folder"""
import sys

from crashproof.results.cli import main

sys.exit(main())
