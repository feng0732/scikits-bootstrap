# SPDX-FileCopyrightText: the scikits.bootstrap authors
# SPDX-License-Identifier: BSD-3-Clause
"""Pytest bootstrap for the src-layout repository.

Ensures ``scikits.bootstrap`` is importable when the test suite is run
directly from a checkout without installing the package (for example
``python -m pytest tests/``).  When the package is installed normally
(e.g. via Hatch or ``pip install -e .``), this only points at the same
source tree.
"""

import os
import sys

_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
