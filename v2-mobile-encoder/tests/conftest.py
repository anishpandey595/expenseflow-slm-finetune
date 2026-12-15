"""Ensure v2-mobile-encoder/src takes precedence over root src/ in sys.path."""

import sys
from pathlib import Path

V2_ROOT = str(Path(__file__).resolve().parent.parent)
if V2_ROOT not in sys.path:
    sys.path.insert(0, V2_ROOT)
