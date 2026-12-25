"""Cheap, dependency-free token estimate (~4 chars/token for English).

Deliberately conservative for budgeting. Swap for the model's real tokenizer if you
need exact counts; the budget logic does not change.
"""
from __future__ import annotations

import math


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)
