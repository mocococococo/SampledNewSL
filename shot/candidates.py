from __future__ import annotations

import math
from typing import List


def ceil_log2(n: int) -> int:
    if n <= 1:
        return 1
    return int(math.ceil(math.log2(n)))


def keep_count_after_halving(action_count: int, keep_ratio: float) -> int:
    keep_count = max(1, int(math.ceil(action_count * keep_ratio)))
    if keep_count >= action_count:
        keep_count = action_count - 1
    return keep_count
