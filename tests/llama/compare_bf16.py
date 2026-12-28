"""Scores from BF16 weights against the exact reference (the same values as F32, original code).

Arguments: reference, new math, original math. The first 40 steps follow a 20-token prompt, so every
step uses the new math: there it must be all but exact. Later scenarios read long prompts with the
original code (batches over 32 tokens), so their history is rounded in both runs; they are only shown.
The tiny model is very sensitive: rounding alone moves its scores by several tenths.
"""
import sys

import numpy as np

ref, new, old = (np.fromfile(path, np.float32).reshape(-1, 512) for path in sys.argv[1:4])
assert ref.shape == new.shape == old.shape and len(ref) > 40
gap_new, gap_old = (np.abs(x - ref).max(1) for x in (new, old))
print(f"distance from exact, all-new-math steps: new max {gap_new[:40].max():.2g}, original max {gap_old[:40].max():.2g}; "
      f"all {len(ref)} steps: new median {np.median(gap_new):.2g}, original median {np.median(gap_old):.2g}")
sys.exit(0 if gap_new[:40].max() < 0.02 else 1)
