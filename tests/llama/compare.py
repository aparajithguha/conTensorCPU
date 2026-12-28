"""Compares the scores saved by the original and the new attention. Fails on any different top token."""
import sys

import numpy as np

old, new = (np.fromfile(path, np.float32).reshape(-1, 512) for path in sys.argv[1:3])
assert old.shape == new.shape and len(old) > 0
gap = float(np.abs(old - new).max())
same = int((old.argmax(1) == new.argmax(1)).sum())
print(f"{len(old)} steps, same top token {same}, largest score difference {gap:.2g}")
# The original code alone moves by about 1e-3 between thread counts.
sys.exit(0 if same == len(old) and gap < 0.02 else 1)
