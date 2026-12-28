"""Scores with ATE_ENGLISH=1 against the same run without it.

Arguments: keep file, run without the switch, run with it. Words left out must carry the very low
score everywhere; the other words must score the same as without the switch.
"""
import sys

import numpy as np

keep = np.fromfile(sys.argv[1], np.uint8).astype(bool)
plain, english = (np.fromfile(path, np.float32).reshape(-1, len(keep)) for path in sys.argv[2:4])
assert plain.shape == english.shape and len(plain) > 40
left_out = english[:, ~keep]
gap = np.abs(english[:, keep] - plain[:, keep]).max()
ok = bool((left_out == np.float32(-1e10)).all()) and bool((english[:, keep] > -1e9).all()) and gap < 0.02
print(f"{(~keep).sum()} of {len(keep)} words left out in {len(plain)} score rows; "
      f"largest difference on the other words {gap:.2g}: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
