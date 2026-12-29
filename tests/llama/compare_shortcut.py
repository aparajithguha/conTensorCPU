"""Scores with ATE_SHORTCUT=1 against the same run without it.

Arguments: run without, run with, entries in the table, shortlist length, and the keep file if words are
also left out. In every score row at least the shortlist must carry the full calculation's scores (all
rows for batches, which take the usual path), the rest rough ones, and the top word must be the same.
"""
import os
import sys

import numpy as np

n_vocab, shortlist = int(sys.argv[3]), int(sys.argv[4])
keep = np.fromfile(sys.argv[5], np.uint8).astype(bool) if len(sys.argv) > 5 else np.ones(n_vocab, bool)
plain, short = (np.fromfile(path, np.float32).reshape(-1, n_vocab) for path in sys.argv[1:3])
assert plain.shape == short.shape and len(plain) > 40
left_out_ok = bool((short[:, ~keep] == np.float32(-1e10)).all()) and bool((short[:, keep] > -1e9).all())
plain, short = plain[:, keep], short[:, keep]
gap = np.abs(short - plain)
rough = gap.max(1) >= 0.02  # rows where the shortcut was used; batches differ by rounding only
# a listed row is scored by the same kernel as the run without the switch, so it agrees very closely; a rough
# score does so only by rare chance
exact = gap < float(os.environ.get("EXACT", 1e-4))
top_same = plain.max(1) - plain[np.arange(len(plain)), short.argmax(1)] < 0.02
error = np.sqrt((gap[rough] ** 2).mean()) / plain.std() if rough.any() else 0.0
# REPORT_ONLY=1, for the experimental 1-bit first look: it must still work as above, but its accuracy is only printed
accurate = top_same.all() and error < 0.5
report_only = os.environ.get("REPORT_ONLY") == "1"
ok = left_out_ok and rough.sum() > 40 and int(exact[rough].sum(1).min()) >= shortlist and (accurate or report_only)
print(f"shortcut used in {rough.sum()} of {len(plain)} score rows, at least {exact[rough].sum(1).min() if rough.any() else 0} exact of "
      f"{keep.sum()} words; top word the same in {top_same.sum()}; rough scores off by {error:.3f} of the spread: "
      f"{'FAIL' if not ok else 'PASS' if accurate else 'RUNS, but not accurate enough (experimental, off by default)'}")
sys.exit(0 if ok else 1)
