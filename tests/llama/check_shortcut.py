"""Recomputes ate-shortcut-check's table from its score dump, independently, and compares.

Arguments: the program's printed output, its dump file, the number of entries in the table.
"""
import re
import sys

import numpy as np

text = open(sys.argv[1]).read()
n_vocab = int(sys.argv[3])
data = np.fromfile(sys.argv[2], np.float32).reshape(-1, 3, n_vocab).astype(np.float64)
full, rough = data[:, 0], {"8-bit": data[:, 1], "4-bit": data[:, 2]}


def chat_choices(s):
    best = np.argsort(-s, kind="stable")[:40]
    p = np.exp(s[best] - s[best[0]])
    p /= p.sum()
    kept = min(int(np.searchsorted(np.cumsum(p), 0.95)) + 1, len(best))
    best = best[:kept][p[:kept] >= 0.05 * p[0]]
    q = np.exp((s[best] - s[best[0]]) / 0.8)
    return best, q / q.sum()


rows = re.findall(r"^\s+(\d-bit)\s+(\d+)\s+(\d+) of (\d+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M)
assert len(rows) == 6, "table not found"
bad = 0
for bits, size, missed, count, chat, everything in rows:
    size = int(size)
    want_missed, want_chat, want_all = 0, 0.0, 0.0
    for s, r in zip(full, rough[bits]):
        listed = np.zeros(n_vocab, bool)
        listed[np.argsort(-r, kind="stable")[:size]] = True
        words, chance = chat_choices(s)
        want_missed += not listed[words[0]]
        want_chat += chance[~listed[words]].sum()
        p = np.exp(s - s.max())
        want_all += p[~listed].sum() / p.sum()
    want_chat *= 1000 / len(full)
    want_all *= 1000 / len(full)
    ok = (int(count) == len(full) and int(missed) == want_missed and abs(float(chat) - want_chat) < 0.01 + 1e-3 * want_chat
          and abs(float(everything) - want_all) < 0.01 + 1e-3 * want_all)
    if size == n_vocab:  # everything is on the shortlist, so nothing can differ
        ok = ok and int(missed) == 0 and float(chat) == 0 and float(everything) < 0.001
    bad += not ok
    if not ok:
        print(f"differs: {bits} {size}: printed {missed} {chat} {everything}, recomputed {want_missed} {want_chat:.3f} {want_all:.3f}")

# the small copies must give roughly the full scores, the 8-bit one much more closely
spread = full.std()
err = {bits: np.sqrt(((r - full) ** 2).mean()) / spread for bits, r in rough.items()}
ok = bad == 0 and err["8-bit"] < 0.1 and err["8-bit"] < err["4-bit"] < 0.8
print(f"{len(full)} words, 6 table rows recomputed, {bad} differ; rough scores off by "
      f"{err['8-bit']:.3f} (8-bit) and {err['4-bit']:.3f} (4-bit) of the spread: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
