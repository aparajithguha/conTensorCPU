"""Validate a local --smoke or --smoke4k result directory, including accounting."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

base = Path(sys.argv[1])
report = (base / "SUMMARY.txt").read_text()
assert report.startswith("SMOKE") and report.rstrip().endswith("COMPLETE")


def load(name):
    with (base / (name+".csv")).open() as stream:
        rows = list(csv.DictReader(stream))
        assert rows and all(None not in row and None not in row.values() for row in rows)
        return rows


def number(row, prefix):
    key, = [key for key in row if key.startswith(prefix)]
    return float(row[key])


def total(rows, key):
    return sum(int(r[key]) for r in rows)


samples = defaultdict(list)
for r in load("replay"):
    assert int(r["context"]) == int(sys.argv[2])
    samples[r["config"],int(r["width"])].append(r)
assert len(samples) == 10
table = load("widths")
assert len(table) == len(load("profile")) == 10
for row in table:
    width = int(row["width"])
    config = row["config"]
    group = samples[config,width]
    assert len(group) == 6 and {int(x["round"]) for x in group} == {1,2}
    ms = sum(float(x["verify_ms"]) for x in group) / len(group)
    assert abs(float(row["mean_ms"]) - ms) < .00001
    assert abs(number(row, "perfect_budget") - (50 * width - ms)) < .00001
    assert abs(number(row, "required_emitted") - ms/50) < .00001
    assert int(row["scored"]) == 6 * width
    if config[0] in "PFS":
        assert (total(group,"packed_hits") > 0) == (width == 1)
        assert (total(group,"gemv_hits") > 0) == (config[0] in "PS" and width>1)
    assert (total(group,"shortcut_hits") > 0) == (config[0]=="S" and width==1)
    if config[0]=="U":
        assert total(group,"attention_hits")==0

cycles = defaultdict(list)
for c in load("cycles"):
    assert int(c["width"]) == int(c["drafted"])+1
    assert 0 <= int(c["accepted"]) <= int(c["drafted"])
    assert int(c["emitted"]) == int(c["accepted"])+1
    cycles[c["task"],c["plan"]].append(c)
runs = load("generation")
assert len(runs) == len(cycles)
depth = int(sys.argv[2])
expected = {"edit1","edit2"}
if depth == 4096:
    expected |= {"edit3","edit4","new1","new2","new3","reason","chat1","chat2"}
assert {row["task"] for row in runs} == expected
plans = {r["plan"] for r in runs}
assert len(runs) == len(expected)*len(plans)
assert len({(r["plan"],r["task"]) for r in runs}) == len(runs)
assert not any("lookup" in name for name in plans) and len(plans) >= 3
assert any(name.startswith("U") and "plain" in name for name in plans)
assert any(name.startswith("S") and "plain" in name for name in plans)
assert any(name[0] in "APF" and "plain" in name for name in plans)
assert "20 tok/s screen:" not in report
assert len((base/"inputs.txt").read_text().splitlines()[0].split()) == depth+1
assert len(set((base / "inputs.txt").read_text().splitlines()[1:]))==3
assert all(int(p["expert_ops"])>0 and int(p["expert_choices"]) >= int(p["unique_expert_sum"]) > 0 for p in load("profile"))
for r in runs:
    assert int(r["prompt_tokens"]) == depth and int(r["shared_cached_tokens"]) == depth-1
    calls = cycles[r["task"],r["plan"]]
    assert int(calls[0]["position"]) == depth
    assert sum(int(c["drafted"])>0 for c in calls) == int(r["covered_calls"])
    assert len(calls)==int(r["calls"])
    assert total(calls,"emitted")==int(r["emitted_after_first"])==11
    assert total(calls,"accepted")==int(r["accepted"])
    assert abs(11000/float(r["decode_ms"]) - float(r["emitted_tok_s"])) < .001
    assert int(r["accepted"])+int(r["rejected"])==int(r["drafted"])
    assert int(r["drafted"]) == 0
    for prev, current in zip(calls,calls[1:]):
        assert int(prev["position"])+int(prev["emitted"]) == int(current["position"])
print(f"PASS: {len(expected)} tasks, {len(runs)} generation runs, 10 configurations, 60 samples, one word at a time, packing, shortcut, KV positions and generation accounting")
