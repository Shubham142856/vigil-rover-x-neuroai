import gzip
import json
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parent
rows = json.loads((out / "learned_probe.json").read_text())
paired = {}
for r in rows:
    paired.setdefault((r["pair_id"], r["variant"]), {})[r["condition"]] = r
assert len(rows) == 60 and len(paired) == 30
counts = Counter()
families = {}
for arms in paired.values():
    t, f = arms["trained"], arms["flat"]
    key = f'{t["model"]}-{t["seed"]}-{t["variant"]}.json.gz'
    with gzip.open(out.parent / "e4-g0-corrected" / key, "rt") as stream:
        original = json.load(stream)["ordinary"]
    counts["matched_prior_trained_actions"] += t["actions"] == original["actions"]
    counts["changed_actions"] += t["actions"] != f["actions"]
    counts["trained_only_goals"] += t["goal"] and not f["goal"]
    counts["flat_only_goals"] += f["goal"] and not t["goal"]
    family = families.setdefault(t["family"], Counter())
    for row in (t, f):
        label = row["condition"]
        counts[label + "_goals"] += row["goal"]
        counts[label + "_contacts"] += row["collisions"]
        counts[label + "_calls"] += row["prediction_calls"]
        family[label + "_goals"] += row["goal"]
timing = json.loads((out / "capability_timing_50ms_serial.json").read_text())
report = dict(episodes=len(paired), counts=counts, families=families,
              serial_ticks=sum(r["ticks"] for r in timing),
              missed=sum(r["missed_50ms"] for r in timing),
              peak_ms=max(r["max_total_ms"] for r in timing))
(out / "evaluation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
