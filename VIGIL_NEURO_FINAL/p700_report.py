"""Summarise P7.0 paired results: reference vs threat-loop limit vs retrained utility heads."""
import json
from pathlib import Path

ROOT = Path("runs/p700-threat-loop")
KEYS = ("body_collisions", "collision_free_goal_completion", "permanent_stall")


def tally(rows, get=lambda r: r):
    out = {k: sum(int(get(r)[k]) for r in rows) for k in KEYS}
    out["mean_dist_m"] = round(sum(get(r)["dist_m"] for r in rows) / len(rows), 3)
    out["n"] = len(rows)
    return out


def main():
    lim6 = json.loads((ROOT / "dev_limit6.json").read_text())
    gpu = json.loads((ROOT / "dev_limit6_gpu.json").read_text())
    groups = {"original_18": slice(0, 18), "fresh_forklift_4": slice(18, 22), "fresh_chicane_4": slice(22, 26)}
    report = {"dev": {}}
    for name, sl in groups.items():
        report["dev"][name] = dict(reference=tally(gpu[sl], lambda r: r["baseline"]),
                                   threat_limit=tally(lim6[sl]), threat_limit_retrained=tally(gpu[sl]))
    report["dev_changes_vs_limit_only"] = [
        dict(scenario=b["scenario"], seed=b["seed"], **{k: (a[k], b[k]) for k in KEYS},
             dist=(round(a["dist_m"], 3), round(b["dist_m"], 3)))
        for a, b in zip(lim6, gpu)
        if any(a[k] != b[k] for k in KEYS) or abs(a["dist_m"] - b["dist_m"]) > 0.02]
    ref, new = [json.loads((ROOT / f"holdout_limit6_{t}.json").read_text()) for t in ("ref", "gpu")]
    report["holdout"] = {
        "reference_ckpt_no_limit": tally([r for r in ref if r["limit"] == 0]),
        "reference_ckpt_limit6": tally([r for r in ref if r["limit"] == 6]),
        "retrained_no_limit": tally([r for r in new if r["limit"] == 0]),
        "retrained_limit6": tally([r for r in new if r["limit"] == 6]),
        "layouts": [r["layout"] for r in ref if r["limit"] == 0],
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "holdout"} | {
        "holdout": {k: v for k, v in report["holdout"].items() if k != "layouts"}}, indent=1))


if __name__ == "__main__":
    main()
