"""Generate event-counter-labelled approach and turn branches for a small Kaggle pilot."""
import json
from pathlib import Path
from p69_targeted_dataset import generate_p69_dataset


if __name__ == "__main__":
    families = ["close_static", "close_occluded_hazard", "post_sweep", "shelf_clear", "open_rover"]
    splits = {}
    for split, start, count in (("train", 71000, 20), ("val", 72000, 5), ("test", 73000, 10)):
        splits[split] = [(families[i % len(families)], "none", start + i) for i in range(count)]
    root = Path("runs/p699-pilot/branches")
    manifest = generate_p69_dataset(root, splits, None, 0.0, workers=3)
    manifest["untouched_test_families"] = []
    manifest["split_design"] = "Disjoint world seeds within the same five families."
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
