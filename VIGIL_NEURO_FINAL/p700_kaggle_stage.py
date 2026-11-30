"""Assemble the Kaggle dataset folder for the P7.0 closed-loop utility fine-tune."""
import hashlib
import json
import shutil
from pathlib import Path

OUT = Path("runs/p700-threat-loop/upload")
SOURCES = {
    "frozen.npz": Path("runs/p699-pilot/gpu/pilot_weights.npz"),  # frozen reference checkpoint
    "train_p69_gpu.py": Path("runs/p699-pilot/upload/train_p69_gpu.py"),
    "train.npz": Path("runs/p700-threat-loop/labels/train.npz"),
    "val.npz": Path("runs/p700-threat-loop/labels/val.npz"),
    "prior_train.npz": Path("runs/p699-pilot/branches/train.npz"),
    "prior_val.npz": Path("runs/p699-pilot/branches/val.npz"),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, src in SOURCES.items():
        shutil.copyfile(src, OUT / name)
        hashes[name] = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "Vigil Rover X P700 Utility Input",
        "id": "shubhamraikwar142/vigil-rover-x-p700-utility-input",
        "licenses": [{"name": "other"}]}))
    (OUT.parent / "upload_hashes.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(hashes, indent=2))
