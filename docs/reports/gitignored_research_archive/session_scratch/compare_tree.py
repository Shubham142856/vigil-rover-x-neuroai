import hashlib
import json
from pathlib import Path

ROOT = Path(r"C:\Users\shiva\Downloads\rover\rover")
TREE_JSON = Path(r"C:\Users\shiva\.gemini\antigravity\brain\1a997838-3d20-454d-a3b8-e762bb924724\scratch\gh_tree.json")

data = json.loads(TREE_JSON.read_text(encoding="utf-8-sig"))
assert not data.get("truncated"), "Tree was truncated!"

blobs = {item["path"]: item for item in data["tree"] if item["type"] == "blob"}
submodules = [item for item in data["tree"] if item["type"] == "commit"]

def git_blob_sha(raw: bytes) -> str:
    header = f"blob {len(raw)}\0".encode("ascii")
    return hashlib.sha1(header + raw).hexdigest()

missing = []
differing = []
matching = []

for rel, item in sorted(blobs.items()):
    local_path = ROOT / rel
    if not local_path.exists():
        missing.append((rel, item.get("size", 0), item["sha"]))
    else:
        raw = local_path.read_bytes()
        sha_raw = git_blob_sha(raw)
        sha_lf = git_blob_sha(raw.replace(b"\r\n", b"\n"))
        if item["sha"] in (sha_raw, sha_lf):
            matching.append(rel)
        else:
            differing.append((rel, len(raw), item.get("size", 0), sha_raw, item["sha"]))

# Check local files not in GitHub (excluding ignored dirs)
IGNORED_TOP = {".cache", "data", "tmpl0xusv1f", ".venv", ".tools"}
local_only = []
for p in ROOT.rglob("*"):
    if p.is_dir():
        continue
    rel = p.relative_to(ROOT).as_posix()
    top = rel.split("/")[0]
    if top in IGNORED_TOP or "__pycache__" in rel or rel.startswith("references/EMD-LPLC2-GF-model/"):
        continue
    if rel not in blobs:
        local_only.append((rel, p.stat().st_size))

print(f"GitHub blobs: {len(blobs)}, submodules: {[s['path'] for s in submodules]}")
print(f"Matching: {len(matching)}")
print(f"Missing locally: {len(missing)}")
for rel, sz, _ in missing:
    print(f"  MISSING: {rel} ({sz} bytes)")
print(f"Differing content: {len(differing)}")
for rel, lsz, rsz, _, _ in differing:
    print(f"  DIFF: {rel} (local={lsz} bytes, github={rsz} bytes)")
print(f"Local-only (non-ignored): {len(local_only)}")
for rel, sz in local_only[:50]:
    print(f"  LOCAL_ONLY: {rel} ({sz} bytes)")
if len(local_only) > 50:
    print(f"  ... and {len(local_only) - 50} more")
