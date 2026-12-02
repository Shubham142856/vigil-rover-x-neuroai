import json
import shutil
from pathlib import Path

LOG_DIR = Path(r"C:\Users\shiva\.gemini\antigravity\brain\1a997838-3d20-454d-a3b8-e762bb924724\.system_generated\logs")
TASK_DIR = Path(r"C:\Users\shiva\.gemini\antigravity\brain\1a997838-3d20-454d-a3b8-e762bb924724\.system_generated\tasks")
OUT_DOCS = Path(r"D:\rover\docs\reports")
OUT_LOGS = OUT_DOCS / "logs"
OUT_DOCS.mkdir(parents=True, exist_ok=True)
OUT_LOGS.mkdir(parents=True, exist_ok=True)

compact = (LOG_DIR / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
full = (LOG_DIR / "transcript_full.jsonl").read_text(encoding="utf-8").splitlines()

qa_lines = [
    "# VIGIL Rover X — Chronological Session User Requests & Assistant Answers\n",
    "Generated strictly from verified conversation `USER_INPUT` and visible `PLANNER_RESPONSE` entries.\n",
]

for idx, line in enumerate(compact):
    obj = json.loads(line)
    t = obj.get("type")
    if t not in ("USER_INPUT", "PLANNER_RESPONSE"):
        continue
    if obj.get("truncated_fields") and idx < len(full):
        obj = json.loads(full[idx])
    content = str(obj.get("content") or "").strip()
    if not content:
        continue
    if "<SYSTEM_MESSAGE>" in content:
        continue
    ts = obj.get("created_at", "")
    step = obj.get("step_index", idx)
    if t == "USER_INPUT":
        qa_lines.append(f"## User Request (step {step}, {ts})\n")
        qa_lines.append(content + "\n")
    else:
        qa_lines.append(f"### Assistant Answer (step {step}, {ts})\n")
        qa_lines.append(content + "\n")

(OUT_DOCS / "SESSION_QA_ARCHIVE.md").write_text("\n".join(qa_lines), encoding="utf-8")

# Copy clean verified test and experiment logs
shutil.copy2(r"D:\rover\runs\e4-bio-crossing-20261203-020200\logs\full_unittest.log", OUT_LOGS / "unittest_207_full_suite.log")
shutil.copy2(r"D:\rover\runs\crossing-recovery-20261203-010821\corrected_runner\unittest.log", OUT_LOGS / "unittest_202_codex_corrected_runner.log")
for tid, dest in (("task-2571.log", "bio_crossing_train_2571.log"), ("task-2613.log", "bio_crossing_eval_2613.log")):
    src = TASK_DIR / tid
    if src.is_file():
        shutil.copy2(src, OUT_LOGS / dest)

bio_sha = json.loads(Path(r"D:\rover\runs\e4-bio-crossing-20261203-020200\SHA256.json").read_text(encoding="utf-8"))
g41_sha = json.loads(Path(r"D:\rover\runs\g41-20261203-004000\SHA256.json").read_text(encoding="utf-8"))
print(f"QA_LINES={len(qa_lines)} BIO_SHA_COUNT={len(bio_sha)} G41_SHA_COUNT={len(g41_sha)}")
