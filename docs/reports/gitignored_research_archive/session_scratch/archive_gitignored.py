import re
import shutil
from pathlib import Path

ROOT = Path(r"D:\rover")
ARCHIVE = ROOT / "docs" / "reports" / "gitignored_research_archive"
TASKS_SRC = Path(r"C:\Users\shiva\.gemini\antigravity\brain\1a997838-3d20-454d-a3b8-e762bb924724\.system_generated\tasks")
SCRATCH_SRC = Path(r"C:\Users\shiva\.gemini\antigravity\brain\1a997838-3d20-454d-a3b8-e762bb924724\scratch")

# 1. Archive safe research files from .cache/tmp/
tmp_src = ROOT / ".cache" / "tmp"
tmp_dst = ARCHIVE / "dot_cache_tmp"
tmp_dst.mkdir(parents=True, exist_ok=True)
for name in ("e2_edits.py", "p712_check_contacts.py", "p712_learning_check.py"):
    p = tmp_src / name
    if p.is_file():
        shutil.copy2(p, tmp_dst / name)
e2_dir = tmp_src / "e2-smoke"
if e2_dir.is_dir():
    shutil.copytree(e2_dir, tmp_dst / "e2-smoke", dirs_exist_ok=True)

# 2. Archive session scratch helpers
scr_dst = ARCHIVE / "session_scratch"
scr_dst.mkdir(parents=True, exist_ok=True)
for p in SCRATCH_SRC.glob("*.py"):
    shutil.copy2(p, scr_dst / p.name)

# 3. Archive all 149 task logs with automated secret-pattern redaction safeguard
logs_dst = ROOT / "docs" / "reports" / "logs" / "all_session_task_logs"
logs_dst.mkdir(parents=True, exist_ok=True)
secret_pat = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{20,})")
redactions = 0
copied = 0
for src in sorted(TASKS_SRC.glob("*.log")):
    txt = src.read_text(encoding="utf-8", errors="replace")
    clean, n = secret_pat.subn("[REDACTED_TOKEN]", txt)
    redactions += n
    (logs_dst / src.name).write_text(clean, encoding="utf-8")
    copied += 1

print(f"ARCHIVED_TASK_LOGS={copied} REDACTIONS={redactions}")
