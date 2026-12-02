# `.gitignore` Changes & Laptop Fetch/Conflict Guide

When fetching `origin/main` (`https://github.com/Shubham142856/vigil-rover-x-neuroai.git`) onto an older local clone at commit `bf48616` (such as `c:\Users\shiva\Downloads\rover\rover`), check these differences before merging:

## 1. What Changed in `.gitignore` (`bf48616` → `HEAD`)
- `bf48616` ignored `.venv/` and `.tools/*` (except `!.tools/kaggle-pilot.ps1`).
- Commits prior to E.4 (`batch 1/16 .. batch 16/16` ending at `3ec8e0d`) committed `.tools/rover-env/` so the Python runtime travels with the repository and updated `.gitignore` to ignore only:
  - `.tools/antigravity/`
  - `.tools/profile/`
  - `.cache/`
  - `.claude/*` (except `!.claude/settings.local.json`)
  - `tmpl0xusv1f/`
  - `data/**/*.part`, `data/**/*.tmp`, `__pycache__/`, `*.py[cod]`, OS/temp files

## 2. Why `.cache/conda-pkgs/` Is Kept Ignored & How Ignored Research Artifacts Were Archived
- Binary conda tarballs inside `.cache/conda-pkgs/` (e.g., `mkl-2026.2.1-*.conda` at `112.42 MB` > GitHub's `100 MB` file limit), `.tools/antigravity/`, `.tools/profile/`, and `__pycache__/` stay excluded by `.gitignore`.
- Every `.gitignore`-excluded research script/smoke file from `D:\rover\.cache\tmp\` (`e2_edits.py`, `p712_check_contacts.py`, `p712_learning_check.py`, and `e2-smoke/`), session scratch scripts, and all `149` task execution logs (`all_session_task_logs/`) were archived cleanly under `docs/reports/gitignored_research_archive/` and `docs/reports/logs/` and pushed to `origin/main`.

## 3. Safe Laptop Fetch & Conflict Inspection Commands
Run these on your laptop inside your clone first so nothing locally is overwritten uninspected:
```powershell
git fetch origin
git status --short
git diff --name-status HEAD..origin/main
git diff HEAD..origin/main -- .gitignore .gitmodules
```
If your laptop clone already has an untracked `.tools/rover-env/`, `.tools/Library/`, or `.tools/mamba/` created by `setup-env.ps1`, rename or back up that local folder (or stash local edits) before merging `origin/main`, because `origin/main` now tracks `.tools/rover-env/`:
```powershell
# Inspect whether untracked local .tools/ collides with incoming tracked files in origin/main
git ls-tree -r --name-only origin/main .tools/ | Select-Object -First 20
# Clean merge once local collisions (if any) are backed up:
git merge origin/main
```
