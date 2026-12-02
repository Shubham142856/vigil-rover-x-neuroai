"""Archive simulator research sources and distinguish missing motion telemetry."""
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def archive_source(out):
    """Make a HEAD-relative patch including untracked research code using a private index."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp).resolve() / "index"))

        def git(*args, data=None):
            return subprocess.run(["git", *args], cwd=ROOT, env=env, input=data,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout

        git("read-tree", "HEAD")
        git("add", "-A", "--", ":(glob)VIGIL_NEURO_FINAL/*.py", "docs/design/G41_EXECUTION_HANDOFF.md")
        git("add", "-f", "--", "runs/e4-g4-0/novel_4_manifest.json",
            "runs/e4-g4-0/capability_suite_manifest.json", "runs/g41-source-snapshots")
        patch_data = git("diff", "--cached", "--binary", "HEAD")
        git("read-tree", "HEAD")
        git("apply", "--cached", "--check", "-", data=patch_data)
        (out / "source_diff.patch").write_bytes(patch_data)
        (out / "head.txt").write_bytes(git("rev-parse", "HEAD"))


def bio_channels(vision, source_capture):
    values = vision.get("spatial_bio_13") if source_capture is not None else None
    return None if values is None else [float(v) for v in values]
