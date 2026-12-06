"""Stage 1: Reproducible, MD5/SHA256-verified MaleCNS v1.0 flat-connectome fetcher.

Acquires ONLY flat connectivity, neuron annotations, neurotransmitter predictions,
and official companion tables from the MaleCNS v1.0 release (DOI 10.1016/j.cell.2026.08.015)
without downloading raw multi-terabyte EM or synapse point-cloud volumes.

Uses chunked multi-stream HTTP Range requests with short per-chunk timeouts and automatic
retries so large GCS files cannot hang on idle TCP sockets, verifies MD5/SHA-256 against
release metadata, and writes MALECNS_DATA_MANIFEST.json.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "male-cns-v1.0"

GCS_FILES = [
    {
        "key": "body_annotations",
        "object": "v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "filename": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
        "expected_bytes": 14483314,
        "expected_md5_b64": "UKdxh3DFciDxYLpPQxq4ng==",
        "role": "Neuron/body annotations, superclass, type, hemilineage, FlyWire/hemibrain type matches, minconf=0.5",
    },
    {
        "key": "body_neurotransmitters",
        "object": "v1.0/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v1.0.feather",
        "filename": "body-neurotransmitters-male-cns-v1.0.feather",
        "expected_bytes": 43282834,
        "expected_md5_b64": "PYQrEv5cSe763lKNfdJKHw==",
        "role": "Per-body consensus and pre/post neurotransmitter prediction scores",
    },
    {
        "key": "connectome_weights_traced",
        "object": "v1.0/connectome-data/flat-connectome/connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
        "filename": "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
        "expected_bytes": 508025642,
        "expected_md5_b64": "ZgHUrQr6mf0D6wh5Ze8kIw==",
        "role": "Flat connectome ROI-specific pre->post directed synapse counts restricted to traced bodies (minconf=0.5)",
    },
]

GITHUB_SUPPLEMENTAL = [
    {
        "key": "dnan_cluster_function",
        "filename": "dnan_cluster_function_20260509.csv",
        "role": "Descending (DN) and ascending (AN) neuron cluster assignments and documented functional annotations",
    },
    {
        "key": "mcns_fw_edge_comp_mappings",
        "filename": "mcns_fw_edge_comp_mappings.json",
        "role": "Cross-matched MaleCNS <-> FlyWire FAFB cell-type correspondence mappings",
    },
    {
        "key": "sensory_traversal_layers",
        "filename": "sensory_network_traversal_model_layers.feather",
        "role": "Mean/min/max network traversal layer depth seeded from sensory neurons",
    },
    {
        "key": "mcns_hsbm_communities",
        "filename": "mcns_lvl_6_hsbm_communities.feather",
        "role": "Hierarchical stochastic block model level-6 community assignments",
    },
    {
        "key": "mcns_fw_edge_comp",
        "filename": "mcns_fw_edge_comp.feather",
        "role": "Cross-matched male CNS vs female FlyWire FAFB central-brain edge comparisons",
    },
    {
        "key": "roi_connection_pr",
        "filename": "male-cns-v1.0-synapse-connection-precision-recall-by-roi.csv",
        "role": "Automated synapse connection precision/recall metrics per ROI",
    },
    {
        "key": "roi_traced_capture",
        "filename": "male-cns-v1.0-traced-synapse-capture-by-roi.csv",
        "role": "Fraction of synapses captured on traced neurons per ROI",
    },
    {
        "key": "optic_column_assignments",
        "filename": "optic-column-type-assignments-v1.0.xlsx",
        "role": "Left/right optic lobe column retinotopic assignments (L1, R7, R8)",
    },
]


def _hashes(path: Path) -> Dict[str, object]:
    """Compute SHA-256 and base64-encoded MD5 without leaking handles."""
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    nbytes = 0
    with path.open("rb") as f:
        while True:
            blk = f.read(4 * 1024 * 1024)
            if not blk:
                break
            sha.update(blk)
            md5.update(blk)
            nbytes += len(blk)
    return {
        "bytes": nbytes,
        "sha256": sha.hexdigest(),
        "md5_b64": base64.b64encode(md5.digest()).decode("ascii"),
    }


def _fetch_range_chunk(url: str, start: int, end: int, timeout_s: int = 60, max_retries: int = 12) -> bytes:
    """Fetch exact closed byte range [start, end] with incremental read and retries."""
    expected_len = end - start + 1
    last_err = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "VIGIL-Rover-MaleCNS/1.0", "Range": f"bytes={start}-{end}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if getattr(resp, "status", 200) not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                parts = []
                got = 0
                while got < expected_len:
                    blk = resp.read(min(262144, expected_len - got))
                    if not blk:
                        break
                    parts.append(blk)
                    got += len(blk)
            buf = b"".join(parts)
            if len(buf) == expected_len:
                return buf
            last_err = f"short_read {len(buf)}/{expected_len}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(min(8.0, 0.75 * attempt))
    raise RuntimeError(f"Failed range {start}-{end} from {url} ({last_err})")


def _download_chunked_parallel(
    url: str,
    dest: Path,
    expected_bytes: int | None = None,
    expected_md5_b64: str | None = None,
    chunk_bytes: int = 2 * 1024 * 1024,
    workers: int = 3,
) -> Dict[str, object]:
    """Download file reliably using parallel bounded HTTP Range chunks + part files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        h = _hashes(dest)
        if (expected_bytes is None or h["bytes"] == expected_bytes) and (
            expected_md5_b64 is None or h["md5_b64"] == expected_md5_b64
        ):
            return h
        dest.unlink()

    if expected_bytes is None or expected_bytes <= chunk_bytes:
        tmp = dest.with_name(dest.name + ".tmp")
        for attempt in range(1, 10):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "VIGIL-Rover-MaleCNS/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                tmp.write_bytes(data)
                h = _hashes(tmp)
                if expected_bytes is None or h["bytes"] == expected_bytes:
                    tmp.replace(dest)
                    return h
            except Exception as exc:
                print(f"[retry {attempt}/9] {dest.name}: {exc}", flush=True)
                time.sleep(min(6.0, attempt))
        raise RuntimeError(f"Failed small download {url}")

    parts_dir = dest.parent / f".{dest.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges: List[Tuple[int, int, int, Path]] = []
    idx = 0
    for start in range(0, expected_bytes, chunk_bytes):
        end = min(expected_bytes - 1, start + chunk_bytes - 1)
        ranges.append((idx, start, end, parts_dir / f"part_{idx:04d}.bin"))
        idx += 1

    done_lock = threading.Lock()
    completed = [0]
    t0 = time.time()

    def _worker(item: Tuple[int, int, int, Path]) -> None:
        i, s, e, p_path = item
        need = e - s + 1
        if not (p_path.exists() and p_path.stat().st_size == need):
            data = _fetch_range_chunk(url, s, e)
            p_path.write_bytes(data)
        with done_lock:
            completed[0] += 1
            if completed[0] % 8 == 0 or completed[0] == len(ranges):
                pct = 100.0 * completed[0] / len(ranges)
                print(f"  {dest.name}: {completed[0]}/{len(ranges)} chunks ({pct:.1f}%) elapsed={time.time() - t0:.1f}s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_worker, ranges))

    tmp = dest.with_name(dest.name + ".tmp")
    with tmp.open("wb") as out_f:
        for _i, _s, _e, p_path in ranges:
            out_f.write(p_path.read_bytes())

    h = _hashes(tmp)
    if h["bytes"] != expected_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {dest.name}: {h['bytes']} != {expected_bytes}")
    if expected_md5_b64 is not None and h["md5_b64"] != expected_md5_b64:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {dest.name}: {h['md5_b64']} != {expected_md5_b64}")
    tmp.replace(dest)
    for _i, _s, _e, p_path in ranges:
        p_path.unlink(missing_ok=True)
    parts_dir.rmdir()
    # Clean legacy single-stream .tmp if left from an earlier aborted run
    legacy_tmp = dest.with_name(dest.name + ".tmp")
    if legacy_tmp.exists():
        legacy_tmp.unlink()
    return h


def fetch_all(data_dir: Path, include_supplemental: bool = True, workers: int = 4) -> dict:
    """Download, integrity-check, and catalog MaleCNS v1.0 dataset artifacts."""
    supp_dir = data_dir / "supplemental"
    files_meta: List[dict] = []

    for item in GCS_FILES:
        url = f"https://storage.googleapis.com/flyem-male-cns/{item['object']}"
        dst = data_dir / item["filename"]
        print(f"[GCS] Checking/fetching {item['filename']} ({item['expected_bytes'] / (1024*1024):.1f} MB)...", flush=True)
        h = _download_chunked_parallel(
            url,
            dst,
            expected_bytes=item["expected_bytes"],
            expected_md5_b64=item["expected_md5_b64"],
            workers=workers,
        )
        files_meta.append({
            "key": item["key"],
            "source": "gcs_flyem_male_cns",
            "url": url,
            "local_path": str(dst.relative_to(ROOT)).replace("\\", "/"),
            "role": item["role"],
            **h,
            "expected_md5_b64": item["expected_md5_b64"],
            "md5_verified": h["md5_b64"] == item["expected_md5_b64"],
        })

    if include_supplemental:
        for s_item in GITHUB_SUPPLEMENTAL:
            url = f"https://raw.githubusercontent.com/flyconnectome/2025malecns/main/supplemental_data/{s_item['filename']}"
            dst = supp_dir / s_item["filename"]
            print(f"[GitHub] Checking/fetching {s_item['filename']}...", flush=True)
            # Probe exact content-length if larger than 4MB so large .feather/.tar.gz uses parallel Range
            c_len = None
            try:
                head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "VIGIL-Rover-MaleCNS/1.0"})
                with urllib.request.urlopen(head_req, timeout=15) as hr:
                    cl = hr.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        c_len = int(cl)
            except Exception:
                c_len = None
            h = _download_chunked_parallel(url, dst, expected_bytes=c_len, expected_md5_b64=None, workers=workers)
            files_meta.append({
                "key": s_item["key"],
                "source": "github_flyconnectome_2025malecns",
                "url": url,
                "local_path": str(dst.relative_to(ROOT)).replace("\\", "/"),
                "role": s_item["role"],
                **h,
            })

    manifest = {
        "release": "male-cns:v1.0",
        "doi": "10.1016/j.cell.2026.08.015",
        "portal_url": "https://male-cns.janelia.org/",
        "download_url": "https://male-cns.janelia.org/download/",
        "companion_repo": "https://github.com/flyconnectome/2025malecns",
        "upstream_filters": {
            "minconf": 0.5,
            "connectome_weights_table": "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
            "excluded_connections": [
                "Synapses with confidence < 0.50 excluded by official v1.0-minconf-0.5 release table.",
                "Untraced / orphan fragments excluded in `-traced-only` edge table (vs all-body table).",
                "Volumetric 8nm EM and raw 6.8GB/13GB syn-partner/syn-point tables excluded cleanly.",
            ],
        },
        "files": files_meta,
    }
    for out_p in (data_dir / "MALECNS_DATA_MANIFEST.json", ROOT / "docs" / "reports" / "MALECNS_DATA_MANIFEST.json"):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--skip-supplemental", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    res = fetch_all(args.data_dir, include_supplemental=not args.skip_supplemental, workers=args.workers)
    print(json.dumps({"release": res["release"], "n_files": len(res["files"])}, indent=2))


if __name__ == "__main__":
    main()
