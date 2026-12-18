#!/usr/bin/env python3
"""MMseqs2 clustering and Refiner consensus building pipeline for HiSINE.

Usage:
    mmseqs_cluster.py --input spans.fa --out-dir consensus_run \
                      [--tool-bin /path/to/bin] --threads 8 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parent / "build_consensus.py"
sys.path.insert(0, str(UPSTREAM.parent))
import build_consensus as bc  # noqa: E402

DNA = bc.DNA
COMP = bc.COMP
MEMBER_COLUMNS = bc.MEMBER_COLUMNS
FAMILY_COLUMNS = bc.FAMILY_COLUMNS
input_records = bc.input_records
write_fasta = bc.write_fasta
write_tsv = bc.write_tsv
atomic_json = bc.atomic_json
sha256_file = bc.sha256_file
refine_family = bc.refine_family
fasta_records = bc.fasta_records


def find_mmseqs(extra_path: str | None) -> str:
    candidates = []
    if extra_path:
        p = Path(extra_path)
        candidates.extend([p, p / "mmseqs", p / "bin" / "mmseqs"])
    candidates.append(Path(__file__).resolve().parent.parent / "bin" / "mmseqs" / "bin" / "mmseqs")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("mmseqs")
    if found:
        return found
    raise SystemExit("ERROR: mmseqs binary not found on PATH or --mmseqs-bin")


def run_mmseqs_cluster(
    mmseqs: str,
    input_fasta: Path,
    work_dir: Path,
    *,
    min_seq_id: float,
    coverage: float,
    cov_mode: int,
    cluster_mode: int,
    threads: int,
    dbtype: int = 2,
) -> tuple[Path, Path, Path]:
    """Invoke mmseqs easy-cluster and return (clusterTSV, repFASTA, all_seqs)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cluster_prefix = work_dir / "clust"
    res = subprocess.run(
        [
            mmseqs, "easy-cluster",
            str(input_fasta),
            str(cluster_prefix),
            str(work_dir),
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", str(cov_mode),
            "--cluster-mode", str(cluster_mode),
            "--threads", str(threads),
            "--dbtype", str(dbtype),   # 2 = nucleotides (mmseqs2 createdb dbtype)
        ],
        capture_output=True, text=True,
    )
    log_path = work_dir / "mmseqs.log"
    log_path.write_text(f"=== STDOUT ===\n{res.stdout}\n=== STDERR ===\n{res.stderr}\n=== EXIT {res.returncode} ===\n")
    if res.returncode != 0:
        raise SystemExit(f"mmseqs easy-cluster failed (exit {res.returncode}); see {log_path}")
    cluster_tsv = Path(str(cluster_prefix) + "_cluster.tsv")
    rep_fasta = Path(str(cluster_prefix) + "_rep_seq.fasta")
    all_seqs = Path(str(cluster_prefix) + "_all_seqs.fasta")
    for p in (cluster_tsv, rep_fasta, all_seqs):
        if not p.is_file():
            raise SystemExit(f"missing mmseqs artifact {p} (cwd={work_dir})")
    return cluster_tsv, rep_fasta, all_seqs


def parse_mmseqs_tsv(cluster_tsv: Path, records: dict) -> list[dict]:
    """Convert mmseqs cluster TSV into build_consensus.py group schema."""
    rep_to_members: dict[str, list[str]] = {}
    with open(cluster_tsv) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) != 2:
                raise ValueError(f"unexpected mmseqs cluster row: {line!r}")
            rep, member = cols
            rep_to_members.setdefault(rep, []).append(member)
    seen = set()
    groups = []
    for index, (rep, members) in enumerate(rep_to_members.items()):
        if rep not in records:
            raise ValueError(f"mmseqs reported unknown representative {rep}")
        for m in members:
            if m not in records:
                raise ValueError(f"mmseqs reported unknown member {m}")
            if m in seen:
                raise ValueError(f"mmseqs listed {m} twice")
            seen.add(m)
        g = {"index": index, "members": []}
        for m in members:
            g["members"].append({
                "sid": m,
                "representative": (m == rep),
                "orientation": "+",  # mmseqs --cov-mode 1 emits no orientation metadata
            })
        groups.append(g)
    missing = set(records) - seen
    if missing:
        raise ValueError(f"mmseqs output did not cover {len(missing)} inputs: {sorted(missing)[:5]}...")
    flattened = [m["sid"] for g in groups for m in g["members"]]
    if Counter(flattened) != Counter(records.keys()):
        raise ValueError("mmseqs cluster membership does not account for every input exactly once")
    for g in groups:
        if sum(m["representative"] for m in g["members"]) != 1:
            raise ValueError(f"group {g['index']} missing unique representative")
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input", required=True, type=Path)
    ap.add_argument("-o", "--out-dir", required=True, type=Path)
    ap.add_argument("--tool-bin", type=Path, default=None,
                    help="Optional directory containing mmseqs/Refiner binaries (default: search PATH and bundled postprocess/refiner)")
    ap.add_argument("--mmseqs-bin", type=Path, default=None)
    ap.add_argument("--mmseqs-workdir", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--memory-mb", type=int, default=8000)
    ap.add_argument("--min-seq-id", type=float, default=0.8)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--cov-mode", type=int, default=1)
    ap.add_argument("--cluster-mode", type=int, default=2)
    ap.add_argument("--dbtype", type=int, default=2,
                        help="mmseqs createdb dbtype: 0 auto, 1 aa, 2 nt (default 2)")
    ap.add_argument("--max-copies", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--singleton-policy", choices=["representative", "skip"], default="representative")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    args.input = args.input.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.tool_bin is not None:
        args.tool_bin = args.tool_bin.resolve()
    if args.mmseqs_workdir is None:
        args.mmseqs_workdir = Path("/tmp") / ("mmseqs_work_" + str(args.out_dir).replace("/", "_").lstrip("_"))
    args.mmseqs_workdir = args.mmseqs_workdir.resolve()
    if args.input == args.out_dir or args.out_dir in args.input.parents:
        raise ValueError("Input must be outside the output directory")
    if args.mmseqs_workdir == args.out_dir or args.out_dir in args.mmseqs_workdir.parents:
        raise ValueError("mmseqs-workdir must be outside the output directory")

    mmseqs = find_mmseqs(str(args.mmseqs_bin or args.tool_bin) if (args.mmseqs_bin or args.tool_bin) else None)
    print(f"[mmseqs] using {mmseqs}", flush=True)

    environment = dict(os.environ)
    bundled_refiner_dir = Path(__file__).resolve().parent / "refiner"
    extra_paths = [str(args.tool_bin)] if args.tool_bin is not None else []
    extra_paths.append(str(bundled_refiner_dir))
    environment["PATH"] = os.pathsep.join(extra_paths + [environment.get("PATH", "")])
    refiner = shutil.which("Refiner", path=environment["PATH"])
    if not refiner:
        raise SystemExit("Refiner binary not found on PATH or postprocess/refiner")

    input_hash = sha256_file(args.input)
    configuration = {
        "input_sha256": input_hash,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "input": str(args.input),
        "out_dir": str(args.out_dir),
        "tool_bin": str(args.tool_bin),
        "threads": args.threads,
        "jobs": args.jobs,
        "memory_mb": args.memory_mb,
        "min_seq_id": args.min_seq_id,
        "coverage": args.coverage,
        "cov_mode": args.cov_mode,
        "cluster_mode": args.cluster_mode,
        "dbtype": args.dbtype,
        "max_copies": args.max_copies,
        "seed": args.seed,
        "singleton_policy": args.singleton_policy,
        "cluster_engine": "mmseqs2",
    }
    root = args.out_dir
    manifest = root / "run_manifest.json"
    if root.exists() and any(root.iterdir()):
        if not args.resume or not manifest.exists():
            raise SystemExit(f"Output dir {root} is not empty and not in --resume")
        previous = json.loads(manifest.read_text())
        for key, value in configuration.items():
            if previous["configuration"].get(key) != value:
                raise SystemExit(f"Resume config mismatch on key={key}: previous={previous['configuration'].get(key)} new={value}")
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(manifest, {
        "configuration": configuration,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "tool_versions": {
            "mmseqs": _tool_version([mmseqs, "version"], environment),
            "refiner": _tool_version([refiner, "-help"], environment),
        },
    })

    records = input_records(args.input)
    normalized = root / "input_normalized.fasta"
    if not args.resume or not normalized.exists():
        write_fasta(normalized, ((sid, r["sequence"]) for sid, r in records.items()))
    write_tsv(
        root / "input_mapping.tsv",
        [{k: r[k] for k in ["safe_id", "original_id", "original_header", "length"]} for r in records.values()],
        ["safe_id", "original_id", "original_header", "length"],
    )

    cluster_marker = root / "clustering.done"
    cluster_tsv = root / "cluster_members.tsv"
    cluster_repf = root / "cluster_representatives.fasta"
    if args.resume and cluster_marker.exists() and cluster_tsv.exists() and cluster_repf.exists():
        groups = parse_mmseqs_tsv(cluster_tsv, records)
        print(f"[mmseqs] resume: reloaded {len(groups)} groups from {cluster_tsv}", flush=True)
    else:
        cluster_tsv_path, rep_fasta, all_seqs = run_mmseqs_cluster(
            mmseqs,
            normalized,
            args.mmseqs_workdir,
            min_seq_id=args.min_seq_id,
            coverage=args.coverage,
            cov_mode=args.cov_mode,
            cluster_mode=args.cluster_mode,
            threads=args.threads,
        )
        shutil.copy2(cluster_tsv_path, cluster_tsv)
        shutil.copy2(rep_fasta, cluster_repf)
        groups = parse_mmseqs_tsv(cluster_tsv, records)
        cluster_marker.write_text("mmseqs2 easy-cluster complete\n")
        with open(root / "cluster_log.txt", "w") as fh:
            fh.write(f"mmseqs2 easy-cluster, command: easy-cluster --min-seq-id {args.min_seq_id} -c {args.coverage} --cov-mode {args.cov_mode} --cluster-mode {args.cluster_mode} --threads {args.threads} --dbtype {args.dbtype}\n")
            fh.write(f"clusters: {len(groups)}; members total: {sum(len(g['members']) for g in groups)}; reps: {len(groups)}\n\n")
            for g in groups:
                fh.write(f"cluster_{g['index']:02d} ({sum(1 for _ in g['members'])} mems): "
                         + ", ".join(m["sid"] for m in g["members"]) + "\n")

    print(f"Input copies: {len(records)}; groups: {len(groups)}", flush=True)

    import concurrent.futures
    ns = types.SimpleNamespace(
        max_copies=args.max_copies,
        seed=args.seed,
        singleton_policy=args.singleton_policy,
        threads=args.threads,
        resume=args.resume,
    )
    all_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = {executor.submit(refine_family, g, records, ns, root, refiner, environment): g for g in groups}
        for future in concurrent.futures.as_completed(jobs):
            record = future.result()
            all_results.append(record)
            print(f"{record['family_id']}: {record['status']}, {record['n_input']} copies, "
                  f"{record['output_type']}, length={record['consensus_length']}", flush=True)

    all_results.sort(key=lambda r: r["cluster_index"])
    by_index = {r["cluster_index"]: r for r in all_results}
    membership = []
    for group in groups:
        result = by_index[group["index"]]
        selected = set(result["selected_ids"])
        for m in group["members"]:
            r = records[m["sid"]]
            membership.append({
                "family_id": result["family_id"],
                "safe_id": m["sid"],
                "original_id": r["original_id"],
                "original_header": r["original_header"],
                "length": r["length"],
                "orientation_to_representative": m["orientation"],
                "is_cluster_representative": int(m["representative"]),
                "selected_for_refiner": int(m["sid"] in selected and result["n_selected"] > 1),
            })
    write_tsv(root / "members.tsv", membership, MEMBER_COLUMNS)
    write_tsv(root / "families.tsv", [{k: r[k] for k in FAMILY_COLUMNS} for r in all_results], FAMILY_COLUMNS)

    consensuses = [(r["family_id"], next(fasta_records(r["consensus_raw"]))[1])
                   for r in all_results if r["status"] == "ok"]
    temporary = root / "consensus.fasta.tmp"
    write_fasta(temporary, consensuses)
    temporary.replace(root / "consensus.fasta")

    summary = {
        "input_fasta": str(args.input),
        "input_sha256": input_hash,
        "input_copies": len(records),
        "cluster_engine": "mmseqs2",
        "cluster_parameters": {
            "min_seq_id": args.min_seq_id,
            "coverage": args.coverage,
            "cov_mode": args.cov_mode,
            "cluster_mode": args.cluster_mode,
            "dbmode": 1,  # legacy key for back-compat (= dbtype=1 historically; we now use dbtype=2 nt)
            "dbtype": args.dbtype,
        },
        "clusters": len(groups),
        "cluster_sizes": [len(g["members"]) for g in groups],
        "families_total": len(all_results),
        "families_ok": sum(1 for r in all_results if r["status"] == "ok"),
        "families_error": sum(1 for r in all_results if r["status"] == "error"),
        "families_skipped_singleton": sum(1 for r in all_results if r["status"] == "skipped_singleton"),
        "consensus_sequences": len(consensuses),
        "outputs": {
            "consensus_fasta": str(root / "consensus.fasta"),
            "members_tsv": str(root / "members.tsv"),
            "families_tsv": str(root / "families.tsv"),
        },
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / "summary.json", summary)


def _tool_version(cmd, env):
    try:
        result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=20)
        return (result.stdout + result.stderr)[:4000]
    except Exception as exc:
        return f"<error: {exc}>"


if __name__ == "__main__":
    main()