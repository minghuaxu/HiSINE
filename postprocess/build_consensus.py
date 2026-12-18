#!/usr/bin/env python3
"""Build a repeat consensus library from genomic-copy FASTA using CD-HIT/Refiner."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DNA = set("ACGTRYSWKMBDHVN")
COMP = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
DEFAULT_TOOL_BIN = Path(os.environ.get(
    "HISINE_TOOL_BIN", str(Path(__file__).resolve().parent/"refiner_supported_v1/bin")))
FAMILY_COLUMNS = [
    "family_id", "cluster_index", "n_input", "n_selected", "n_refined", "output_type",
    "status", "consensus_length", "input_min_length", "input_median_length",
    "input_max_length", "avg_kimura", "alignment_sequences", "alignment_columns",
    "low_support_consensus_columns", "warnings", "elapsed_seconds", "error",
    "members_fasta", "consensus_raw", "alignment_file", "column_support_file", "log_file",
]
MEMBER_COLUMNS = ["family_id", "safe_id", "original_id", "original_header", "length",
                  "orientation_to_representative", "is_cluster_representative", "selected_for_refiner"]


def fasta_records(path):
    header, parts = None, []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts).upper()
                header, parts = line[1:].strip(), []
                if not header:
                    raise ValueError("Empty FASTA header")
            else:
                if header is None:
                    raise ValueError("Sequence before first FASTA header")
                parts.append("".join(line.split()))
    if header is not None:
        yield header, "".join(parts).upper()


def input_records(path):
    result, seen = {}, set()
    for index, (header, seq) in enumerate(fasta_records(path), 1):
        original = header.split()[0]
        if original in seen:
            raise ValueError(f"Duplicate FASTA identifier: {original}")
        if not seq or set(seq) - DNA:
            raise ValueError(f"Empty or invalid DNA sequence: {original}")
        seen.add(original)
        sid = f"S{index:09d}"
        result[sid] = {"safe_id": sid, "original_id": original, "original_header": header,
                       "sequence": seq, "length": len(seq)}
    if not result:
        raise ValueError("Input FASTA contains no records")
    return result


def write_fasta(path, records):
    with open(path, "w") as handle:
        for name, seq in records:
            handle.write(f">{name}\n")
            for start in range(0, len(seq), 80):
                handle.write(seq[start:start+80]+"\n")


def write_tsv(path, rows, columns):
    temporary = Path(str(path)+".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def atomic_json(path, data):
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_clusters(path, records, unclustered_max_length=0):
    groups, group = [], None
    with open(path) as handle:
        for line in handle:
            if line.startswith(">Cluster"):
                group = {"index": int(line.split()[-1]), "members": []}
                groups.append(group)
                continue
            match = re.search(r">([^\s]+?)\.\.\.", line)
            if not match or group is None:
                raise ValueError(f"Cannot parse CD-HIT cluster line: {line.strip()}")
            sid = match.group(1)
            if sid not in records:
                raise ValueError(f"CD-HIT returned an unknown identifier: {sid}")
            representative = line.rstrip().endswith("*")
            # -G 0 can include coordinates before the strand, e.g. at 180:1:1:180/-/99%.
            direction = re.search(r"(?:at\s+|/)([+-])/", line)
            if not representative and direction is None:
                raise ValueError(f"Cannot determine member orientation from CD-HIT line: {line.strip()}")
            group["members"].append({"sid": sid, "representative": representative,
                                     "orientation": direction.group(1) if direction else "+"})
    flattened = [m["sid"] for g in groups for m in g["members"]]
    missing = set(records)-set(flattened)
    for sid in sorted(missing):
        if unclustered_max_length and records[sid]["length"] <= unclustered_max_length:
            next_index = max((g["index"] for g in groups),default=-1)+1
            groups.append({"index":next_index,"members":[{"sid":sid,"representative":True,"orientation":"+"}]})
        else:
            raise ValueError("CD-HIT membership does not account for every input exactly once")
    flattened = [m["sid"] for g in groups for m in g["members"]]
    if Counter(flattened) != Counter(records.keys()):
        raise ValueError("CD-HIT membership does not account for every input exactly once")
    if any(sum(m["representative"] for m in g["members"]) != 1 for g in groups):
        raise ValueError("Each CD-HIT cluster must have exactly one representative")
    return groups


def select_members(group, limit, seed):
    members = group["members"]
    if len(members) <= limit:
        return members
    rep = next(m for m in members if m["representative"])
    others = [m for m in members if m is not rep]
    others.sort(key=lambda m: hashlib.sha256(f"{seed}:{group['index']}:{m['sid']}".encode()).digest())
    return [rep] + others[:limit-1]


def command_to_log(command, log, cwd, environment):
    with open(log, "w") as handle:
        handle.write("COMMAND "+json.dumps(command)+"\n")
        handle.flush()
        result = subprocess.run(command, cwd=cwd, env=environment, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Exit {result.returncode}; see {log}")


def stockholms(path):
    rows, rf = {}, []
    with open(path) as handle:
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            if fields[:2] == ["#=GC", "RF"] and len(fields) >= 3:
                rf.append(fields[2])
            elif not line.startswith("#") and fields[0] != "//" and len(fields) >= 2:
                rows[fields[0]] = rows.get(fields[0], "")+fields[1].upper()
    if not rows:
        raise ValueError(f"No alignment rows in {path}")
    lengths = {len(seq) for seq in rows.values()}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent Stockholm row lengths in {path}")
    rf = "".join(rf).upper()
    if rf and len(rf) != next(iter(lengths)):
        raise ValueError(f"Inconsistent Stockholm RF length in {path}")
    return rows, rf


def support_table(stk, output):
    """Record internal gaps separately from missing terminal alignment coverage."""
    rows, rf = stockholms(stk)
    sequences = list(rows.values())
    ncols, nseq = len(sequences[0]), len(sequences)
    spans = []
    for seq in sequences:
        observed = [i for i, base in enumerate(seq) if base not in "-."]
        spans.append((observed[0], observed[-1]) if observed else (-1, -1))
    columns = ["alignment_column", "consensus_position", "consensus_base", "n_sequences",
               "observed_bases", "ACGT_bases", "A", "C", "G", "T", "ambiguous_bases",
               "internal_gap", "terminal_missing", "majority_ACGT_fraction"]
    pos, low_support = 0, 0
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for index in range(ncols):
            counts = Counter(seq[index] for seq in sequences)
            observed = sum(v for k, v in counts.items() if k not in "-.")
            acgt = sum(counts[b] for b in "ACGT")
            internal = sum(seq[index] in "-." and left <= index <= right and left >= 0
                           for seq, (left, right) in zip(sequences, spans))
            consensus_base = rf[index] if rf else ""
            consensus_position = ""
            if consensus_base and consensus_base not in "-.":
                pos += 1
                consensus_position = pos
                if observed < 2:
                    low_support += 1
            writer.writerow({
                "alignment_column": index+1, "consensus_position": consensus_position,
                "consensus_base": consensus_base, "n_sequences": nseq,
                "observed_bases": observed, "ACGT_bases": acgt,
                **{b: counts[b] for b in "ACGT"}, "ambiguous_bases": observed-acgt,
                "internal_gap": internal, "terminal_missing": nseq-observed-internal,
                "majority_ACGT_fraction": max((counts[b] for b in "ACGT"), default=0)/acgt if acgt else "",
            })
    return nseq, ncols, low_support


def refine_family(group, records, args, root, refiner, environment):
    family = f"SINECONS_{group['index']+1:06d}"
    folder = root/"families"/family
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder/"record.json"
    if args.resume and record_path.exists():
        existing = json.loads(record_path.read_text())
        if existing["status"] in {"ok", "skipped_singleton"}:
            required = [Path(existing["consensus_raw"])] if existing["status"] == "ok" else []
            if all(p.is_file() for p in required):
                return existing
    start = time.monotonic()
    selected = select_members(group, args.max_copies, args.seed)
    selected_ids = {m["sid"] for m in selected}
    member_fa = folder/"members.fasta"
    lengths = [records[m["sid"]]["length"] for m in group["members"]]
    record = dict.fromkeys(FAMILY_COLUMNS, "")
    record.update(family_id=family, cluster_index=group["index"], n_input=len(lengths),
                  n_selected=len(selected), input_min_length=min(lengths),
                  input_median_length=statistics.median(lengths), input_max_length=max(lengths),
                  members_fasta=str(member_fa), log_file=str(folder/"refiner.log"))
    record["selected_ids"] = sorted(selected_ids)
    warnings = []
    if len(selected) < len(lengths):
        warnings.append("subsampled_large_cluster")
    write_fasta(member_fa, ((m["sid"], records[m["sid"]]["sequence"] if m["orientation"] == "+"
                           else records[m["sid"]]["sequence"].translate(COMP)[::-1]) for m in selected))
    (folder/"all_member_ids.txt").write_text("".join(m["sid"]+"\n" for m in group["members"]))
    try:
        if len(selected) == 1:
            if args.singleton_policy == "skip":
                record.update(status="skipped_singleton", output_type="none", n_refined=0)
                warnings.append("cannot_reconstruct_consensus_from_one_copy")
            else:
                raw = folder/"representative.fasta"
                seq = next(fasta_records(member_fa))[1]
                write_fasta(raw, [(family, seq)])
                record.update(status="ok", output_type="singleton_representative", n_refined=1,
                              consensus_raw=str(raw), consensus_length=len(seq))
                warnings.append("one_copy_representative_not_multi_copy_consensus")
        else:
            command = [refiner, "-threads", str(args.threads), "-name", family, str(member_fa)]
            command_to_log(command, Path(record["log_file"]), folder, environment)
            raw, stk = Path(str(member_fa)+".refiner_cons"), Path(str(member_fa)+".refiner.stk")
            parsed = list(fasta_records(raw))
            if len(parsed) != 1 or not parsed[0][1] or set(parsed[0][1])-DNA:
                raise ValueError("Refiner did not produce exactly one valid DNA consensus")
            header, seq = parsed[0]
            count = re.search(r"Final Multiple Alignment Size\s*=\s*(\d+)", header)
            kimura = re.search(r"Avg Kimura\s*=\s*([\d.]+)", header)
            support = folder/"column_support.tsv"
            nseq, ncols, low = support_table(stk, support)
            refined_count = int(count.group(1)) if count else nseq
            kind = "refiner_consensus" if refined_count >= 2 else "single_supported_copy"
            if refined_count < 2:
                warnings.append("only_one_copy_supported_final_alignment")
            if refined_count < len(selected):
                warnings.append("some_selected_copies_not_in_final_alignment")
            if low:
                warnings.append("some_consensus_columns_supported_by_fewer_than_two_copies")
            if len(seq) < min(lengths) or len(seq) > max(lengths):
                warnings.append("consensus_length_outside_input_length_range")
            record.update(status="ok", output_type=kind, n_refined=refined_count,
                          consensus_raw=str(raw), consensus_length=len(seq),
                          avg_kimura=kimura.group(1) if kimura else "", alignment_file=str(stk),
                          column_support_file=str(support), alignment_sequences=nseq,
                          alignment_columns=ncols, low_support_consensus_columns=low)
    except (OSError, RuntimeError, ValueError) as exc:
        record.update(status="error", output_type="none", error=str(exc))
    record.update(warnings=";".join(warnings), elapsed_seconds=round(time.monotonic()-start, 3))
    atomic_json(record_path, record)
    return record


def word_length(identity):
    if identity >= .9:
        return 8
    if identity >= .88:
        return 7
    if identity >= .85:
        return 6
    if identity >= .8:
        return 5
    return 4


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input", required=True, type=Path, help="Copy sequences, not gold references")
    p.add_argument("-o", "--out-dir", required=True, type=Path)
    p.add_argument("--tool-bin", type=Path, default=DEFAULT_TOOL_BIN,
                   help="Complete tool environment; defaults to the internally corrected Refiner")
    p.add_argument("--threads", type=int, default=8, help="Threads per Refiner task")
    p.add_argument("--jobs", type=int, default=1, help="Concurrent families; total CPU <= jobs*threads")
    p.add_argument("--memory-mb", type=int, default=8000, help="CD-HIT memory budget")
    p.add_argument("--cluster-identity", type=float, default=.9)
    p.add_argument("--shorter-coverage", type=float, default=.8)
    p.add_argument("--longer-coverage", type=float, default=.8)
    p.add_argument("--single-family", action="store_true", help="Input already belongs to one family, with consistent orientation")
    p.add_argument("--max-copies", type=int, default=200, help="Deterministic per-family sample, including representative")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--singleton-policy", choices=['representative', 'skip'], default='representative')
    p.add_argument("--resume", action="store_true", help="Resume exactly the same input and configuration")
    args = p.parse_args()
    try:
        if min(args.threads, args.jobs, args.memory_mb) <= 0 or args.max_copies < 2:
            raise ValueError("Threads/jobs/memory must be positive; max-copies must be >=2")
        if not .75 <= args.cluster_identity <= 1:
            raise ValueError("cluster-identity must be between 0.75 and 1")
        if not all(0 < v <= 1 and math.isfinite(v) for v in [args.shorter_coverage,args.longer_coverage]):
            raise ValueError("Coverage values must be in (0,1]")
        args.input, args.out_dir, args.tool_bin = args.input.resolve(), args.out_dir.resolve(), args.tool_bin.resolve()
        if args.input == args.out_dir or args.out_dir in args.input.parents:
            raise ValueError("Input must be outside the output directory")
        environment = dict(os.environ)
        environment['PATH'] = str(args.tool_bin)+os.pathsep+environment.get('PATH','')
        refiner = shutil.which('Refiner', path=environment['PATH'])
        cdhit = shutil.which('cd-hit-est', path=environment['PATH'])
        if not refiner or (not args.single_family and not cdhit):
            raise ValueError("Refiner/CD-HIT unavailable; install refiner_supported_v1 or set --tool-bin explicitly")
        input_hash = sha256_file(args.input)
        configuration = {k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k != 'resume'}
        configuration['input_sha256'] = input_hash
        configuration['script_sha256'] = sha256_file(Path(__file__).resolve())
        native_refiner = Path(refiner).resolve()
        configuration['refiner_executable'] = str(native_refiner)
        configuration['refiner_sha256'] = sha256_file(native_refiner)
        native_module = native_refiner.parent/'MultAln.pm'
        if native_module.is_file():
            configuration['refiner_consensus_module_sha256'] = sha256_file(native_module)
        root = args.out_dir
        manifest = root/'run_manifest.json'
        if root.exists() and any(root.iterdir()):
            if not args.resume or not manifest.exists():
                raise ValueError("Output directory is nonempty; use a new directory or --resume")
            previous = json.loads(manifest.read_text())
            if previous['configuration'] != configuration:
                raise ValueError("Resume input/configuration/script differs from previous run")
        root.mkdir(parents=True,exist_ok=True)
        versions = {}
        for key, tool in [('Refiner',refiner),('cd-hit-est',cdhit)]:
            if tool:
                result = subprocess.run([tool,'-help' if key=='Refiner' else '-h'],env=environment,text=True,capture_output=True)
                versions[key] = (result.stdout+result.stderr)[:12000]
        atomic_json(manifest,{'configuration':configuration,'started_utc':datetime.now(timezone.utc).isoformat(),
                              'tool_help_and_versions':versions,'refiner_executable':refiner,'cdhit_executable':cdhit})
        records = input_records(args.input)
        normalized = root/'input_normalized.fasta'
        if not args.resume or not normalized.exists():
            write_fasta(normalized,((sid,r['sequence']) for sid,r in records.items()))
        write_tsv(root/'input_mapping.tsv',
                  [{k:r[k] for k in ['safe_id','original_id','original_header','length']} for r in records.values()],
                  ['safe_id','original_id','original_header','length'])
        if args.single_family:
            representative = max(records,key=lambda sid:(records[sid]['length'],sid))
            groups = [{'index':0,'members':[{'sid':sid,'representative':sid==representative,'orientation':'+'}
                                           for sid in records]}]
        elif all(r['length'] <= 10 for r in records.values()):
            groups = [{'index':index,'members':[{'sid':sid,'representative':True,'orientation':'+'}]}
                      for index,sid in enumerate(records)]
            (root/'clustering.log').write_text('All sequences are <=10 bp; retained as singleton groups without CD-HIT.\n')
        else:
            clustered = root/'cluster_representatives.fasta'
            marker = root/'clustering.done'
            if not (args.resume and marker.exists() and Path(str(clustered)+'.clstr').exists()):
                command = [cdhit,'-i',str(normalized),'-o',str(clustered),'-c',str(args.cluster_identity),
                           '-G','0','-aS',str(args.shorter_coverage),'-aL',str(args.longer_coverage),
                           '-n',str(word_length(args.cluster_identity)),'-d','0','-g','1','-r','1',
                           '-l','10','-T',str(args.threads*args.jobs),'-M',str(args.memory_mb)]
                command_to_log(command,root/'clustering.log',root,environment)
                marker.write_text('complete\n')
            groups = parse_clusters(Path(str(clustered)+'.clstr'),records,unclustered_max_length=10)
        print(f"Input copies: {len(records)}; groups: {len(groups)}",flush=True)
        all_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            jobs = {executor.submit(refine_family,g,records,args,root,refiner,environment):g for g in groups}
            for future in concurrent.futures.as_completed(jobs):
                record = future.result()
                all_results.append(record)
                print(f"{record['family_id']}: {record['status']}, {record['n_input']} copies, "
                      f"{record['output_type']}, length={record['consensus_length']}",flush=True)
        all_results.sort(key=lambda r:r['cluster_index'])
        by_index = {r['cluster_index']:r for r in all_results}
        membership = []
        for group in groups:
            result = by_index[group['index']]
            selected = set(result['selected_ids'])
            for m in group['members']:
                r = records[m['sid']]
                membership.append({
                    'family_id':result['family_id'],'safe_id':m['sid'],'original_id':r['original_id'],
                    'original_header':r['original_header'],'length':r['length'],
                    'orientation_to_representative':m['orientation'],
                    'is_cluster_representative':int(m['representative']),
                    'selected_for_refiner':int(m['sid'] in selected and result['n_selected'] > 1),
                })
        write_tsv(root/'members.tsv',membership,MEMBER_COLUMNS)
        write_tsv(root/'families.tsv',[{k:r[k] for k in FAMILY_COLUMNS} for r in all_results],FAMILY_COLUMNS)
        consensuses = [(r['family_id'],next(fasta_records(r['consensus_raw']))[1])
                      for r in all_results if r['status']=='ok']
        temporary = root/'consensus.fasta.tmp'
        write_fasta(temporary,consensuses)
        temporary.replace(root/'consensus.fasta')
        statuses = Counter(r['status'] for r in all_results)
        kinds = Counter(r['output_type'] for r in all_results if r['status']=='ok')
        summary = {'input_fasta':str(args.input),'input_sha256':input_hash,'input_copies':len(records),
                   'groups':len(groups),'output_records':len(consensuses),'status_counts':dict(statuses),
                   'output_type_counts':dict(kinds),'consensus_fasta':str(root/'consensus.fasta'),
                   'completed_utc':datetime.now(timezone.utc).isoformat(),
                   'note':'Groups are similarity clusters; family/subfamily identity and true boundaries require review.'}
        atomic_json(root/'summary.json',summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        return 2 if statuses.get('error') else 0
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
