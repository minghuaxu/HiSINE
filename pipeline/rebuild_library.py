#!/usr/bin/env python3
"""Rebuild the library with the chain-constrained Refiner and drop singletons.

Every cluster with n_input >= 2 members is re-refined (adaptive minTerminalCopies:
2 for clusters with >= 3 members, 1 for 2-member clusters); singleton clusters
are removed. Clusters whose refinement fails fall back to the mmseqs consensus.
"""
import argparse
import shutil
import subprocess
from pathlib import Path


def read_fa(p):
    seqs, name, buf = {}, None, []
    for line in Path(p).read_text().splitlines():
        if line.startswith('>'):
            if name:
                seqs[name] = ''.join(buf)
            name, buf = line[1:].split()[0], []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = ''.join(buf)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--consensus-run', required=True, type=Path)
    ap.add_argument('--refiner', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--jobs', type=int, default=8, help='parallel families')
    args = ap.parse_args()

    src = args.consensus_run.resolve()
    args.refiner = args.refiner.resolve()
    args.output = args.output.resolve()
    fam = [l.split('\t') for l in (src / 'families.tsv').read_text().splitlines()[1:] if l.strip()]
    n_input = {r[0]: int(r[2]) for r in fam}
    lib_dir = src.parent / 'lib'
    rename = {a: b for a, b in (l.strip().split('\t')
               for l in (lib_dir / 'final_library.fa.rename.map.tsv').read_text().splitlines())}
    orig_lib = read_fa(lib_dir / 'final_library.fa')

    wanted = [cid for cid in sorted(rename) if n_input.get(cid, 1) >= 2]
    cases = args.output.parent / 'cases'
    cases.mkdir(parents=True, exist_ok=True)

    def refine_one(cid):
        """Refine one family; returns (cid, consensus_or_None)."""
        name = rename[cid]
        cdir = cases / f'{cid}_{name}'
        cdir.mkdir(parents=True, exist_ok=True)
        members = cdir / 'members.fa'
        if not members.exists():
            shutil.copyfile(src / f'families/{cid}/members.fasta', members)
        cons = cdir / 'members.fa.refiner_cons'
        if not cons.exists():
            min_copies = 2 if n_input.get(cid, 1) >= 3 else 1
            r = subprocess.run([str(args.refiner), '-threads', '2',
                                '-minTerminalCopies', str(min_copies), '-name', cid, str(members)],
                               cwd=str(cdir), capture_output=True, text=True)
            if r.returncode != 0 or not cons.exists():
                return cid, None
        new = read_fa(cons)
        return cid, (next(iter(new.values())) if new else orig_lib[name])

    from concurrent.futures import ThreadPoolExecutor
    seqs, fallback = {}, []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for cid, result in ex.map(refine_one, wanted):
            if result is None:
                fallback.append(cid)
                seqs[rename[cid]] = orig_lib[rename[cid]]
            else:
                seqs[rename[cid]] = result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    order = [n for n in orig_lib if n in seqs]
    with args.output.open('w') as f:
        for n in order:
            f.write(f'>{n}\n{seqs[n]}\n')
    print(f'keep entries={len(order)} (fallback={len(fallback)}) -> {args.output}')


if __name__ == '__main__':
    main()
