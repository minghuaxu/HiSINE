#!/usr/bin/env python3
"""Containment guard: absorb redundant short templates into longer ones.

Stage 1 (direct_containment.py): pairwise blastn inside the library; a pair is a
candidate when identity >= 80%, short-template coverage >= 90% and length
ratio <= 0.8.
Stage 2 (genome check): a candidate pair is absorbed only when >= 70% of the
short template's genomic loci are also full-length copies of the long template
(frac_full >= 0.70); otherwise the pair is blocked and both templates stay.
"""
import argparse
import shutil
import subprocess
import tempfile
from collections import defaultdict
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


def make_genome_db(genome, blastn):
    # per-genome persistent cache keyed by path+size+mtime (rebuilds only when changed)
    import hashlib
    key = hashlib.md5(f"{genome.resolve()}:{genome.stat().st_size}:{int(genome.stat().st_mtime)}".encode()).hexdigest()[:16]
    cache_root = Path(tempfile.gettempdir()) / 'hisine_gendb_cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    db = cache_root / key / 'db'
    db_ready = any((db.parent / f'db.{ext}').exists() for ext in ('nhr', 'ndb', 'nal'))
    if not db_ready:
        db.parent.mkdir(parents=True, exist_ok=True)
        blastn_path = Path(blastn)
        makeblastdb = (str(blastn_path.parent / 'makeblastdb')
                       if blastn_path.parent != Path('.') else (shutil.which('makeblastdb') or 'makeblastdb'))
        subprocess.run([makeblastdb, '-in', str(genome),
                        '-dbtype', 'nucl', '-out', str(db)], check=True,
                       stdout=subprocess.DEVNULL)
    return db


def loci(seq, name, db, blastn):
    with tempfile.NamedTemporaryFile('w', suffix='.fa', delete=False) as f:
        f.write(f'>{name}\n{seq}\n')
        fa = f.name
    try:
        out = subprocess.run([blastn, '-db', str(db), '-query', fa, '-outfmt',
                              '6 qseqid sseqid pident qlen qstart qend sstart send',
                              '-task', 'blastn', '-word_size', '11', '-dust', 'no',
                              '-evalue', '1e-10', '-num_threads', '4',
                              '-max_target_seqs', '20000'], capture_output=True, text=True, check=True).stdout
    finally:
        Path(fa).unlink(missing_ok=True)
    res = []
    for line in out.splitlines():
        f_ = line.split('\t')
        if len(f_) < 8:
            continue
        if float(f_[2]) >= 80 and (int(f_[5]) - int(f_[4]) + 1) >= 0.8 * int(f_[3]):
            res.append((f_[1], min(int(f_[6]), int(f_[7])), max(int(f_[6]), int(f_[7]))))
    return res


def frac_full(short_loci, long_loci):
    by = defaultdict(list)
    for c, a, b in long_loci:
        by[c].append((a, b))
    full = sum(1 for c, a, b in short_loci
               if any(min(b, rb) - max(a, ra) >= 0.5 * (b - a) for ra, rb in by.get(c, [])))
    return full / max(1, len(short_loci))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--library', required=True, type=Path)
    ap.add_argument('--genome', required=True, type=Path)
    ap.add_argument('--direct-containment', required=True, type=Path)
    ap.add_argument('--blastn', default='blastn')
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--frac-threshold', type=float, default=0.70)
    args = ap.parse_args()

    seqs = read_fa(args.library)
    n1 = len(seqs)
    if n1 <= 1:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.library, args.output)
        print(f'guard: {n1} -> {n1} (fewer than 2 templates)')
        return
    import shutil as _sh
    work = args.output.parent / 'guard_work'
    if not (work / 'absorbed.tsv').exists() and work.exists():
        _sh.rmtree(work)  # direct_containment needs an empty output dir
    work.mkdir(parents=True, exist_ok=True)

    r = subprocess.run(['python3', str(args.direct_containment), '-i', str(args.library),
                        '-o', str(work), '--blastn', args.blastn],
                       capture_output=True, text=True)
    atsv = work / 'absorbed.tsv'
    if r.returncode != 0 or not atsv.exists():
        (work / 'dc_error.log').write_text((r.stderr or '') + (r.stdout or ''))
        raise SystemExit('direct_containment failed; see ' + str(work / 'dc_error.log'))

    rows = [l.split('\t') for l in atsv.read_text().splitlines()[1:] if l.strip()]
    if not rows:
        shutil.copyfile(args.library, args.output)
        print(f'guard: {n1} -> {n1} (no candidate pairs)')
        return

    db = make_genome_db(args.genome, args.blastn)
    cache = {}
    for row in rows:
        for name in (row[0], row[1]):
            if name not in cache:
                cache[name] = loci(seqs[name], name.replace('|', '_'), db, args.blastn)

    drop, kept_absorb, blocked = set(), [], []
    for short, long_ in ((r_[0], r_[1]) for r_ in rows):
        ff = frac_full(cache[short], cache[long_])
        if ff >= args.frac_threshold:
            kept_absorb.append((short, long_, round(ff, 2)))
            drop.add(short)
        else:
            blocked.append((short, long_, round(ff, 2)))

    final = {k: v for k, v in seqs.items() if k not in drop}
    with args.output.open('w') as f:
        for k, v in final.items():
            f.write(f'>{k}\n{v}\n')
    print(f'guard: {n1} -> {len(final)} (absorbed={len(kept_absorb)} blocked={len(blocked)})')


if __name__ == '__main__':
    main()
