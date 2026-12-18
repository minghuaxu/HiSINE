#!/usr/bin/env python3
"""Extract predicted complete spans from windows+records (build_lib.py caliber).

Window sequences are normalized (IUPAC->N) exactly like predict.py does on
read; spans are window[s:e]; dedup by canonical min(seq, rc(seq)); output in
original (SINE 5'->3') orientation with counter names.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "model"))
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from data import normalize_sequence

RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def rc(s):
    return s.translate(RC)[::-1]


def read_fasta(path):
    name, parts = None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                yield name, normalize_sequence("".join(parts))
            name = line[1:].split()[0]
            parts = []
        elif line:
            parts.append(line)
    if name is not None:
        yield name, normalize_sequence("".join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("windows", "records", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--prefix", required=True)
    a = p.parse_args()
    windows = dict(read_fasta(a.windows))
    seen, kept = set(), []
    n_rec = n_span = 0
    for line in Path(a.records).read_text().splitlines():
        r = json.loads(line)
        n_rec += 1
        window = windows[r["uid"]]
        for s, e in r["pred_spans"]:
            n_span += 1
            if not 0 <= s < e <= len(window):
                raise ValueError(f"prediction outside window: {r['uid']} [{s},{e}) len={len(window)}")
            seq = window[s:e]
            key = min(seq, rc(seq))
            if key not in seen:
                seen.add(key)
                kept.append(seq)
    with open(a.output, "x") as f:
        for i, seq in enumerate(kept, 1):
            f.write(f">{a.prefix}_{i}\n{seq}\n")
    print(json.dumps(dict(records=n_rec, pred_spans=n_span, library_sequences=len(kept))))


if __name__ == "__main__":
    main()
