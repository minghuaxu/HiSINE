#!/usr/bin/env python3
"""评测前 fasta 序列名安全化重命名。

格式: >{PREFIX}_{5位序号}  例: >DR_v58_00001
- PREFIX 仅允许 [A-Za-z0-9_.-](不得以数字开头),全库统一
- 新名仅含 [A-Za-z0-9_.-],无空格/管道/括号等特殊字符,保证 cd-hit / blastn /
  RepeatMasker / EDTA lib-test 均不会截断或报错
- 同时输出 {out}.rename.map.tsv(old_full_header\\tnew_id)以便回溯

用法: python rename_fasta_safe.py -i in.fasta -o out.fasta -p DR_v58
"""
import argparse, re, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", required=True); ap.add_argument("-o", required=True)
    ap.add_argument("-p", "--prefix", required=True)
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", a.prefix):
        sys.exit(f"[ERROR] prefix 非法: {a.prefix!r}(仅 [A-Za-z0-9_.-] 且以字母开头,总长<=40)")
    mapping, seqs, idx = [], [], 0
    name = None; buf = []
    def flush():
        if name is not None:
            seqs.append((name, "".join(buf)))
    with open(a.i) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                idx += 1
                new = f"{a.prefix}_{idx:05d}"
                mapping.append((line[1:], new)); name = new; buf = []
            else:
                buf.append(line.strip())
    flush()
    with open(a.o, "w") as fo, open(a.o + ".rename.map.tsv", "w") as fm:
        for n, s in seqs:
            fo.write(f">{n}\n")
            for i in range(0, len(s), 60): fo.write(s[i:i+60] + "\n")
        for old, new in mapping: fm.write(f"{old}\t{new}\n")
    print(f"[OK] {idx} seqs -> {a.o}; map -> {a.o}.rename.map.tsv")

if __name__ == "__main__": main()
