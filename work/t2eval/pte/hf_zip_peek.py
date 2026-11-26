#!/usr/bin/env python3
"""★ 11/21 HF に置いた提出 zip(9GB 級)を落とさずに、中身の一覧と小さい文字のファイルだけ読む(範囲読み。重みは読まない)。
   最終提出の組み立ての前に、zip に入っているライセンス表記・requirements・構成を確かめる用(バックログ 10)。
   usage: hf_zip_peek.py <repo 内パス(HF_MODELS_USER/parc2026-models)> <書き出す dir> [取り出す名前の正規表現 既定 'LICENSE|NOTICE|THIRD|README|requirements|\\.md$|\\.txt$']"""
import re, sys, zipfile
from pathlib import Path
from huggingface_hub import HfFileSystem
R = "datasets/HF_MODELS_USER/parc2026-models/"
fs = HfFileSystem(token=Path("~/.hf_token_models").expanduser().read_text().strip())
pat = re.compile(sys.argv[3] if len(sys.argv) > 3 else r"LICENSE|NOTICE|THIRD|README|requirements|\.md$|\.txt$", re.I); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
with fs.open(R + sys.argv[1], "rb", block_size=1 << 22) as f:
    z = zipfile.ZipFile(f); infos = z.infolist(); tot = sum(i.file_size for i in infos)
    print(f"{sys.argv[1]}: {len(infos)} 個・展開後 {tot / 1e9:.2f}GB")
    tops = {}
    for i in infos:
        k = "/".join(i.filename.split("/")[:2]); a = tops.setdefault(k, [0, 0]); a[0] += 1; a[1] += i.file_size
    for k, (n, s) in sorted(tops.items(), key=lambda kv: -kv[1][1])[:40]: print(f"  {s / 1e6:10.1f}MB {n:5d} 個  {k}")
    for i in infos:
        if pat.search(i.filename) and i.file_size < 400_000 and not i.is_dir():
            d = out / i.filename.replace("/", "__"); d.write_bytes(z.read(i)); print(f"  取り出し {i.file_size:7d} B  {i.filename}")
print("HF_ZIP_PEEK_DONE")
