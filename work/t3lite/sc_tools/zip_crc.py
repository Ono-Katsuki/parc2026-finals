#!/usr/bin/env python3
"""zip の全メンバーを置き場(提出の形のディレクトリ・リンクは辿る)と 大きさ・CRC-32 で照らす。usage: zip_crc.py <zip> <置き場>"""
import sys, zipfile, zlib
from pathlib import Path
z = zipfile.ZipFile(sys.argv[1]); D = Path(sys.argv[2]); n = bad = 0; names = set()
for i in z.infolist():
    if i.is_dir(): continue
    n += 1; names.add(i.filename); p = D / i.filename
    if not p.exists(): print("置き場に無い", i.filename); bad += 1; continue
    c = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b: break
            c = zlib.crc32(b, c)
    if c != i.CRC or p.stat().st_size != i.file_size: print("違う", i.filename, i.file_size, p.stat().st_size, "%08x %08x" % (i.CRC, c)); bad += 1
extra = [str(p.relative_to(D)) for p in D.rglob("*") if p.is_file() and "__pycache__" not in p.parts and str(p.relative_to(D)) not in names]
print("zip", n, "本・違い", bad, "・置き場だけにある", extra[:8])
