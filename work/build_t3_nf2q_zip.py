#!/usr/bin/env python3
"""10/18 T3 提出 zip(final_t3_r2t3ft9k_plain.zip)の policy_server.py だけを観測ノイズの守り v2(出力なし版)に差し替えた zip を作る。
他の全ファイルは元の zip から中身をそのまま写し(Stored のまま)、最後に全メンバーの CRC を元と照合する。"""
import sys, zipfile, shutil, zlib
from pathlib import Path
U = Path("/Users/USER/Library/Mobile Documents/com~apple~CloudDocs/Park2026/upload.nosync")
SRC = U / "final_t3_r2t3ft9k_plain.zip"
DST = U / sys.argv[1]
NEW = Path(sys.argv[2]).read_bytes()
compile(NEW.decode("utf-8"), "policy_server.py", "exec")
with zipfile.ZipFile(SRC) as zi, zipfile.ZipFile(DST, "w", allowZip64=True) as zo:
    for info in zi.infolist():
        ni = zipfile.ZipInfo(info.filename, date_time=info.date_time)
        ni.compress_type = info.compress_type
        ni.external_attr = info.external_attr
        ni.create_system = info.create_system
        if info.filename == "policy_server.py":
            zo.writestr(ni, NEW)
        elif info.is_dir():
            zo.writestr(ni, b"")
        else:
            ni.file_size = info.file_size
            with zi.open(info) as f, zo.open(ni, "w", force_zip64=info.file_size > (1 << 31)) as g:
                shutil.copyfileobj(f, g, 1 << 24)
# 照合
with zipfile.ZipFile(SRC) as a, zipfile.ZipFile(DST) as b:
    A = {i.filename: i for i in a.infolist()}; B = {i.filename: i for i in b.infolist()}
    assert list(A) == list(B), "メンバーの並び・名前が違う"
    diff = [n for n in A if A[n].CRC != B[n].CRC or A[n].file_size != B[n].file_size]
    assert diff == ["policy_server.py"], diff
    assert B["policy_server.py"].CRC == (zlib.crc32(NEW) & 0xffffffff)
    bad = b.testzip()
    assert bad is None, bad
    old = a.read("policy_server.py").decode().splitlines()[:74]; new = b.read("policy_server.py").decode().splitlines()[:74]
    assert old == new, "変更不可領域(1-74 行)が違う"
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in B), "pycache 混入"
print(f"OK {DST.name} {DST.stat().st_size:,} B, メンバー {len(B)}, 差し替え policy_server.py のみ, testzip OK, 1-74 行一致")
