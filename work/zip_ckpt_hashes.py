#!/usr/bin/env python3
"""★ 11/20 最終提出 zip の中身のハッシュ表を作る(レポート 2.「提出チェックポイントのハッシュ値(最終提出ZIP内のチェックポイントと一致させてください)」用)。
usage: zip_ckpt_hashes.py <zip> [出力 txt]   既定の出力 records/2026-11-20/final_hashes/<zip 名>.sha256.txt
   zip そのものの sha256 と、中の全ファイルの sha256・大きさ・名前を書く(展開せずに流し読み)。zip は上げたら消す運用なので、消す前に必ず回す。"""
import sys, zipfile, hashlib, pathlib, datetime
z = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent.parent / "records/2026-11-20/final_hashes" / (z.name + ".sha256.txt")
def sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
L = [f"# {z.name}  {z.stat().st_size} bytes  作成 {datetime.datetime.now():%Y-%m-%d %H:%M}", f"zip sha256 {sha(open(z, 'rb'))}"]
with zipfile.ZipFile(z) as Z:
    for i in sorted(Z.infolist(), key=lambda i: i.filename):
        if i.is_dir(): continue
        with Z.open(i) as f: L.append(f"{sha(f)}  {i.file_size:>12d}  {i.filename}")
out.parent.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(L) + "\n"); print("\n".join(L[:2])); print(f"{len(L) - 2} 個 → {out}")
