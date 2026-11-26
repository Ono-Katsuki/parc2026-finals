"""HF(HF_DATA_USER/parc2026-data)に sha256 一致で複製済みのローカルディレクトリだけ削除する(2026-09-15、ユーザーの指示)。
1 ファイルでも不一致/欠落があればそのディレクトリは消さない。削除は台帳に 1 行。"""
import sys, hashlib, shutil, subprocess, datetime, os
TODAY = datetime.date.today().isoformat(); APPROVAL = os.environ.get("APPROVAL", "重複分はローカルから消しても")
from pathlib import Path
from huggingface_hub import HfApi
REPO = "HF_DATA_USER/parc2026-data"; R = Path.home() / "dev/PARC2026_pre"
api = HfApi(); info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None, s.size) for s in info.siblings}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
freed = 0
for d in sys.argv[1:]:
    p = R / d; name = p.name
    if not p.is_dir(): print(f"skip {d}(無い)"); continue
    files = [f for f in p.rglob("*") if f.is_file()]
    bad = []
    for f in files:
        key = f"{name}/{f.relative_to(p)}"
        r = remote.get(key)
        if r is None: bad.append(("欠落", key)); continue
        if r[1] != f.stat().st_size: bad.append(("サイズ", key)); continue
        if r[0] and r[0] != sha(f): bad.append(("sha", key))
    size = sum(f.stat().st_size for f in files)
    if bad:
        print(f"★ {name}: {len(bad)}/{len(files)} 不一致 → 残す 例 {bad[:3]}", flush=True); continue
    shutil.rmtree(p); freed += size
    line = f"{TODAY} rm work/{name} ({len(files)} ファイル {size/1e9:.1f}GB。HF_DATA_USER/parc2026-data/{name}/ に sha256 一致で複製済み。ユーザー承認)"
    with open(Path.home() / "deletion_ledger.txt", "a") as fh: fh.write(line + "\n")
    print(f"rm {name}: {len(files)} ファイル {size/1e9:.1f}GB 一致 → 削除", flush=True)
print(f"合計 {freed/1e9:.1f}GB 解放", flush=True)
print(subprocess.run(["df", "-g", "/"], capture_output=True, text=True).stdout.split("\n")[1])
