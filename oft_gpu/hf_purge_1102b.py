#!/usr/bin/env python3
"""★ 11/02 夜 HF HF_MODELS_USER/parc2026-models の役目を終えた提出 zip 2 本を消して完全消去する(ユーザーの了承 11/02= 差し替え後の古い zip の削除、
  台帳 records/2026-10-07/deletion_ledger_hf.txt)。
  pi/r3/r3t2m3/sub_t2_r3t2m3c50000_G.zip(9.14GB、T2 LB 1 回目に出した 50k。候補は 80k)と
  pi/r3/r3t3m2/sub_t3_r3t3m2_60000_G.zip(9.14GB、T3 LB 1 回目の 60k。候補は 90k)。
  空いた分は r3t2m4(T2 の続き)の expert の書き出し(1 本 1.39GB)と、最後の ckpt の提出 zip(9.1GB)に使う。
  Claude からの削除は実行環境の安全装置で止められるので、ユーザーが自分で実行する用。既定は確かめだけ(何も消さない)、--yes で実行。
usage: cd ~/dev/PARC2026_pre && ./venv/bin/python oft_gpu/hf_purge_1102b.py [--yes]
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "HF_MODELS_USER/parc2026-models"
DEL = ("pi/r3/r3t2m3/sub_t2_r3t2m3c50000_G.zip", "pi/r3/r3t3m2/sub_t3_r3t3m2_60000_G.zip")
KEEP = ("pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip", "pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip", "pi/r3/r3t3m2/sub_t3_r3t3m2_90000_G.zip",
        "oft/r2final/sub_t1_r1_gvss.zip", "pi/r3/r3t2m/ckpt_100000/model.safetensors")
api = HfApi(token=Path("~/.hf_token_models").expanduser().read_text().strip())


def state():
    tree = list(api.list_repo_tree(REPO, repo_type="dataset", recursive=True))
    oids = {f.lfs.sha256 for f in tree if getattr(f, "lfs", None)}
    lfs = list(api.list_lfs_files(REPO, repo_type="dataset"))
    return tree, oids, lfs


tree, oids, lfs = state()
paths = {f.path for f in tree}
dels = [f for f in tree if f.path in DEL]
print(f"LFS の合計 {sum(l.size for l in lfs) / 1e9:.2f}GB / 100GB。消すファイル {len(dels)} 個 {sum((getattr(f, 'size', 0) or 0) for f in dels) / 1e9:.2f}GB")
for p in DEL:
    print(f"  消す {p}: {'あり' if p in paths else '無い'}")
for p in KEEP:
    print(f"  残す {p}: {'あり' if p in paths else '★ 無い'}")
if "--yes" not in sys.argv:
    sys.exit("(確かめだけ。消すときは --yes)")
for p in DEL:
    if p in paths:
        api.delete_file(p, repo_id=REPO, repo_type="dataset", commit_message=f"delete {p}(11/02 ユーザー了承: 差し替え後の古い zip)")
        print("ツリーから消した", p)
tree, oids, lfs = state()
paths = {f.path for f in tree}
assert not any(p in paths for p in DEL), "まだ残っている"
for p in KEEP:
    assert p in paths, f"★ 残すはずの {p} が無い → 止める"
unref = [l for l in lfs if l.file_oid not in oids]
print(f"参照されない LFS {len(unref)} 個 {sum(l.size for l in unref) / 1e9:.2f}GB を完全消去")
if sum(l.size for l in unref) > 19e9:
    sys.exit("★ 想定(約 18.3GB)より大きい → 完全消去はしない")
if unref:
    api.permanently_delete_lfs_files(REPO, unref, repo_type="dataset", rewrite_history=True)
tree, oids, lfs = state()
print(f"完了: LFS の合計 {sum(l.size for l in lfs) / 1e9:.2f}GB(反映は数分〜十数分遅れることがある)")
