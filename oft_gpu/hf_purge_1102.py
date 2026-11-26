#!/usr/bin/env python3
"""★ 11/02 HF HF_MODELS_USER/parc2026-models の古いモデル 2 つを消して完全消去する(ユーザーの了承 11/02、台帳 records/2026-10-07/deletion_ledger_hf.txt)。
  adapters/r3t3g_s0(19.3GB、T3 の OFT アダプタ。OFT の T3 は採点 0 が確定)と pi/r3/r3t1m(10.5GB、旧 T1 候補 r3t1m 96k)。
  Claude からの実行は実行環境の安全装置で止められたので、ユーザーが自分で実行する用。既定は確かめだけ(何も消さない)、--yes で実行。
  残すもの(pi/r3/r3t1ms の T1 候補 zip・r3t2m・r3t3m・R2 のアダプタ)が消えていないことを実行後に確かめる。
usage: cd ~/dev/PARC2026_pre && ./venv/bin/python oft_gpu/hf_purge_1102.py [--yes]
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "HF_MODELS_USER/parc2026-models"
DEL = ("adapters/r3t3g_s0", "pi/r3/r3t1m")
KEEP = ("pi/r3/r3t1ms/", "pi/r3/r3t2m/", "pi/r3/r3t3m/", "adapters/r2t1sel_s0/", "adapters/r2tsel_s0/")
api = HfApi(token=Path("~/.hf_token_models").expanduser().read_text().strip())


def state():
    tree = list(api.list_repo_tree(REPO, repo_type="dataset", recursive=True))
    oids = {f.lfs.sha256 for f in tree if getattr(f, "lfs", None)}
    lfs = list(api.list_lfs_files(REPO, repo_type="dataset"))
    return tree, oids, lfs


tree, oids, lfs = state()
dels = [f for f in tree if f.path.startswith(tuple(p + "/" for p in DEL))]
print(f"LFS の合計 {sum(l.size for l in lfs) / 1e9:.2f}GB / 100GB。消すファイル {len(dels)} 個 {sum((getattr(f, 'size', 0) or 0) for f in dels) / 1e9:.2f}GB")
for p in KEEP:
    print(f"  残す {p}: {sum(1 for f in tree if f.path.startswith(p))} ファイル")
if "--yes" not in sys.argv:
    sys.exit("(確かめだけ。消すときは --yes)")
for p in DEL:
    if any(f.path.startswith(p + "/") for f in tree):
        api.delete_folder(p, repo_id=REPO, repo_type="dataset", commit_message=f"delete {p}(11/02 ユーザー了承: 最終 zip の置き場を空ける)")
        print("ツリーから消した", p)
tree, oids, lfs = state()
assert not any(f.path.startswith(tuple(p + "/" for p in DEL)) for f in tree), "まだ残っている"
for p in KEEP:
    assert any(f.path.startswith(p) for f in tree), f"★ 残すはずの {p} が無い → 止める"
unref = [l for l in lfs if l.file_oid not in oids]
print(f"参照されない LFS {len(unref)} 個 {sum(l.size for l in unref) / 1e9:.2f}GB を完全消去")
if sum(l.size for l in unref) > 31e9:
    sys.exit("★ 想定(約 30GB)より大きい → 完全消去はしない")
if unref:
    api.permanently_delete_lfs_files(REPO, unref, repo_type="dataset", rewrite_history=True)
tree, oids, lfs = state()
print(f"完了: LFS の合計 {sum(l.size for l in lfs) / 1e9:.2f}GB(反映は数分〜十数分遅れることがある)")
