"""★ 11/18 HF HF_MODELS_USER の使っていない π 途中 ckpt を消す(ユーザー承認: r3t3m の 20k/40k と r3t2m の 100k だけ)。
消す前後で残す側のファイルが 1 つも減っていないことを確かめ、完全削除は「残った木のどのファイルも指していない sha」だけ。"""
import os
from huggingface_hub import HfApi, CommitOperationDelete
R = "HF_MODELS_USER/parc2026-models"; api = HfApi(token=open(os.path.expanduser("~/.hf_token_models")).read().strip())
DEL = ("pi/r3/r3t3m/ckpt_20000/", "pi/r3/r3t3m/ckpt_40000/", "pi/r3/r3t2m/ckpt_100000/")
sib = lambda: {x.rfilename: (x.lfs.sha256 if x.lfs else None) for x in api.dataset_info(R, files_metadata=True).siblings}
a = sib(); gone = [f for f in a if f.startswith(DEL)]; keep = {f: h for f, h in a.items() if not f.startswith(DEL)}
assert len(gone) == 18 and all(("r3t3m/" in f or "r3t2m/" in f) for f in gone), gone
assert not any(k in f for f in gone for k in ("r3t2m4", "r3t1ms", "r3t2m3", "r3t3m2", "r3t2m5", "r3t2m6", "data/", "adapters/"))
api.create_commit(R, [CommitOperationDelete(path_in_repo=f) for f in gone], commit_message="remove unused pi intermediate ckpts (r3t3m 20k/40k, r3t2m 100k)", repo_type="dataset")
b = sib(); assert b == keep, "残す側が変わった"; print("木から削除", len(gone), "残り", len(b))
live = {h for h in b.values() if h}; lfs = list(api.list_lfs_files(R, repo_type="dataset")); dead = [x for x in lfs if x.oid not in live]
print("LFS 全体 %.1fGB / 木が指さない %d 個 %.1fGB" % (sum(x.size for x in lfs) / 1e9, len(dead), sum(x.size for x in dead) / 1e9))
for x in sorted(dead, key=lambda x: -x.size)[:8]: print("   %.2fGB %s %s" % (x.size / 1e9, x.oid[:12], x.filename))
if os.environ.get("PURGE") == "1":
    api.permanently_delete_lfs_files(R, dead, rewrite_history=True, repo_type="dataset"); c = sib(); assert c == keep
    print("完全削除 済み。LFS 残り %.1fGB HFDEL_DONE" % (sum(x.size for x in api.list_lfs_files(R, repo_type="dataset")) / 1e9))
