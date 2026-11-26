"""★ 11/18 木が指さなくなった LFS の完全削除。照合は file_oid(= sha256)。★ oid は別の識別子で、これで比べると全部が「指されない」になる。
PURGE=1 のときだけ消す。消す前に残す側の一覧を控え、消した後に一致を確かめる。"""
import os
from huggingface_hub import HfApi
R = "HF_MODELS_USER/parc2026-models"; api = HfApi(token=open(os.path.expanduser("~/.hf_token_models")).read().strip())
sib = lambda: {x.rfilename: (x.lfs.sha256 if x.lfs else None) for x in api.dataset_info(R, files_metadata=True).siblings}
keep = sib(); live = {h for h in keep.values() if h}; lfs = list(api.list_lfs_files(R, repo_type="dataset"))
dead = [x for x in lfs if x.file_oid not in live]; alive = [x for x in lfs if x.file_oid in live]
assert len({x.file_oid for x in alive}) == len(live), "木の LFS が一覧に揃っていない"
print("LFS 全体 %.1fGB / 木が指す %d 個 %.1fGB / 指さない %d 個 %.1fGB" % (sum(x.size for x in lfs) / 1e9, len(alive), sum(x.size for x in alive) / 1e9, len(dead), sum(x.size for x in dead) / 1e9))
for x in sorted(dead, key=lambda x: -x.size)[:12]: print("   %.2fGB %s %s" % (x.size / 1e9, x.file_oid[:12], x.filename))
assert all(x.filename.startswith(("pi/r3/r3t3m/", "pi/r3/r3t2m/")) for x in dead if x.size > 1e8), "承認外の大きい LFS が混じる"
if os.environ.get("PURGE") == "1":
    api.permanently_delete_lfs_files(R, dead, rewrite_history=True, repo_type="dataset"); assert sib() == keep, "残す側が変わった"
    l2 = list(api.list_lfs_files(R, repo_type="dataset")); assert live <= {x.file_oid for x in l2}
    print("完全削除 済み。LFS 残り %.1fGB HFDEL_DONE" % (sum(x.size for x in l2) / 1e9))
