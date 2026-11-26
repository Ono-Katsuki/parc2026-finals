"""メイン katsukiono/parc2026-box のデータ(runs/ 以外)をサブ HF_DATA_USER/parc2026-data の parc2026-box/ 配下へ複製(2026-09-14)。
★ HF は 1 リポジトリ 128 commit/時の制限があるので、ファイル単位でなく **グループ単位で 1 commit**(snapshot_download → upload_folder)。
使い方: HF_MAIN_TOKEN=... python work/hf_migrate_box.py            # 複製
        HF_MAIN_TOKEN=... python work/hf_migrate_box.py --verify   # 名前とサイズを突き合わせ
        HF_MAIN_TOKEN=... python work/hf_migrate_box.py --delete-verified   # 突き合わせに通ったファイルだけメインから削除(移動の完了)"""
import os, sys, shutil, tempfile, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
SRC, DST, PREFIX = "katsukiono/parc2026-box", "HF_DATA_USER/parc2026-data", "parc2026-box/"
main = HfApi(token=os.environ["HF_MAIN_TOKEN"]); sub = HfApi()
def src_files():
    info = main.repo_info(SRC, repo_type="dataset", files_metadata=True)
    return {s.rfilename: (s.size or 0) for s in info.siblings if not s.rfilename.startswith("runs/") and s.rfilename != ".gitattributes"}
def dst_files():
    info = sub.repo_info(DST, repo_type="dataset", files_metadata=True)
    return {s.rfilename[len(PREFIX):]: (s.size or 0) for s in info.siblings if s.rfilename.startswith(PREFIX)}
def verify():
    s, d = src_files(), dst_files()
    ok = [f for f in s if f in d and d[f] == s[f]]; miss = [f for f in s if f not in d]; bad = [f for f in s if f in d and d[f] != s[f]]
    print(f"検証: 一致 {len(ok)}/{len(s)} ({sum(s[f] for f in ok)/1e9:.2f}GB) / 未転送 {len(miss)} / サイズ不一致 {len(bad)}", flush=True)
    for f in (miss + bad)[:20]: print("   ", f)
    return ok, miss, bad
if "--verify" in sys.argv:
    verify(); sys.exit(0)
if "--delete-verified" in sys.argv:
    ok, miss, bad = verify()
    if not ok: sys.exit(1)
    main.delete_files(SRC, ok, repo_type="dataset", commit_message=f"move {len(ok)} data files to HF_DATA_USER/parc2026-data")
    print(f"メインから {len(ok)} ファイルを削除(移動完了)", flush=True); sys.exit(0)
s = src_files(); d = dst_files()
groups = {}
for f in s:
    parts = f.split("/"); g = "/".join(parts[:2]) if parts[0] == "pools" and len(parts) > 2 else parts[0]
    groups.setdefault(g, []).append(f)
print(f"対象 {len(s)} ファイル {sum(s.values())/1e9:.2f}GB / グループ {list(groups)}", flush=True)
for g, fs in groups.items():
    todo = [f for f in fs if not (f in d and d[f] == s[f])]
    if not todo:
        print(f"skip {g}(転送済み)", flush=True); continue
    tmp = Path(tempfile.mkdtemp(prefix="hfmig_"))
    for t in range(4):
        try:
            snapshot_download(SRC, repo_type="dataset", token=os.environ["HF_MAIN_TOKEN"], local_dir=tmp, allow_patterns=[f + "*" for f in fs] if "/" in g and not g.startswith("pools") else [g + "/*"] if g in ("data","logs","code","results") else fs)
            folder = tmp / g if (tmp / g).is_dir() else tmp
            sub.upload_folder(folder_path=str(folder), path_in_repo=PREFIX + g if (tmp / g).is_dir() else PREFIX, repo_id=DST, repo_type="dataset",
                              commit_message=f"migrate {g} ({len(todo)} files)")
            print(f"ok {g} ({sum(s[f] for f in fs)/1e9:.2f}GB, {len(todo)} files)", flush=True); break
        except Exception as e:
            print(f"★ {g} try {t+1}: {type(e).__name__} {str(e)[:160]}", flush=True); time.sleep(600)
    shutil.rmtree(tmp, ignore_errors=True)
verify()
print("HF_MIGRATE_DONE", flush=True)
