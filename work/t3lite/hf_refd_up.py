"""★ 11/18 work/t3lite/refd(23GB・補正器 DINO の学習データ)を HF_MODELS_USER/parc2026-models の data/t3lite_refd/ へ退避。
リンク(refd 内を指す 954 本)は上げず、対応表 SYMLINKS.tsv を上げる。上げた後、全ファイルを sha256(LFS)か大きさ(小さいファイル)で照合。
usage: hf_refd_up.py up | verify      印 REFD_UP_DONE / REFD_VERIFY_OK <個数>"""
import os, sys, hashlib
from huggingface_hub import HfApi
R = "HF_MODELS_USER/parc2026-models"; D = "work/t3lite/refd"; P = "data/t3lite_refd"; api = HfApi(token=open(os.path.expanduser("~/.hf_token_models")).read().strip())
real, links = [], []
for dp, dn, fn in os.walk(D):
    for f in fn:
        p = os.path.join(dp, f); (links if os.path.islink(p) else real).append(os.path.relpath(p, D))
ld = sorted({os.path.dirname(l) for l in links}); assert all(os.path.dirname(r) not in ld for r in real), "リンクと実体が同じフォルダに混じる"
print("実体", len(real), "リンク", len(links), ld, flush=True)
if sys.argv[1] == "up":
    tsv = "\n".join(f"{l}\t{os.path.relpath(os.path.realpath(os.path.join(D, l)), os.path.realpath(D))}" for l in sorted(links)) + "\n"
    api.upload_file(path_or_fileobj=tsv.encode(), path_in_repo=f"{P}/SYMLINKS.tsv", repo_id=R, repo_type="dataset")
    api.upload_folder(folder_path=D, path_in_repo=P, repo_id=R, repo_type="dataset", ignore_patterns=[f"{d}/*" for d in ld], commit_message="archive t3lite refd (DINO refiner training data)")
    print("REFD_UP_DONE", flush=True)
else:
    rem = {x.rfilename[len(P) + 1:]: x for x in api.dataset_info(R, files_metadata=True).siblings if x.rfilename.startswith(P + "/")}; bad = []
    for i, r in enumerate(sorted(real)):
        x = rem.get(r); p = os.path.join(D, r)
        if x is None or x.size != os.path.getsize(p): bad.append(r); continue
        if x.lfs:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
            if h.hexdigest() != x.lfs.sha256: bad.append(r)
        if i % 1000 == 0: print(i, len(bad), flush=True)
    nl = sum(1 for r in real if rem.get(r) is not None and rem[r].lfs); print("LFS で照合", nl, "大きさで照合", len(real) - nl - len(bad), "不一致", len(bad), bad[:5])
    if not bad and "SYMLINKS.tsv" in rem: print("REFD_VERIFY_OK", len(real), flush=True)
