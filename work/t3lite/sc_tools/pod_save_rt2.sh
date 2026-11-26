#!/bin/bash
# ★ 11/22 katsukiono は私設の上限で断られた → 固めた /work/rt_t2_out.tar(1.69GB)を HF_MODELS_USER/parc2026-models(dataset)へ。印 POD_SAVE_RT2_DONE / POD_SAVE_RT2_FAIL
PY=$HOME/venv_pi/bin/python
$PY - <<'PYE' && echo "POD_SAVE_RT2_DONE" || echo "POD_SAVE_RT2_FAIL"
import os
from huggingface_hub import HfApi
P = os.path.expanduser("~/data/parc"); api = HfApi(token=open(P + "/.hf_token_models").read().strip()); R = "HF_MODELS_USER/parc2026-models"
src, dst = "/work/rt_t2_out.tar", "runs/pod1122/rt_t2_out.tar"
api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=R, repo_type="dataset")
assert any(f.path == dst and f.size == os.path.getsize(src) for f in api.list_repo_tree(R, path_in_repo="runs/pod1122", repo_type="dataset") if hasattr(f, "size")), dst
print("  HF", R, dst, os.path.getsize(src), "OK")
PYE
