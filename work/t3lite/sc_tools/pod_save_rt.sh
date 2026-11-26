#!/bin/bash
# ★ 11/22 Pod を消す前に、Pod で作ったデータ(時間を付け直した手本の再生 3,136 本 = r3gen/rt_t2_out と、その元の束 rt_t2)を HF へ。印 POD_SAVE_RT_DONE / POD_SAVE_RT_FAIL
P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python
( cd $P && tar -cf /work/rt_t2_out.tar r3gen/rt_t2_out rt_t2 rt_assemble_t2.json rt_assemble_t2.log ) || { echo POD_SAVE_RT_FAIL tar; exit 1; }
$PY - <<'PYE' && echo "POD_SAVE_RT_DONE" || echo "POD_SAVE_RT_FAIL"
import os
from huggingface_hub import HfApi
P = os.path.expanduser("~/data/parc"); api = HfApi(token=open(P + "/.hf_token_main").read().strip()); R = "katsukiono/parc2026-box"
src, dst = "/work/rt_t2_out.tar", "runs/pod1122/rt_t2_out.tar"
api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=R, repo_type="dataset")
assert any(f.path == dst and f.size == os.path.getsize(src) for f in api.list_repo_tree(R, path_in_repo="runs/pod1122", repo_type="dataset") if hasattr(f, "size")), dst
print("  HF", dst, os.path.getsize(src), "OK")
PYE
