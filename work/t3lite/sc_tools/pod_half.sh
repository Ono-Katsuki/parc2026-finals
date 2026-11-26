#!/bin/bash
# ★ 11/22 13:45 JST 不採用のレグ r3t2rt の途中の ckpt(7000)を Pod ごと消す前に、memG を 1 点だけ測って記録に残す(中間 ckpt は測らずに消さない)。印 POD_HALF_DONE / POD_HALF_INCOMPLETE
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; RES=$P/results; TF=$P/r3t2m_memE.txt; N=r3t2rtc7000_t2
say() { echo "$(date -u '+%m/%d %H:%M:%S') pod_half: $*"; }
say "memG $N を測る"
bash $K/oft_gpu/pod1103/pod_memg.sh $N /work/pi/runs/pi_r3t2rt/ckpt_7000 $TF 3 8620 >> $P/pod_memg.log 2>&1
[ -f $RES/memg_$N/DONE ] || { say "POD_HALF_INCOMPLETE"; tail -3 $P/pod_memg.log; exit 1; }
{ echo "== r3t2rt 7000 vs 今の候補(r3t2m4c41000)"; $PY $K/oft_gpu/pair_compare.py $RES/memg_$N $RES/memg_r3t2m4c41000_t2 $TF --names r3t2rt_7000,cand 2>&1 | tail -8
  $PY $K/oft_gpu/pod1120/rt_terms.py $RES/memg_$N $RES/memg_r3t2m4c41000_t2 --names r3t2rt_7000,cand 2>&1
  echo "== r3t2rt 7000 vs 14000"; $PY $K/oft_gpu/pair_compare.py $RES/memg_$N $RES/memg_r3t2rtc14000_t2 $TF --names r7000,r14000 2>&1 | tail -8; } > $P/pod_compare_half.txt 2>&1
( cd $RES && tar -cf /work/pod_memg_rt_t2_7000.tar memg_$N )
$PY - <<'PYE' && say "POD_HALF_DONE" || say "POD_HALF_INCOMPLETE(HF へ上げられない)"
import os
from huggingface_hub import HfApi
P = os.path.expanduser("~/data/parc"); api = HfApi(token=open(P + "/.hf_token_main").read().strip()); R = "katsukiono/parc2026-box"
for src, dst in (("/work/pod_memg_rt_t2_7000.tar", "runs/pod1122/pod_memg_rt_t2_7000.tar"), (P + "/pod_compare_half.txt", "runs/pod1122/pod_compare_rt_t2_7000.txt")):
    api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=R, repo_type="dataset")
    assert any(f.path == dst and f.size == os.path.getsize(src) for f in api.list_repo_tree(R, path_in_repo="runs/pod1122", repo_type="dataset") if hasattr(f, "size")), dst
    print("  HF", dst, "OK")
PYE
