#!/bin/bash
# ★ 11/04 T1 の判定を Pod(EGL)で: 練習の収集が全部抜けてから、r3t1ms 14k(出発点)と r3t1ms4 14k(最終)を T1 memG(r3t1m_memE.txt)で並べて測り、対で比べる。
#   T2 の学習と重なる(GPU: サーバ 4 本 約 40GB + 学習 約 21GB)。結果は HF HF_MODELS_USER data/pod1103/ へ。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; TF=$P/r3t1m_memE.txt
say() { echo "$(date -u '+%m/%d %H:%M:%S') pod_t1eval: $*"; }
until [ "$(ls /work/dag_t2/worker_*.exit 2>/dev/null | wc -l)" -ge 4 ]; do sleep 120; done
say "練習の収集が抜けた → T1 の memG"
bash $K/oft_gpu/pod1103/pod_memg.sh r3t1msc14000_t1 /work/r3t1ms_c14000/policy $TF 2 8590 >> $P/pod_t1eval.log 2>&1 &
A=$!
bash $K/oft_gpu/pod1103/pod_memg.sh r3t1ms4c14000_t1 /work/pi/runs/pi_r3t1ms4/checkpoint $TF 2 8594 >> $P/pod_t1eval.log 2>&1 &
B=$!
wait $A $B
{ echo "== Pod T1 memG: r3t1ms4 14k vs r3t1ms 14k"; $PY $K/oft_gpu/pair_compare.py $P/results/memg_r3t1ms4c14000_t1 $P/results/memg_r3t1msc14000_t1 $TF --names r3t1ms4,r3t1ms 2>&1 | tail -8; } | tee -a $P/pod_compare.txt
( cd $P/results && tar -cf /work/pod_memg_t1.tar memg_r3t1msc14000_t1 memg_r3t1ms4c14000_t1 )
HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='/work/pod_memg_t1.tar', path_in_repo='data/pod1103/pod_memg_t1.tar', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')
api.upload_file(path_or_fileobj='$P/pod_compare.txt', path_in_repo='data/pod1103/pod_compare.txt', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')
print('HF_OK')"
say "POD_T1EVAL_DONE"
