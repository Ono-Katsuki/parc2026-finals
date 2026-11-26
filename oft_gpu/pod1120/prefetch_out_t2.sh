#!/bin/bash
# ★ 11/21 夜 T2 の 2 本目のレグ(14k): 1 本目の Pod で EGL 再生した出力(HF runs/pod1120/rt_t2_out.tar)を取って置き、再生の段(約 100 分)を飛ばす。
#   束の tasks.txt の全部に出力があるときだけ 印 render・hf_out を付ける(1 本でも欠けたら付けない = run_t2rt.sh が欠けた分だけ再生する)。印 PREFETCH_DONE
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_pi/bin/python; ST=$P/stamps_rt2; B=$P/rt_t2; mkdir -p $ST $P/r3gen /work/dl
t=$(HF_HUB_ENABLE_HF_TRANSFER=1 HF_TOKEN=$(cat $P/.hf_token_main) $PY -c "from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', 'runs/pod1120/rt_t2_out.tar', repo_type='dataset', local_dir='/work/dl'))" | tail -1) || { echo "★ 取れない"; exit 1; }
tar -xf "$t" -C $P/r3gen --no-same-owner && rm -f "$t" || { echo "★ 展開失敗"; exit 1; }
$PY - $B/tasks.txt $P/r3gen/rt_t2_out <<'PYE'
import sys, os
ts = [l.strip() for l in open(sys.argv[1]) if l.strip()]
fs = [f for f in os.listdir(sys.argv[2]) if f.endswith(".npz")]
miss = [t for t in ts if not any(f.startswith(t) for f in fs)] if len(ts) != len(fs) else []
print(f"束 {len(ts)} 本・出力 {len(fs)} 本・欠け {len(miss)}", fs[:1], ts[:1])
sys.exit(0 if len(fs) >= len(ts) and not miss else 2)
PYE
rc=$?
[ $rc = 0 ] && touch $ST/render $ST/hf_out && echo "PREFETCH_DONE 印 render・hf_out"
[ $rc = 0 ] || echo "★ 欠けあり → 印は付けない"
