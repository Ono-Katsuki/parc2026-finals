#!/bin/zsh
# 10/07 r2t3x(T3 向けの汎化レッグ、R1 から 9k)を Mac の T3 ベンチ(work/t3_bench 34 タスク × 1 本、300 step)で測る。比べる R1 は 10/03 の 0/34(掴み 6)。
#   1) HF HF_MODELS_USER adapters/r2t3x_s0/ckpt_9000 を待って取る → R1 の上に焼く(work/r2t3x9k_srv)
#   2) Mac の t2col70 評価(r2tsel_mac_eval2.sh)が r2tsel の段にいれば止める(collect_dpo はタスク単位で再開できる)→ T3 ベンチ → t2col70 を起動し直す
#   nohup zsh work/r2t3x_mac_eval.sh > work/logs/r2t3x_mac_eval.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
V=work/venv_oft/bin/python; AD=work/adapters/r2t3x/ckpt_9000; SRV=work/r2t3x9k_srv; R1=work/f5rep27000_srv; PORT=8017
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say "HF の ckpt_9000 を待つ"
until HF_TOKEN=$(cat ~/.hf_token_models) $V - <<'PY' 2>/dev/null
import os, sys
from huggingface_hub import HfApi
fs = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files("HF_MODELS_USER/parc2026-models", repo_type="dataset")
sys.exit(0 if "adapters/r2t3x_s0/ckpt_9000/adapter_model.safetensors" in fs else 1)
PY
do sleep 300; done
if [ ! -f $AD/adapter_model.safetensors ]; then
  say "1) HF から ckpt_9000 を取得"
  HF_TOKEN=$(cat ~/.hf_token_models) $V - <<'PY' || { say "★ 取得失敗"; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"],
                  allow_patterns=["adapters/r2t3x_s0/ckpt_9000/*"], local_dir="work/adapters/_dl_r2t3x")
PY
  mkdir -p work/adapters/r2t3x && mv work/adapters/_dl_r2t3x/adapters/r2t3x_s0/ckpt_9000 $AD && rm -rf work/adapters/_dl_r2t3x
fi
# 頭部の名前は HF では "--" が "__" になっている(box_chain の r1base_prepare と同じ直し)
for f in $AD/*__*_checkpoint.pt; do mv "$f" "$(dirname $f)/$(basename $f | sed 's/__/--/')"; done
if [ ! -f $SRV/model_weights/policy/config.json ]; then
  say "1) R1 の上に焼く(空き $(df -h / | tail -1 | awk '{print $4}'))"
  rm -rf work/m_r2t3x9k
  $V oft_gpu/soup_from_adapters.py --base $R1/model_weights/policy --a $AD --b $AD --vendor finals_sub/vendor --out work/m_r2t3x9k 2>&1 | tail -3
  [ -f work/m_r2t3x9k/config.json ] || { say "★ 焼きに失敗"; exit 1; }
  mkdir -p $SRV/model_weights/policy
  for f in policy_server.py requirements.txt THIRD_PARTY_LICENSES.md; do cp $R1/$f $SRV/; done
  [ -e $SRV/vendor ] || ln -s ../f5rep27000_srv/vendor $SRV/vendor
  [ -e $SRV/model_weights/hf_cache ] || ln -s ../../f5rep27000_srv/model_weights/hf_cache $SRV/model_weights/hf_cache
  mv work/m_r2t3x9k/*--150000_checkpoint.pt $SRV/model_weights/
  mv work/m_r2t3x9k/* $SRV/model_weights/policy/ && rmdir work/m_r2t3x9k
fi
# 2) Mac の t2col70 評価の r2tsel の段を止める(R1 の段は終わるまで待つ)
until [ -f work/r2tsel_eval/eval_r1_t2col70/DONE ]; do sleep 120; done
for p in $(pgrep -f "zsh work/r2tsel_mac_eval2.sh") $(pgrep -f "until grep -qE \"MARGIN_DONE"); do kill $p 2>/dev/null; done
pkill -f "work/collect_dpo.py 4 70"; pkill -f "r2tsel18k_srv/policy_server.py"; sleep 10
say "t2col70 の r2tsel の段を止めた(タスク単位で再開できる)→ T3 ベンチ"
OUT=work/logs/t3b_1007; CH=$OUT/chunks_r2t3x; mkdir -p $CH
oft/venv/bin/python $SRV/policy_server.py --port $PORT > $OUT/srv_r2t3x.log 2>&1 &
S=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; grep -q Traceback $OUT/srv_r2t3x.log && break; sleep 5; done
files=(${(f)"$(ls work/t3_bench/*.bddl)"}); i=1; k=0
while (( i <= ${#files} )); do
  k=$((k+1)); d=$CH/c$k; mkdir -p $d
  for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:$PORT --limit 0 --episodes 1 --max-steps 300 --out $CH/c$k.json > $CH/c$k.log 2>&1
  say "  r2t3x chunk $k $(grep -oE '★ 成功 [0-9]+/[0-9]+' $CH/c$k.log | tail -1)"
  i=$((i+5))
done
kill $S 2>/dev/null; sleep 10
say "T3 ベンチ 終了 → t2col70(r2tsel)を再開"
nohup zsh work/r2tsel_mac_eval2.sh >> work/logs/r2tsel_mac_eval2.log 2>&1 &
say "R2T3X_MAC_DONE"
