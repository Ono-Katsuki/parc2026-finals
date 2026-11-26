#!/bin/zsh
# 10/06 r2tsel(先生の手本を「もとの R1 の失敗が大づかみ型」の 2,114 本に絞った SFT、R1 から 18k)の最終評価を Mac で
#   (ユーザーの指示)。box と Mac は約 8% の本が入れ替わるので、比べる R1 も Mac で測る。
#   1) HF HF_MODELS_USER の adapters/r2tsel_s0/ckpt_18000 を取得 → R1(work/f5rep27000_srv の policy)の上に焼く → work/r2tsel18k_srv
#   2) t2col: R1 → r2tsel(各 72 タスク × 4 本、seed 200〜)  3) t2: r2tsel(R1 の Mac の値は work/ab_execK/eval_K8_t2)
#   nohup zsh work/r2tsel_mac_eval.sh > work/logs/r2tsel_mac_eval.log 2>&1 &
set -uo pipefail; setopt nullglob
# ★ 10/07 t2col の 2 タスク(皿を押す moved_level3/4_sample4)は Mac でも定義が無く collect_dpo が止まる → 70 タスクの一覧で。先の評価(pid 5919、r2tsel の t2)が終わってから始める
while kill -0 5919 2>/dev/null; do sleep 60; done
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PORT=8461; ROOT=work/r2tsel_eval; mkdir -p $ROOT work/logs work/t1csv
V=work/venv_oft/bin/python; AD=work/adapters/r2tsel/ckpt_18000; SRV=work/r2tsel18k_srv; R1=work/f5rep27000_srv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
if [ ! -f $SRV/model_weights/policy/config.json ]; then
  if [ ! -f $AD/adapter_model.safetensors ]; then
    say "1) HF から ckpt_18000 を取得"
    HF_TOKEN=$(cat ~/.hf_token_models) $V - <<'PY' || { say "★ 取得失敗"; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"],
                  allow_patterns=["adapters/r2tsel_s0/ckpt_18000/*"], local_dir="work/adapters/_dl_r2tsel")
PY
    mkdir -p work/adapters/r2tsel && mv work/adapters/_dl_r2tsel/adapters/r2tsel_s0/ckpt_18000 $AD && rm -rf work/adapters/_dl_r2tsel
  fi
  say "1) R1 の上に焼く(空き $(df -h / | tail -1 | awk '{print $4}'))"
  rm -rf work/m_r2tsel18k
  $V oft_gpu/soup_from_adapters.py --base $R1/model_weights/policy --a $AD --b $AD --vendor finals_sub/vendor --out work/m_r2tsel18k 2>&1 | tail -4
  [ -f work/m_r2tsel18k/config.json ] || { say "★ 焼きに失敗"; exit 1; }
  mkdir -p $SRV/model_weights/policy
  for f in policy_server.py requirements.txt THIRD_PARTY_LICENSES.md; do cp $R1/$f $SRV/; done
  [ -e $SRV/vendor ] || ln -s ../f5rep27000_srv/vendor $SRV/vendor
  [ -e $SRV/model_weights/hf_cache ] || ln -s ../../f5rep27000_srv/model_weights/hf_cache $SRV/model_weights/hf_cache
  mv work/m_r2tsel18k/*--150000_checkpoint.pt $SRV/model_weights/
  mv work/m_r2tsel18k/* $SRV/model_weights/policy/ && rmdir work/m_r2tsel18k
  say "   焼き上がり: $(ls $SRV/model_weights | tr '\n' ' ')"
fi
run_eval() {  # run_eval <名前> <SRV> <物差し> <タスク数>
  local name=$1 srv=$2 tf=$3 nt=$4 out=$ROOT/eval_$1
  [ -f "$out/DONE" ] && { say "[$name] 済み"; return 0; }
  say "== $name 開始($tf × 4 ep、seed 200)"
  oft/venv/bin/python $srv/policy_server.py --port $PORT > work/logs/srv_$name.log 2>&1 &
  local S=$!
  for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_$name.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; tail -5 work/logs/srv_$name.log; kill $S; return 1; }
  mkdir -p "$out"; local t0=$(date +%s)
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/evalcfg/$tf PARC_OUT="$out" PARC_MODEL_PATH="$srv/model_weights/policy" \
      PARC_T1_TASKS_CSV=work/t1csv/$name.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_$name.log 2>&1
  local rc=$?; kill $S 2>/dev/null; wait $S 2>/dev/null; sleep 5
  local n=$(ls "$out"/*.npz 2>/dev/null | wc -l | tr -d ' ')
  if [ "$rc" -eq 0 ] && [ "$n" -gt 0 ]; then touch "$out/DONE"; say "[$name] 完了 $(( ($(date +%s)-t0)/60 )) 分・$n タスク"
  else say "★ [$name] 空振り(rc=$rc npz=$n)"; tail -5 work/logs/eval_$name.log; fi
}
run_eval r1_t2col70 $R1 t2col70_tasks.txt 70
run_eval r2tsel_t2col70 $SRV t2col70_tasks.txt 70
say "R2TSEL_MAC_EVAL2_DONE"
