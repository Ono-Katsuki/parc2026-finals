#!/bin/zsh
# 10/03 夜(ユーザーの指示): R1 と r2lang / r2laux / r2lcon の 18k を T3 ベンチ(work/t3_bench 34 タスク × 1 本、300 step)で比べる。
#   R1 は手元のサーバ、3 本は HF のアダプタ(1.3GB × 3)を R1 の上に焼いて /tmp/t3bake(15GB、同じ場所に上書き)。ユーザー確認済みの容量
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/lang_swap/t3bench.pid
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
PORT=8016; OUT=work/logs/t3b_1003; mkdir -p $OUT work/adapters_r2
# アダプタの取得は裏で(ネットワーク待ち)
( for leg in r2lcon r2laux r2lang; do
    [ -s work/adapters_r2/${leg}_s0/adapter_model.safetensors ] && continue
    HF_TOKEN=$(cat ~/.hf_token_models) ./venv/bin/python - $leg <<'PY' || echo "★ $leg の取得失敗"
import os, sys
from huggingface_hub import snapshot_download
leg = sys.argv[1]
fs = ["adapter_model.safetensors", "adapter_config.json", "action_head--150000_checkpoint.pt",
      "proprio_projector--150000_checkpoint.pt", "README.md", "trainer_state.json"]
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"],
                  allow_patterns=[f"adapters/{leg}_s0/{f}" for f in fs], local_dir="work/adapters_r2/_dl")
print("DL_DONE", leg)
PY
    mv work/adapters_r2/_dl/adapters/${leg}_s0 work/adapters_r2/${leg}_s0
  done; echo ALL_DL_DONE ) > $OUT/download.log 2>&1 &
DLPID=$!
run_bench() {  # run_bench <名前> <サーバのディレクトリ>
  local name=$1 srv=$2 CH=$OUT/chunks_$1 SRV i k d f
  mkdir -p $CH
  oft/venv/bin/python $srv/policy_server.py --port $PORT > $OUT/srv_$name.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do
    curl -s -o /dev/null http://127.0.0.1:$PORT/ && break
    grep -q Traceback $OUT/srv_$name.log && { say "★ $name のサーバ起動失敗"; kill $SRV 2>/dev/null; return 1; }
    sleep 5
  done
  say "$name: サーバ起動"
  local files=(${(f)"$(ls work/t3_bench/*.bddl)"}); i=1; k=0
  while (( i <= ${#files} )); do
    k=$((k+1)); d=$CH/c$k; mkdir -p $d
    for f in ${files[$i,$((i+4))]}; do ln -sf "$PWD/$f" "$d/"; done
    venv/bin/python work/eval_t3_policy.py --bddl-dir $d --server-url http://127.0.0.1:$PORT --limit 0 --episodes 1 \
        --max-steps 300 --out $CH/c$k.json > $CH/c$k.log 2>&1
    say "  $name chunk $k $(grep -oE '★ 成功 [0-9]+/[0-9]+' $CH/c$k.log | tail -1)"
    i=$((i+5))
  done
  kill $SRV 2>/dev/null; sleep 15
  say "$name: 終了"
}
say "R1 から"
run_bench r1 work/f5rep27000_srv
wait $DLPID; say "アダプタ: $(grep -c DL_DONE $OUT/download.log) 本取得 / $(grep '★' $OUT/download.log | head -2)"
for leg in r2lcon r2laux r2lang; do
  AD=work/adapters_r2/${leg}_s0
  [ -s $AD/adapter_model.safetensors ] || { say "★ $leg のアダプタが無い"; continue; }
  say "$leg を焼く(R1 の上、/tmp/t3bake に上書き)"
  oft/venv/bin/python oft_gpu/soup_from_adapters.py --base /tmp/r1model --a $AD --b $AD --vendor finals_sub/vendor \
      --out /tmp/t3bake > $OUT/bake_$leg.log 2>&1 || { say "★ $leg の焼き失敗: $(tail -2 $OUT/bake_$leg.log)"; continue; }
  S=/tmp/t3srv_$leg; mkdir -p $S/model_weights
  cp work/f5rep27000_srv/policy_server.py $S/
  ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
  ln -sfn /tmp/t3bake $S/model_weights/policy
  ln -sf /tmp/t3bake/action_head--150000_checkpoint.pt $S/model_weights/
  ln -sf /tmp/t3bake/proprio_projector--150000_checkpoint.pt $S/model_weights/
  ln -sfn $PWD/work/f5rep27000_srv/model_weights/hf_cache $S/model_weights/hf_cache
  run_bench $leg $S
done
say "T3BENCH_DONE"
