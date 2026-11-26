#!/bin/zsh
# 10/09 朝 r2t3f の最終版(katsukiono adapters/r2t3f_s0 の直下 = step 18000。途中 ckpt と違い ckpt_18000 という名前にならない)を Mac で測る。
#   eval_r2t3f_mac.sh が ckpt_13500 の cond3 を終えるのを待ち、そのループを止めてから同じ手順(train-cond 20 → cond3 40)。
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
OUT=work/logs/r2t3f_mac; DONE=$OUT/done.txt
until grep -q "^13500$" $DONE; do sleep 60; done
pkill -f "eval_r2t3f_mac.sh" ; sleep 2
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
PORT=8031; S=work/r2t3f_srv; n=18000
say "最終版(step 18000)を取得して R1 の上に焼く"
rm -rf work/adapters_r2t3f
HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - <<'PY' || { say "★ 取得失敗"; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t3f_s0/*"],
                  ignore_patterns=["*optimizer.pt", "adapters/r2t3f_s0/ckpt_*"], local_dir="work/adapters_r2t3f")
PY
AD=work/adapters_r2t3f/adapters/r2t3f_s0
for f in $AD/*__*_checkpoint.pt(N); do mv $f ${f:h}/${${f:t}/__/--}; done
rm -rf /tmp/r1model; mkdir -p /tmp/r1model
for f in work/f5rep27000_srv/model_weights/policy/*; do ln -s "$PWD/$f" /tmp/r1model/; done
ln -s "$PWD/work/f5rep27000_srv/model_weights/action_head--150000_checkpoint.pt" /tmp/r1model/
ln -s "$PWD/work/f5rep27000_srv/model_weights/proprio_projector--150000_checkpoint.pt" /tmp/r1model/
rm -rf $S; mkdir -p $S/model_weights
oft/venv/bin/python oft_gpu/soup_from_adapters.py --base /tmp/r1model --a $AD --b $AD --vendor finals_sub/vendor \
    --out $S/model_weights/policy > $OUT/bake_$n.log 2>&1 || { say "★ 焼き失敗: $(tail -2 $OUT/bake_$n.log)"; exit 1; }
cp work/f5rep27000_srv/policy_server.py $S/; ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
mv $S/model_weights/policy/action_head--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
mv $S/model_weights/policy/proprio_projector--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
ln -sfn $PWD/work/f5rep27000_srv/model_weights/hf_cache $S/model_weights/hf_cache
run() {
  local name=$1; shift
  oft/venv/bin/python $S/policy_server.py --port $PORT > $OUT/srv_$name.log 2>&1 &
  local SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; sleep 5; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT \
      --episodes 1 --max-steps 300 "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
  say "  $name: $(grep -E '累計' $OUT/$name.log | tail -1 | sed 's/.*累計/累計/') / $(grep -E '掴め|触れ' $OUT/$name.log | tail -2 | tr '\n' ' ')"
  kill $SRV; wait $SRV 2>/dev/null
}
say "最終版を測る(1) train-cond 20 課題"; run r2t3f18000_train --train-cond --limit 20
say "最終版を測る(2) cond3 40 課題"; run r2t3f18000_cond3 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0
echo $n >> $DONE; say "R2T3F_FINAL_DONE"
