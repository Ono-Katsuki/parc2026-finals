#!/bin/zsh
cd ~/dev/PARC2026_pre
while pgrep -f soup_from_adapters >/dev/null; do sleep 30; done; sleep 10; [ -f /tmp/bake_t3/model-00004-of-00004.safetensors ] || { echo BAKE_MISSING; exit 1; }
S=work/t3gv_srv; rm -rf $S; mkdir -p $S/model_weights
cp work/te_srv/policy_server.py $S/; ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
ln -sfn /tmp/bake_t3 $S/model_weights/policy
ln -sfn /tmp/bake_t3/action_head--150000_checkpoint.pt $S/model_weights/action_head--150000_checkpoint.pt
ln -sfn /tmp/bake_t3/proprio_projector--150000_checkpoint.pt $S/model_weights/proprio_projector--150000_checkpoint.pt
ln -sfn $PWD/work/f5rep27000_srv/model_weights/hf_cache $S/model_weights/hf_cache
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3gv; mkdir -p $OUT
run() { local name=$1; shift
  env "$@" oft/venv/bin/python $S/policy_server.py --port 8061 > $OUT/srv_$name.log 2>&1 & local SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/ && break; sleep 5; done
  venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
    --episodes 1 --max-steps 300 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0 --out $OUT/$name.json > $OUT/$name.log 2>&1
  kill $SRV; wait $SRV 2>/dev/null; echo "$(date +%H:%M) done $name $(grep 累計 $OUT/$name.log | tail -1 | sed 's/.*累計/累計/')"
}
run t3base PARC_TE_K=0
run t3gvss PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5
echo T3GV_DONE
