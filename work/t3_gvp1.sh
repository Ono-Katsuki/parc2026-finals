#!/bin/zsh
# 10/18 T3 に gvP1(gvSS + 終点固定)を掛ける。10/14 は gvSS 15/40 < 素 18/40(時間切れ)で後処理なしに。終点固定は T2 で 300 打ち切り 4 本を成功に変えた
#   焼きは提出 zip から work/bake_t3 に取り出し(分割 4 本の sha = records/2026-10-14/t3_final_shards_sha.txt)。gvP1 → 素(決定性の確認、10/14 の t3base と行動列一致のはず)
cd ~/dev/PARC2026_pre
B=$PWD/work/bake_t3
S=work/t3gv_srv; rm -rf $S; mkdir -p $S/model_weights
cp work/te_srv/policy_server.py $S/; ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
ln -sfn $B $S/model_weights/policy
ln -sfn $B/action_head--150000_checkpoint.pt $S/model_weights/action_head--150000_checkpoint.pt
ln -sfn $B/proprio_projector--150000_checkpoint.pt $S/model_weights/proprio_projector--150000_checkpoint.pt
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
run t3gvp1 PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100
run t3base2 PARC_TE_K=0
echo T3GVP1_DONE
