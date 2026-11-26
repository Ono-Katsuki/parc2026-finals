#!/bin/zsh
# 10/04 夜(ユーザーの指示): T3 ベンチが終わったら Mac で (1) DPO の試運転(3 step、MPS)
#   (2) 本当の位置を使う安全フィルタ(PARC_ORACLE_AVOID=1)を付けた R1 で、まず 2 タスク、次に t2 全部(40 × 4、seed 200)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/lang_swap/night_1004.pid
until grep -q "T3BENCH_DONE" work/logs/t3bench_r2.log 2>/dev/null; do sleep 60; done
sleep 30
say "(1) DPO の試運転"
mkdir -p /tmp/dpo_grp/own
for f in $(ls work/pool_mac_t12/*.npz | head -3); do ln -sf $PWD/$f /tmp/dpo_grp/own/; done
echo '{"own": 8}' > /tmp/dpo_grp/GROUPS.json
PYTHONPATH="$PWD/oft" oft/venv/bin/python oft/train_oft_sft.py --model /tmp/r1model --vendor "$PWD/finals_sub/vendor" \
    --data /tmp/dpo_grp --loader "$PWD/work" --meta /tmp/none.json --out /tmp/dpo_out --steps 3 --save-every 3 \
    --batch 1 --accum 1 --lr 1e-4 --seed 0 --dpo-pairs work/dpo_pairs/contact_pairs.json --dpo-root work \
    --dpo-weight 1.0 --dpo-max 40 --dpo-batch 1 > work/logs/dpo_smoke.log 2>&1
say "DPO 試運転 rc=$?: $(grep -E '★ DPO|^step|保存|Traceback|Error' work/logs/dpo_smoke.log | tail -5 | tr '\n' ' ')"
say "(2) 安全フィルタの上限"
SRV=work/f5rep27000_srv; PORT=8017
oft/venv/bin/python $SRV/policy_server.py --port $PORT > work/logs/srv_oracle.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; sleep 5; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
ev() {  # ev <名前> <タスクの一覧> <タスク数>
  env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=$2 PARC_OUT=work/eval_oracle/$1 PARC_MODEL_PATH=$SRV/model_weights/policy \
      PARC_T1_TASKS_CSV=work/t1csv/oracle_$1.csv PARC_ORACLE_AVOID=1 \
      ./venv/bin/python work/collect_dpo.py 4 $3 > work/logs/oracle_$1.log 2>&1
  say "  $1: $(grep '完了:' work/logs/oracle_$1.log | tail -1)"
}
ev quick work/evalcfg/oracle_quick.txt 2
ev t2 work/evalcfg/t2_tasks.txt 40
kill $SP 2>/dev/null
say "NIGHT1004_DONE"
