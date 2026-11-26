#!/bin/zsh
# 10/19 R3 の物差し u55: T3 生成器のうち未学習・不可能リスト外の 55 課題(work/evalcfg/t3_u55.txt、work/t3_u55)。
#  1) 公式風 init を学習に使っていない種 961 で 2 本ずつ合成(make_init_synth、土台 t3x_base → t3_pool_init → 同場面借用、直立の基準 = 人手 L90+L10)→ work/t3_u55_init
#  2) 今の T3 提出モデル(t3zip_srv、env なし起動 = 採点と同じ)で摂動なし 2 本ずつ → work/logs/t3gv/u55_plain.json(R3 の基準値)
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3gv; mkdir -p $OUT work/t3_u55_init
TASKS=$(grep -v '^#' work/evalcfg/t3_u55.txt | grep -v '^$' | paste -sd, -)
echo "$(date '+%m/%d %H:%M') init 合成 開始"
venv/bin/python work/make_init_synth.py --bddl-dir work/t3_train --base-dir work/t3x_base --base-fallback work/t3_pool_init \
  --human work/pool_human_l90l10 --out work/t3_u55_init --n 2 --tries 250 --seed 961 --tasks "$TASKS" > work/logs/u55_init.log 2>&1
echo "$(date '+%m/%d %H:%M') init 合成 終了: $(ls work/t3_u55_init/*.pruned_init 2>/dev/null | wc -l | tr -d ' ') / 55 課題"
PY=$PWD/oft/venv/bin/python
(cd $PWD/work/t3zip_srv && env -i HOME=$HOME PATH=/usr/bin:/bin $PY policy_server.py --port 8061 > $OLDPWD/$OUT/srv_u55.log 2>&1) &
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8061/health && break; sleep 5; done
SRV=$(lsof -ti tcp:8061 -sTCP:LISTEN | head -1); echo "$(date '+%m/%d %H:%M') server pid $SRV"
venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_u55 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8061 \
  --episodes 2 --max-steps 300 --init-dir work/t3_u55_init --limit 0 --out $OUT/u55_plain.json > $OUT/u55_plain.log 2>&1
echo "$(date '+%m/%d %H:%M') done u55_plain $(grep 累計 $OUT/u55_plain.log | tail -1 | sed 's/.*累計/累計/')"
[ -n "$SRV" ] && kill $SRV
echo U55_DONE
