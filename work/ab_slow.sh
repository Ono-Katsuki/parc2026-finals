#!/bin/zsh
# 推論時の減速 A/B(2026-09-29)。f5rep 27k の並進 3 次元に PARC_ACT_SCALE を掛ける(サーバ側、[-1,1] clip、回転・グリッパは不変)。
# 物差し t2 40 タスク × 4 ep(seed 200〜)、Mac で決定的。基準は work/ab_execK/eval_K8_t2(09/17、同じサーバ・同じ重み、108/160)。
# 動機: R1 本評価 T2 の失敗は途中終了(衝突)が大半で時間切れは 34 本中 1 本。1.25 倍速は衝突 36→60。逆向きは未測定だった。
#   使い方: nohup zsh work/ab_slow.sh >> work/logs/ab_slow.log 2>&1     ノブ: SCALES="0.8" CHECK=1
# ★ 収集(mac_collect_alt4)は事前に止める(RAM 24GB で OFT サーバ 2 本は同居不可)。再開は手動:
#   nohup zsh work/mac_collect_alt4.sh >> work/logs/mac_collect_alt4.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; SRV=work/f5rep27000_srv; PORT=8460; ROOT=work/ab_slow
mkdir -p $ROOT work/logs work/t1csv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
BASE=work/ab_execK/eval_K8_t2

if [ -n "$(ps -axo command | grep -E 'collect_dp[o].py|mac_collect_t1[2]|mac_collect_al[t]')" ]; then
  say "★ 収集が動いている。止めてから実行する"; exit 1
fi

run_one() {  # $1=名前 $2=倍率 $3=タスク表 $4=タスク数
  local name=$1 S=$2 tf=$3 nt=$4 out=$ROOT/eval_$1
  [ -f "$out/DONE" ] && { say "[$name] 済み"; return 0; }
  say "== $name 開始(scale=$S, $(basename $tf) × 4 ep, seed 200)"
  PARC_ACT_SCALE=$S oft/venv/bin/python $SRV/policy_server.py --port $PORT > work/logs/srv_slow_$name.log 2>&1 &
  local SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_slow_$name.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; tail -5 work/logs/srv_slow_$name.log; kill $SP; return 1; }
  mkdir -p "$out"; local t0=$(date +%s)
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=$tf PARC_OUT="$out" PARC_MODEL_PATH="$SRV/model_weights/policy" \
      PARC_T1_TASKS_CSV=work/t1csv/slow_$name.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_slow_$name.log 2>&1
  local rc=$?; kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 5
  local n=$(ls "$out"/*.npz 2>/dev/null | wc -l | tr -d ' ')
  # ★ rc=0 でも 0 件のことがある([[parc2026-evaluate-sh-lies-rc0]])。件数で判定する
  if [ "$rc" -eq 0 ] && [ "$n" -eq "$nt" ]; then
    touch "$out/DONE"; say "[$name] 完了 $(( ($(date +%s)-t0)/60 )) 分 npz=$n"; return 0
  fi
  say "★ [$name] 空振り/欠け(rc=$rc npz=$n/$nt)"; tail -5 work/logs/eval_slow_$name.log; return 1
}

# 1) 等速で 2 タスクだけ流し、09/17 の基準と行動列がビット一致するか(収集器は 09/28 に変更あり)
if [ "${CHECK:-1}" = 1 ]; then
  head -2 work/evalcfg/t2_tasks.txt > $ROOT/check_tasks.txt
  run_one check_s10 1.0 $ROOT/check_tasks.txt 2 || exit 1
  if ./venv/bin/python work/ab_slow_compare.py identity $BASE $ROOT/eval_check_s10; then
    say "基準と一致: $BASE を対応比較の基準に使う"
  else
    say "★ 基準と不一致: 等速の基準も取り直す"; SCALES="1.0 ${SCALES:-0.8}"
  fi
fi

# 2) 減速の本走
for S in ${=SCALES:-0.8}; do
  tag=s${S//./}
  run_one $tag $S work/evalcfg/t2_tasks.txt 40 || continue
  if [ "$S" = "1.0" ]; then BASE=$ROOT/eval_$tag; continue; fi
  say "== $tag vs 基準($BASE)"
  ./venv/bin/python work/ab_slow_compare.py paired $BASE $ROOT/eval_$tag
done
say "AB_SLOW_DONE"
