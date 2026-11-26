#!/bin/zsh
# ★ rb 版(2026-09-21): 物差しは task_id 一致だけ除外し、同じ基タスク×同カテゴリは除外しない(EXCL_BASE=0)。
#   通常プール(DEDUPE2)と自分の両方で id 重複を落とす。出力は pool_*_rb。
# 次ラウンド(T1/T2)用の教師データを Mac で常時収集する(2026-09-12)。
#   教師 = f5rep ckpt_27000(R1 提出、T2 1 位)の焼き込み。提出サーバ(finals_sub/policy_server.py、msgpack)を MPS で立てる。
#   収集 = work/collect_dpo.py(成功 = done ∧ 非衝突 だけ保存 = 棄却サンプリング済み)。物差し(t2_tasks 40 / t1_ruler 90 / eval7)は除外。
#   多様性 = 7 カテゴリを回し、パスごとに seed をずらし、rp_pick_tasks --dedupe で未収集タスクを優先。
#   品質の選抜(jerk 上位除外・時間切れ除外・重複除去)は学習時に make_mix / build_fast_data で掛ける。
#   使い方: nohup zsh work/mac_collect_t12.sh > work/mac_collect_t12.log 2>&1 &   止める: kill $(cat work/mac_collect_t12.pid)
#   ノブ: CATS EP TAKE SEED0 MIN_FREE_GB POOL SRV
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PY=./venv/bin/python; SRV_PY=${SRV_PY:-oft/venv/bin/python}  # ★サーバは fork transformers 4.40.1+tokenizers 0.19 の oft/venv で立てる(./venv は tokenizers 0.22 で起動不能)
SRV=${SRV:-work/f5rep27000_srv}; POOL=${POOL:-work/pool_mac_t12_rb}; DEDUPE2=${DEDUPE2:-work/pool_mac_t12}; EXCL_BASE=${EXCL_BASE:-0}; PORT=${PORT:-8450}
CATS=${CATS:-"Background Textures|Light Conditions|Objects Layout|Robot Initial States|Sensor Noise|Camera Viewpoints"}  # Language は採点外(09/21 に外した)
EP=${EP:-4}; TAKE=${TAKE:-6}; SEED0=${SEED0:-1200}; MAX_STEPS=${MAX_STEPS:-300}; MIN_FREE_GB=${MIN_FREE_GB:-12}
mkdir -p "$POOL" work/logs work/t1csv; echo $$ > "${PIDFILE:-work/mac_collect_t12.pid}"
[ -f "$SRV/model_weights/policy/config.json" ] || { say "★ 教師サーバが無い: $SRV"; exit 1; }

# 学習/評価(π のレグ評価)が動いている間は待つ(RAM 24GB を共有できない)
# ★ 待つ相手は WAIT_PAT で切替(π 教師で回すときは自分の finals_pi サーバに一致しないよう別パターンを渡す)
WAIT_PAT=${WAIT_PAT:-"train_sft_pi05|eval_t3_polic[y]|finals_pi/policy_serve[r]"}
wait_quiet() { while pgrep -f "$WAIT_PAT" > /dev/null; do sleep 120; done; }

export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
start_server() {
  wait_quiet
  "$SRV_PY" "$SRV/policy_server.py" --port "$PORT" > work/logs/mac_t12rb_server.log 2>&1 &
  SRVPID=$!
  for i in {1..120}; do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
    grep -q Traceback work/logs/mac_t12rb_server.log 2>/dev/null && { say "★ サーバ起動失敗"; tail -12 work/logs/mac_t12rb_server.log; return 1; }
    sleep 5
  done
  return 1
}
stop_server() { kill ${SRVPID:-0} 2>/dev/null; sleep 3; }
trap 'stop_server; say "停止"; exit 0' TERM INT

start_server || exit 1
say "教師 $SRV / プール $POOL / カテゴリ $CATS / :$PORT"
# ★ 09/28 足し増し(ユーザーの指示): 40 本未満で、この系統の未収集 id が 0 のセルを、既存タスクの init 5 番目以降で追加収集。
#   接尾辞 _i4・seed は SEED0+400(通常 pass は SEED0+pass*10 で pass<40 なので重ならない)。埋まったセルは自動で外れる
TOPUP_OFF=${TOPUP_OFF:-4}; TOPUP_N=${TOPUP_N:-8}; SPREAD_N=${SPREAD_N:-0}   # spread: 別 init ブロックでの集め直し。09/28 配置ずらし評価で差なし → 既定 0(ユーザーの指示)。使うなら SPREAD_N=3(約 1h/レッグ)
"$PY" work/gap_counts.py --out work/evalcfg/gap_counts.json > work/logs/mac_t12rb_gap_topup.log 2>&1 || say "(gap_counts 失敗)"
"$PY" work/topup_pick.py --gap work/evalcfg/gap_counts.json --pools "$POOL,$DEDUPE2" --suffix "_i$TOPUP_OFF" --per-cell "$TOPUP_N" --spread "$SPREAD_N" \
     --out work/t1csv/mac_t12_topup.txt > work/logs/mac_t12rb_topup_pick.log 2>&1 || say "(topup_pick 失敗)"
if [ -s work/t1csv/mac_t12_topup.txt ]; then
  m=$(grep -c "" work/t1csv/mac_t12_topup.txt); say "足し増し: $m タスク × $EP ep(init +$TOPUP_OFF)"; grep '→' work/logs/mac_t12rb_topup_pick.log
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/t1csv/mac_t12_topup.txt PARC_TASKS_LENIENT=1 \
      PARC_OUT="$POOL" PARC_SEED0="$((SEED0 + 400 + TOPUP_OFF * 10))" PARC_MAX_STEPS="$MAX_STEPS" PARC_INIT_OFF="$TOPUP_OFF" PARC_SUFFIX="_i$TOPUP_OFF" \
      PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV="work/t1csv/mac_t12_topup.csv" \
      "$PY" work/collect_dpo.py "$EP" 100000 > work/logs/mac_t12rb_collect_topup.log 2>&1
  grep -E "完了:|Traceback|RuntimeError" work/logs/mac_t12rb_collect_topup.log | tail -2
fi
# ★ 09/28 spread(ユーザーの指示): 既存タスクを未使用の init ブロックで集め直す。seed は SEED0+400+off*10(通常 pass と重ならない)
spread_run() {  # 直前の topup_pick が書いた .off<k> を全部回す。回したファイル数を SPREAD_FILES に入れる
  SPREAD_FILES=0
  for sf in work/t1csv/mac_t12_topup.txt.off*; do
    k=${sf##*.off}; m=$(grep -c "" "$sf"); say "spread: init +$k で $m タスク × $EP ep"
    env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official \
        PARC_TC=work/evalcfg/tc.json PARC_TASKS="$sf" PARC_TASKS_LENIENT=1 \
        PARC_OUT="$POOL" PARC_SEED0="$((SEED0 + 400 + k * 10))" PARC_MAX_STEPS="$MAX_STEPS" PARC_INIT_OFF="$k" PARC_SUFFIX="_i$k" \
        PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV="work/t1csv/mac_t12_spread_$k.csv" \
        "$PY" work/collect_dpo.py "$EP" 100000 > "work/logs/mac_t12rb_collect_spread_$k.log" 2>&1
    grep -E "完了:|Traceback|RuntimeError" "work/logs/mac_t12rb_collect_spread_$k.log" | tail -2
    SPREAD_FILES=$((SPREAD_FILES + 1))
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" || { say "サーバ再起動"; stop_server; start_server || exit 1; }
  done
}
spread_run
# ★ 09/29 広域 init(ユーザーの指示): SPREAD_LOOP=1 なら通常 pass の前に spread を繰り返す。
#   1 周 = カテゴリごとに SPREAD_N セル × 1 ブロック(使用ブロックが最少のセルから、若いブロック 4,8,12,… から埋まる)。
#   ブロック数は全 Mac プール(OFT/π)横断で数えるので 2 教師で別ブロックを分担する。Objects Layout は init が 1 つなので対象外。
#   候補が尽きるか、3 周続けてプールが増えなければ通常 pass(新しい id)に戻る。
if [ "${SPREAD_LOOP:-0}" = 1 ] && [ "$SPREAD_N" -gt 0 ]; then
  round=0; stall=0
  while :; do
    round=$((round + 1))
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -ge "$MIN_FREE_GB" ] || { say "★ 空き ${free}GB < ${MIN_FREE_GB}GB。収集を止める"; stop_server; exit 0; }
    if pgrep -f "$WAIT_PAT" > /dev/null; then say "評価/学習を検出 → 一時停止"; stop_server; start_server || exit 1; fi
    before=$(ls "$POOL"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    "$PY" work/gap_counts.py --out work/evalcfg/gap_counts.json > work/logs/mac_t12rb_gap_spread.log 2>&1 || { say "(gap_counts 失敗 → 通常 pass へ)"; break; }
    "$PY" work/topup_pick.py --gap work/evalcfg/gap_counts.json --pools "$POOL,$DEDUPE2" --suffix "_i$TOPUP_OFF" --per-cell 0 --spread "$SPREAD_N" \
         --out work/t1csv/mac_t12_topup.txt > work/logs/mac_t12rb_spread_pick_$round.log 2>&1 || { say "(spread pick 失敗 → 通常 pass へ)"; break; }
    say "広域 init 周 $round: $(tail -1 work/logs/mac_t12rb_spread_pick_$round.log)"
    spread_run
    [ "$SPREAD_FILES" -eq 0 ] && { say "広域 init の候補が尽きた → 通常 pass へ"; break; }
    now=$(ls "$POOL"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    if [ "$now" -eq "$before" ]; then stall=$((stall + 1)); [ "$stall" -ge 3 ] && { say "★ 広域 init が 3 周続けて増えない → 通常 pass へ"; break; }; else stall=0; fi
  done
fi
pass=0
while :; do
  pass=$((pass + 1))
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -ge "$MIN_FREE_GB" ] || { say "★ 空き ${free}GB < ${MIN_FREE_GB}GB。収集を止める"; break; }
  # 評価が始まったらサーバを落として待ち、終わったら立て直す
  if pgrep -f "$WAIT_PAT" > /dev/null; then say "評価/学習を検出 → 一時停止"; stop_server; start_server || exit 1; fi
  # ★ 09/25 ユーザーの指示: pass ごとに (カテゴリ×基タスク) の採用本数を数え、薄いセルから引く。薄いカテゴリは TAKE を 1.5 倍
  "$PY" work/gap_counts.py --out work/evalcfg/gap_counts.json > work/logs/mac_t12rb_gap_${pass}.log 2>&1 || say "(gap_counts 失敗 → 通常順)"
  IFS='|' read -rA CA <<< "$CATS"
  for cat in "${CA[@]}"; do
    tf=work/t1csv/mac_t12_${pass}_$(echo "$cat" | tr ' ' '_').txt
    TAKE_CAT=$("$PY" - "$cat" "$TAKE" <<'PYT' 2>/dev/null || echo "$TAKE"
import json, sys
cat, take = sys.argv[1], int(sys.argv[2])
g = json.load(open("work/evalcfg/gap_counts.json")); tot = {c: sum((x["succ"] if isinstance(x, dict) else x) for x in v.values()) for c, v in g.items() if c != "Language Instructions"}
print(int(take * 1.5) if tot and tot.get(cat, 0) < 0.85 * max(tot.values()) else take)
PYT
)
    "$PY" oft_gpu/rp_pick_tasks.py --tc work/evalcfg/tc.json --cat "$cat" \
      --exclude work/evalcfg/t2_tasks.txt --exclude work/evalcfg/t1_ruler_tasks.txt --exclude work/evalcfg/t2b_tasks.txt --exclude work/evalcfg/t1b_tasks.txt \
      --exclude-csv work/eval7/eval_set_7cat.csv --exclude-csv work/eval7/eval_set_7cat_confirm.csv \
      --exclude-csv work/eval7/eval_set_noise_strat.csv \
      --exclude-base "$EXCL_BASE" --dedupe "$POOL" --dedupe "$DEDUPE2" --gap-json work/evalcfg/gap_counts.json --skip-base work/evalcfg/unsolvable_base.txt --seed $((20260912 + pass)) --out "$tf" > work/logs/mac_t12rb_pick_${pass}.log 2>&1 || { say "★ pick 失敗 $cat"; continue; }
    off=0   # gap 順は毎 pass 先頭が最も薄いセル(既存はプール dedupe で消える)ので常に先頭から
    sed -n "$((off + 1)),$((off + TAKE_CAT))p" "$tf" | grep -v -x -F -f work/evalcfg/t2_tasks.txt | grep -v -x -F -f work/evalcfg/t1_ruler_tasks.txt > "$tf.slice" || true
    m=$(grep -c "" "$tf.slice"); [ "$m" -eq 0 ] && continue
    before=$(ls "$POOL"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    say "pass $pass [$cat] $m タスク × $EP ep(プール $before 本)"
    env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official \
        PARC_TC=work/evalcfg/tc.json PARC_TASKS="$tf.slice" PARC_TASKS_LENIENT=1 \
        PARC_OUT="$POOL" PARC_SEED0="$((SEED0 + pass * 10))" PARC_MAX_STEPS="$MAX_STEPS" \
        PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV="work/t1csv/mac_t12_${pass}.csv" \
        "$PY" work/collect_dpo.py "$EP" 100000 > work/logs/mac_t12rb_collect_${pass}_$(echo "$cat" | tr ' ' '_').log 2>&1
    grep -E "完了:|Traceback|RuntimeError" work/logs/mac_t12rb_collect_${pass}_$(echo "$cat" | tr ' ' '_').log | tail -2
    now=$(ls "$POOL"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    [ "$now" -eq "$before" ] && { fails=$((${fails:-0} + 1)); [ "$fails" -ge 3 ] && { say "★ 3 回連続で増えない。止める"; stop_server; exit 1; }; } || fails=0
    # サーバが死んでいたら立て直す
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" || { say "サーバ再起動"; stop_server; start_server || exit 1; }
  done
  "$PY" oft_gpu/rp_tally.py --pool "$POOL" --brief 2>/dev/null | tail -8
done
stop_server
say "MAC_COLLECT_T12_DONE $(ls "$POOL"/*.npz 2>/dev/null | wc -l) ファイル"
