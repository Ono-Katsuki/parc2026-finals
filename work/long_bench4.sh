#!/bin/zsh
# 10/14 夜 ユーザーの指示: 提出の組(T1 = R1 + gvSS、T2 = r2t1sel 18k + gvSS)を長い物差しで後処理なしと対応比較。
#   t2 = evalcfg/t2_tasks.txt 40 課題 × 4 ep、t1r = t1_ruler_tasks.txt 90 課題 × 4 ep、seed 200〜(ab_exec_k.sh と同じ呼び方、Mac で決定的)
#   R1 の t2 後処理なしは work/ab_execK/eval_K8_t2(09/17、S108)を再利用(同じ重み・同じハーネス)。それ以外は全部測る。
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
LP=$HOME/dev/LIBERO-plus; PORT=8470; ROOT=work/long_bench; mkdir -p $ROOT work/logs work/t1csv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$PWD" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
lb() {  # lb <名前> <サーバ dir> <t2|t1r> <環境変数...>
  local name=$1 srv=$2 set=$3; shift 3
  local tf nt; case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
  local out=$ROOT/eval_$name
  [ -f "$out/DONE" ] && { say "[$name] 済み"; return 0; }
  say "== $name 開始($tf × 4 ep)"
  env "$@" oft/venv/bin/python $srv/policy_server.py --port $PORT > work/logs/srv_lb_$name.log 2>&1 &
  local S=$!
  for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_lb_$name.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗 $name"; tail -5 work/logs/srv_lb_$name.log; kill $S; return 1; }
  mkdir -p "$out"
  env PARC_REC_JOINT=1 PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
      PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/evalcfg/$tf PARC_OUT="$out" PARC_MODEL_PATH="$srv/model_weights/policy" \
      PARC_T1_TASKS_CSV=work/t1csv/lb_$name.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_lb_$name.log 2>&1
  local rc=$?; kill $S 2>/dev/null; wait $S 2>/dev/null; sleep 5
  [ "$rc" -eq 0 ] && [ "$(ls $out/*.npz | wc -l)" -gt 0 ] && touch $out/DONE
  say "done $name rc=$rc 本数 $(ls $out/*.npz | wc -l)"
}
# 10/17 終点固定 gvP1(GROOVE μ0.03 ε0.5 + ENDPIN 100)が 80 課題で gvSS を上回った(失 2/得 3、rmsJ −9%・最大 −24%・SPARC 改善)→ 長いベンチで R1 素と対応比較
until grep -q TE_Q32_DONE work/logs/te_q32.out; do sleep 60; done
GP=(PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100)
lb r1_gvp1_t2 work/te_srv t2 $GP
lb r1_gvp1_t1r work/te_srv t1r $GP
echo LONG_BENCH4_DONE
