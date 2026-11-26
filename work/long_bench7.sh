#!/bin/zsh
# 10/18 ユーザーの指示(t2 で R1+gvP1 114 > r2t1sel+gvP1 109)→ r2t1sel を選んだ根拠の t2colB(box で 218 vs 193)を gvP1 下で両方 Mac で。元: gvP1 の T2 提出モデル(r2t1sel 18k)での確認: 焼き直し → t2(40×4)。比較は t2sel 素 106 / t2sel+gvSS 110(work/long_bench/eval_t2sel_*)
cd ~/dev/PARC2026_pre
echo "$(date '+%m/%d %H:%M') 焼く(空き $(df -g ~ | awk 'NR==2{print $4}')GB)"
zsh work/bake_sub.sh t2sel $PWD/work/t2sel_bake $PWD/work/f5rep27000_srv/model_weights/policy $PWD/work/adapters_sub/adapters/r2t1sel_pod/ckpt_18000 | tail -1
[ -s work/t2sel_bake/model-00004-of-00004.safetensors ] || { echo "★ 焼き失敗"; exit 1; }
cp work/te_srv/policy_server.py work/t2sel_srv/policy_server.py      # ENDPIN 入りの版に更新(リンクにしない: _HERE の resolve で R1 を読む)
ls -la work/t2sel_srv/model_weights/
lb() {  # lb <名前> <サーバ dir> <t2|t1r> <環境変数...>
  local name=$1 srv=$2 set=$3; shift 3
  local tf nt; case $set in colB) tf=t2colB_tasks.txt; nt=70;; t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; rest) tf=../te_cfg/t1r_rest_gvp1.txt; nt=36;; esac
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
ROOT=work/long_bench; PORT=8470; LP=$HOME/dev/LIBERO-plus
export MUJOCO_GL=glfw PYTHONPATH="$LP:$PWD" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
say() { echo "$(date '+%m/%d %H:%M') $*"; }
GP=(PARC_GROOVE=1 PARC_GV_MU=0.03 PARC_GV_EPS=0.5 PARC_GV_ENDPIN=100)
lb r1_gvp1_colB work/te_srv colB $GP
lb t2sel_gvp1_colB work/t2sel_srv colB $GP
echo LONG_BENCH7_DONE
