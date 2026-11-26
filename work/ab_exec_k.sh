#!/bin/zsh
# OFT(f5rep 27k)の再推論間隔 K の A/B(2026-09-17)。K=8 が現行(chunk 使い切り)。物差し t2 40 タスク × 4 ep(seed 200〜)、Mac で決定的。
#   nohup zsh work/ab_exec_k.sh > work/logs/ab_exec_k.log 2>&1 &     ノブ: KS="8 4" SETS="t2"
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; SRV=work/f5rep27000_srv; PORT=8460; ROOT=work/ab_execK; mkdir -p $ROOT work/logs work/t1csv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
for K in ${=KS:-8 4}; do
  for set in ${=SETS:-t2}; do
    case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
    name=K${K}_$set; out=$ROOT/eval_$name
    [ -f "$out/DONE" ] && { say "[$name] 済み"; continue; }
    say "== $name 開始($tf × 4 ep, seed 200)"
    PARC_EXEC_K=$K oft/venv/bin/python $SRV/policy_server.py --port $PORT > work/logs/srv_ab_$name.log 2>&1 &
    S=$!
    for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_ab_$name.log && break; sleep 5; done
    curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; tail -5 work/logs/srv_ab_$name.log; kill $S; exit 1; }
    mkdir -p "$out"; t0=$(date +%s)
    env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
        PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/evalcfg/$tf PARC_OUT="$out" PARC_MODEL_PATH="$SRV/model_weights/policy" \
        PARC_T1_TASKS_CSV=work/t1csv/ab_$name.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_ab_$name.log 2>&1
    rc=$?; kill $S 2>/dev/null; wait $S 2>/dev/null; sleep 5
    n=$(ls "$out"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    if [ "$rc" -eq 0 ] && [ "$n" -gt 0 ]; then
      touch "$out/DONE"
      ./venv/bin/python - "$out" <<'PY'
import glob, json, sys, numpy as np
ok=n=col=0; jerk=[]; steps=[]
for f in glob.glob(sys.argv[1]+"/*.npz"):
    for e in json.loads(str(np.load(f,allow_pickle=True)["meta"]))["episodes"]:
        n+=1; s=bool(e.get("success")) and not e.get("collided"); ok+=s; col+=bool(e.get("collided"))
        if s: jerk.append(e.get("jerk",0)); steps.append(e.get("steps",0))
print(f"  → 成功 {ok}/{n} = {100*ok/max(n,1):.1f}%  衝突 {col}  jerk中央 {np.median(jerk) if jerk else 0:.0f}  step中央 {np.median(steps) if steps else 0:.0f}  ({len(glob.glob(sys.argv[1]+'/*.npz'))} タスク)")
PY
      say "[$name] 完了 $(( ($(date +%s)-t0)/60 )) 分"
    else
      say "★ [$name] 空振り(rc=$rc npz=$n)"; tail -5 work/logs/eval_ab_$name.log
    fi
  done
done
say "AB_EXEC_K_DONE"
