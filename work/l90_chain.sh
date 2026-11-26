#!/bin/zsh
# LIBERO-90 の物差し作成 → f5rep 27k の評価(2026-09-29)。
# 減速 A/B(ab_slow.sh)と Clean の静止検査が終わるのを待ってから動く(RAM 24GB で OFT サーバ 2 本は同居不可)。
#   nohup zsh work/l90_chain.sh >> work/logs/l90_chain.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; SRV=work/f5rep27000_srv; PORT=8460
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
busy() { ps -axo command | grep -E "ab_slo[w].sh|l90_validat[e].py|collect_dp[o].py|mac_collect_al[t]" > /dev/null; }
say "待機: 減速 A/B と静止検査の終了"
while busy; do sleep 60; done
[ -s work/evalcfg/l90_validate_clean.json ] || { say "★ Clean の静止検査結果が無い"; exit 1; }

# 1) 物差しの候補 → 検査 → 確定
./venv/bin/python work/l90_make_ruler.py --stage cand || exit 1
./venv/bin/python work/l90_validate.py --ids work/evalcfg/l90r_cand.txt --inits 1 \
    --out work/evalcfg/l90r_cand_validate.json > work/logs/l90r_cand_validate.log 2>&1 || { say "★ 候補の検査が失敗"; tail -5 work/logs/l90r_cand_validate.log; exit 1; }
tail -8 work/logs/l90r_cand_validate.log
./venv/bin/python work/l90_make_ruler.py --stage pick || exit 1
nt=$(grep -c "" work/evalcfg/l90r_tasks.txt)

# 2) f5rep 27k で l90r を 2 ep(seed 200〜、init 0〜1)
name=f5rep27000; out=work/eval_l90r/$name; mkdir -p $out work/t1csv
if [ ! -f $out/DONE ]; then
  say "== l90r 評価開始($nt タスク × 2 ep)"
  oft/venv/bin/python $SRV/policy_server.py --port $PORT > work/logs/srv_l90r_$name.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_l90r_$name.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; kill $SP; exit 1; }
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
      PARC_TC=work/evalcfg/tc_l90.json PARC_TASKS=work/evalcfg/l90r_tasks.txt PARC_OUT=$out \
      PARC_MODEL_PATH="$SRV/model_weights/policy" PARC_T1_TASKS_CSV=work/t1csv/l90r_$name.csv \
      ./venv/bin/python work/collect_dpo.py 2 $nt > work/logs/eval_l90r_$name.log 2>&1
  rc=$?; kill $SP 2>/dev/null; wait $SP 2>/dev/null
  n=$(ls $out/*.npz 2>/dev/null | wc -l | tr -d ' ')
  # ★ rc=0 でも 0 件のことがある。件数で判定
  if [ "$rc" -eq 0 ] && [ "$n" -eq "$nt" ]; then touch $out/DONE; else say "★ l90r 評価が欠けた(rc=$rc npz=$n/$nt)"; tail -5 work/logs/eval_l90r_$name.log; fi
fi
./venv/bin/python - $out <<'PY'
import glob, json, sys, collections, numpy as np
c = collections.defaultdict(lambda: [0, 0, 0, 0])
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m["episodes"]:
        b = c[m["category"]]; b[0] += 1
        ok = bool(e.get("success")) and not e.get("collided"); b[1] += ok
        b[2] += bool(e.get("collided")); b[3] += (not ok) and (not e.get("collided")) and e.get("steps", 0) >= 300
tot = [sum(v[i] for v in c.values()) for i in range(4)]
print("| カテゴリ | 本数 | 成功 | 衝突 | 時間切れ |"); print("|---|---|---|---|---|")
for k in sorted(c): print(f"| {k} | {c[k][0]} | {c[k][1]} | {c[k][2]} | {c[k][3]} |")
print(f"| 計 | {tot[0]} | {tot[1]} ({100*tot[1]/max(tot[0],1):.1f}%) | {tot[2]} | {tot[3]} |")
PY
say "L90_CHAIN_DONE"
