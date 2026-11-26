#!/bin/zsh
# ★ 11/03 t3lite の頭を u40(学習外 55 課題のうち init を作れた 40 課題 × 2、work/t3_u55・work/t3_u55_init、見た目の摂動なし)で測る。
#   本番の T3(未配布の課題)の物差し。R2 の π の基準 1/80(手本 0 本の 30 課題 = work/evalcfg/t3_u40_nodemo.txt は 0/60・掴み 9・最接近中央 20.6cm)。
#   usage: zsh work/t3lite/mac_t3lite_u40.sh <頭の名前 例 q35> <ポート>
set -uo pipefail
cd ~/dev/PARC2026_pre
tag=$1; PORT=$2; L=work/t3lite; O=$L/out; PY=./venv/bin/python; R=$L/u40_$tag.json
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_t3lite_u40[$tag]: $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
[ -f $O/head_$tag.pt ] || { say "★ $O/head_$tag.pt が無い"; exit 1; }
if [ ! -f $L/u40_$tag.done ]; then
  $PY oft_gpu/t3lite.py serve --out $O --head head_$tag.pt --port $PORT --instr-fix work/evalcfg/r3_instr_fix.json > $L/srv_u40_$tag.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $L/srv_u40_$tag.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバが起動しない"; tail -5 $L/srv_u40_$tag.log; kill $SP 2>/dev/null; exit 1; }
  say "u40 を測る"
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $R > $L/eval_u40_$tag.log 2>&1
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  touch $L/u40_$tag.done
fi
./venv/bin/python - "$R" work/evalcfg/t3_u40_nodemo.txt <<'PYS'
import json, sys
r = json.load(open(sys.argv[1])); nd = {l.strip() for l in open(sys.argv[2]) if l.strip()}
def summ(xs, name):
    if not xs: return
    ok = sum(1 for x in xs if x.get("done") and not x.get("collided"))
    lift = sum(1 for x in xs if (x.get("obj_lift_max") or 0) >= 0.03)
    ee = sorted(x.get("ee_to_obj_min", 9) for x in xs)
    print(f"  {name}: 成功 {ok}/{len(xs)}・3cm 持ち上げ {lift}・最接近 中央 {ee[len(ee) // 2] * 100:.1f}cm・衝突 {sum(1 for x in xs if x.get('collided'))}")
key = lambda x: next((n for n in nd if n in x.get("task", "")), None)
summ(r, "u40 全体"); summ([x for x in r if key(x)], "手本 0 本の課題"); summ([x for x in r if not key(x)], "手本ありの課題")
PYS
say "U40_DONE"
