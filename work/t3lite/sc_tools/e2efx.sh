#!/bin/zsh
# 什器だけの逆転 12 課題 × 4 を提出の形(引数 1 = 提出ディレクトリ、既定 work/t3sub_g)に通す。出力 work/t3lite/fxh/e2efx_?.json、終わりの印 E2EFX_DONE
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; SUB=${1:-work/t3sub_g}; TAG=${2:-e2efx}; O=$HOME/dev/PARC2026_pre/work/t3lite/fxh
until ( set -o noclobber; echo "e2efx $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 3 ] || { echo "ディスクの空きが 3GB 未満で停止"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/fx_$k; mkdir -p work/t3sub/fx_$k; done; i=0
for f in work/t3_fx_init/*.pruned_init; do b=work/t3lite/fx_bddl/$(basename $f .pruned_init).bddl; [ -f $b ] || { echo "bddl なし $b"; exit 1; }; cp $b work/t3sub/fx_$((i%2))/; i=$((i+1)); done; [ $i = 12 ] || { echo "課題 $i 本で停止"; exit 1; }
cd $SUB; for k in 0 1; do p=$((8781+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srv_${TAG}_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8781+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
[ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
P=(); for k in 0 1; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8781+k)) --bddl-dir work/t3sub/fx_$k --init-dir work/t3_fx_init --limit 0 --episodes 4 --max-steps 300 --out $O/${TAG}_$k.json > $O/${TAG}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
for p in $SP; do kill $p 2>/dev/null || true; done; for p in $SP; do wait $p 2>/dev/null || true; done; SP=()
$PY - $O $TAG <<'PYEOF'
import json, glob, sys, collections
O, T = sys.argv[1:3]
X = [r for f in sorted(glob.glob(O + "/" + T + "_?.json")) for r in json.load(open(f))]; assert len(X) == 48, len(X)
ok = lambda r: bool(r["done"]) and not r["collided"]
print("提出サーバ 什器: 成功", sum(ok(r) for r in X), "/ 48 done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), flush=True)
G = collections.defaultdict(list)
for r in X: G[r["task"]].append(r)
for g, R in sorted(G.items()): print("  %-58s 成功 %d/%d done %d 衝突 %d step %s" % (g[2:60], sum(ok(r) for r in R), len(R), sum(bool(r["done"]) for r in R), sum(bool(r["collided"]) for r in R), [r["steps"] for r in R]))
PYEOF
echo "$(date '+%H:%M') E2EFX_DONE"
