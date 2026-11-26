#!/bin/zsh
# 11/13 提出の形(work/t3sub_f: 掛け金 + 観測ノイズの守り第 2 版)を gtrh(ホーム始まり 66 課題 × 2)に通す。出力 mini27/e2egh_?.json、終わりの印 E2EGH_DONE
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini27; O=$HOME/dev/PARC2026_pre/$D
until ( set -o noclobber; echo "e2egh $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 5 ] || { echo "ディスクの空きが 5GB 未満で停止"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/gh_$k; mkdir -p work/t3sub/gh_$k; done; i=0
for f in work/t3_gtr_init_h/*.pruned_init; do b=work/t3lite/gtr_bddl/$(basename $f .pruned_init).bddl; [ -f $b ] || { echo "bddl なし $b"; exit 1; }; cp $b work/t3sub/gh_$((i%2))/; i=$((i+1)); done; [ $i = 66 ] || { echo "gtrh の課題 $i 本で停止"; exit 1; }
cd work/t3sub_f; for k in 0 1; do p=$((8771+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvgh_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8771+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
[ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
P=(); for k in 0 1; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/gh_$k --init-dir work/t3_gtr_init_h --limit 0 --episodes 2 --max-steps 300 --out $O/e2egh_$k.json > $O/e2egh_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
for p in $SP; do kill $p 2>/dev/null || true; done; for p in $SP; do wait $p 2>/dev/null || true; done; SP=()
$PY - $O <<'PYEOF'
import json, glob, sys, collections, statistics as st
O = sys.argv[1]
X = [r for f in sorted(glob.glob(O + "/e2egh_?.json")) for r in json.load(open(f))]; assert len(X) == 132, len(X)
ok = lambda r: bool(r["done"]) and not r["collided"]; s = [r["steps"] for r in X if ok(r)]
print("提出サーバ gtrh: 成功", len(s), "/ 132 done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), "持ち上げ 3cm", sum(r["obj_lift_max"] > .03 for r in X), "成功の step 中央", st.median(s) if s else None, flush=True)
G = collections.defaultdict(list)
for r in X:
    t = r["task"].lower(); g = next((k for k in ("frying", "moka", "book", "bowl", "mug", "butter", "pudding", "cream", "ketchup", "dressing", "soup", "milk", "bottle", "juice", "sauce") if k in t), "他"); G[g].append(r)
for g, R in sorted(G.items(), key=lambda kv: -len(kv[1])):
    print("  %-9s 成功 %2d / %2d  done %2d 衝突 %2d 持ち上げ %2d 寄れず(5cm 超) %2d" % (g, sum(ok(r) for r in R), len(R), sum(bool(r["done"]) for r in R), sum(bool(r["collided"]) for r in R), sum(r["obj_lift_max"] > .03 for r in R), sum(r["ee_to_obj_min"] > .05 for r in R)))
PYEOF
echo "$(date '+%H:%M') E2EGH_DONE"
