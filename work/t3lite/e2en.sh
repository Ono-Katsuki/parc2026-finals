#!/bin/zsh
# 11/13 観測ノイズの守り(work/t3sub_f/policy_server.py _guard)を提出サーバの通しで測る: u40 80 本 × {守りあり/なし} × {公式と同じ式の観測ノイズ σ / なし}
#   引数 = 条件の並び "名前:T3_NGUARD:σ"(既定: 守りあり+σ.001 → 守りなし+σ.001 → 守りあり+ノイズなし)。出力 mini27/e2en_<名前>_?.json、終わりの印 E2EN_DONE
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini27; O=$HOME/dev/PARC2026_pre/$D
C=($@); [ $#C -gt 0 ] || C=(g1n1:1:.001 g0n1:0:.001 g1n0:1:0)
until ( set -o noclobber; echo "e2en $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
cmp -s $D/head_c2.pt work/t3sub_f/model_weights/head.pt || { echo "頭が head_c2 でない"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/u40b_$k; mkdir -p work/t3sub/u40b_$k; done; i=0; for f in work/t3sub/u40_?/*.bddl; do cp $f work/t3sub/u40b_$((i%2))/; i=$((i+1)); done; [ $i = 40 ] || { echo "u40 の課題 $i 本で停止"; exit 1; }
for c in $C; do
  tg=${c%%:*}; r=${c#*:}; ng=${r%%:*}; sg=${r#*:}
  [ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 4 ] || { echo "ディスクの空きが 4GB 未満で停止"; exit 1; }
  SP=(); cd work/t3sub_f; for k in 0 1; do p=$((8771+k)); env -i HOME=$HOME PATH=/usr/bin:/bin T3_NGUARD=$ng ../../venv/bin/python policy_server.py --port $p > $O/srvn_${tg}_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
  for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8771+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
  [ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
  P=(); for k in 0 1; do env PARC_T3_OBS_NOISE=$sg PARC_T3_NOISE_SEED=$k PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/u40b_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/e2en_${tg}_$k.json > $O/e2en_${tg}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
  for p in $SP; do kill $p 2>/dev/null || true; done; for p in $SP; do wait $p 2>/dev/null || true; done; SP=()
  $PY - $O $tg $ng $sg <<'PYEOF'
import json, glob, sys, statistics as st
O, tg, ng, sg = sys.argv[1:]
X = [r for f in sorted(glob.glob(O + "/e2en_" + tg + "_?.json")) for r in json.load(open(f))]; assert len(X) == 80, len(X)
ok = lambda r: bool(r["done"]) and not r["collided"]; s = [r["steps"] for r in X if ok(r)]
print("提出サーバ u40 守り", ng, "観測ノイズ", sg, ": 成功", len(s), "/ 80 done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), "持ち上げ 3cm", sum(r["obj_lift_max"] > .03 for r in X), "成功の step 中央", st.median(s) if s else None, flush=True)
PYEOF
  echo "  自前の出力: $(cat $O/srvn_${tg}_877?.log | grep -v 'INFO:\|Loading weights\|fast path\|resource_tracker\|warnings.warn' | sort | uniq -c | cut -c1-120 | tr '\n' '|')"
done
echo "$(date '+%H:%M') E2EN_DONE"
