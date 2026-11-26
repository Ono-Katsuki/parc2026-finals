#!/bin/zsh
# 11/13 フライパンの型(柄を掴む・中心と向きの網 fpn・固定の掴む点・持ちのゆれ止め)を移した提出サーバ work/t3sub_f を env -i のサーバ 2 本で (1) フライパン 32 本(gtrh・gtrw・u40) (2) u40 全部(2 回)に通し、t3sub_f の通し(mini27/e2ez_u_*)と対で比べる
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini27; O=$HOME/dev/PARC2026_pre/$D
until ( set -o noclobber; echo "e2ef13 $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { kill $WD 2>/dev/null || true; for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 5 ] || { echo "ディスクの空きが 5GB 未満で停止"; exit 1; }
cmp -s $D/head_c2.pt work/t3sub_f/model_weights/head.pt || { echo "頭が head_c2 でない"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/u40b_$k; mkdir -p work/t3sub/u40b_$k; done; i=0; for f in work/t3sub/u40_?/*.bddl; do cp $f work/t3sub/u40b_$((i%2))/; i=$((i+1)); done; [ $i = 40 ] || { echo "u40 の課題 $i 本で停止"; exit 1; }
cd work/t3sub_f; for k in 0 1; do p=$((8771+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvf_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
( while sleep 30; do [ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 2 ] || { echo "ディスクの空きが 2GB 未満: サーバを止める"; for p in $SP; do kill $p; done; break; }; done ) & WD=$!
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8771+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
echo "$(date '+%H:%M') 起動 $n/2"; [ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/fh_$k; mkdir -p work/t3sub/fh_$k; done; i=0; for f in work/t3lite/gtr_bddl/*frying_pan*.bddl; do cp $f work/t3sub/fh_$((i%2))/; i=$((i+1)); done; [ $i = 6 ] || { echo "fh の課題 $i 本で停止"; exit 1; }
P=(); for k in 0 1; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/fh_$k --init-dir work/t3_gtr_init_h --limit 0 --episodes 2 --max-steps 300 --out $O/e2ef_fh_$k.json > $O/e2ef_fh_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
for k in 0 1; do rm -rf work/t3sub/fw_$k; mkdir -p work/t3sub/fw_$k; done; i=0; for f in work/t3lite/gtr_bddl/*frying_pan*.bddl; do cp $f work/t3sub/fw_$((i%2))/; i=$((i+1)); done; [ $i = 6 ] || { echo "fw の課題 $i 本で停止"; exit 1; }
P=(); for k in 0 1; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/fw_$k --init-dir work/t3_gtr_init_w --limit 0 --episodes 2 --max-steps 300 --out $O/e2ef_fw_$k.json > $O/e2ef_fw_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
for k in 0 1; do rm -rf work/t3sub/fu_$k; mkdir -p work/t3sub/fu_$k; done; i=0; for f in work/t3sub/u40_?/*frying_pan*.bddl; do cp $f work/t3sub/fu_$((i%2))/; i=$((i+1)); done; [ $i = 4 ] || { echo "fu の課題 $i 本で停止"; exit 1; }
P=(); for k in 0 1; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/fu_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/e2ef_fu_$k.json > $O/e2ef_fu_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
$PY - $O <<'PYEOF'
import json, glob, sys
O = sys.argv[1]; ok = lambda r: bool(r['done']) and not r['collided']; tot = 0
for tg in ('fh', 'fw', 'fu'):
    X = [r for f in sorted(glob.glob(O + '/e2ef_' + tg + '_?.json')) for r in json.load(open(f))]; tot += sum(ok(r) for r in X)
    print('フライパン 提出サーバ', tg, '成功', sum(ok(r) for r in X), '/', len(X), 'done', sum(bool(r['done']) for r in X), '衝突', sum(bool(r['collided']) for r in X), '持ち上げ 3cm', sum(r['obj_lift_max'] > .03 for r in X), flush=True)
print('フライパン 計', tot, '/ 32(mini4 直の fry16 は 14)', flush=True)
PYEOF
echo "$(date +%H:%M) FRY_STAGE_DONE"
P=(); for k in 0 1; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/u40b_$k --init-dir work/t3_u55_init --limit 0 --episodes 2 --max-steps 300 --out $O/e2ef_u_$k.json > $O/e2ef_u_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
$PY - $O <<'PYEOF'
import json, glob, sys, statistics as st
O = sys.argv[1]
def L(pat): return {(r["task"], r["ep"]): r for f in sorted(glob.glob(pat)) for r in json.load(open(f))}
A, B = L(O + "/e2ef_u_?.json"), L(O + "/e2ez_u_?.json"); assert len(A) == 80 and len(B) == 80, (len(A), len(B))
ok = lambda r: bool(r["done"]) and not r["collided"]
for n, X in (("新型 +フライパン(t3sub_f)", A), ("従来(t3sub_z)", B)):
    s = [r["steps"] for r in X.values() if ok(r)]
    print("提出サーバ u40", n, "成功", len(s), "/ 80 ep0", sum(ok(r) and r["ep"] == 0 for r in X.values()), "done", sum(bool(r["done"]) for r in X.values()), "衝突", sum(bool(r["collided"]) for r in X.values()), "done で衝突", sum(bool(r["done"]) and bool(r["collided"]) for r in X.values()), "本", sum(ok(r) for r in X.values() if "book" in r["task"]), "/ 10 | step 中央", st.median(s) if s else "-", flush=True)
print("   新型だけ成功", sum(ok(A[k]) and not ok(B[k]) for k in A), "従来だけ成功", sum(ok(B[k]) and not ok(A[k]) for k in A))
PYEOF
echo "自前の出力: $(cat $O/srvf_877?.log | grep -v 'INFO:\|Loading weights\|fast path\|resource_tracker\|warnings.warn' | sort | uniq -c | cut -c1-160)"
echo "$(date '+%H:%M') E2EF13_DONE"
