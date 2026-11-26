#!/bin/zsh
# 11/14 提出の形を 3 物差しに通す。usage: e2eg.sh <提出の置き場> <名前> [fx u40 gh のうち回すもの…]   出力 work/t3lite/fxh/<名前>_{fx,u40,gh}_?.json、終わりの印 E2EG_DONE
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; X=$1; T=$2; shift 2; W=(${@:-fx}); [ $# = 0 ] && W=(fx u40 gh); O=$HOME/dev/PARC2026_pre/work/t3lite/fxh
until ( set -o noclobber; echo "e2eg $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 5 ] || { echo "ディスクの空きが 5GB 未満で停止"; exit 1; }
cd $X; for k in 0 1; do p=$((8781+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srv_${T}_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8781+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
[ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
run() {   # 物差し bddl の置き場 init の置き場 ep 数 期待の本数 [一覧]
  local w=$1 B=$2 I=$3 E=$4 N=$5 i=0
  for k in 0 1; do rm -rf work/t3sub/${T}_${w}_$k; mkdir -p work/t3sub/${T}_${w}_$k; done
  for f in $I/*.pruned_init; do s=$(basename $f .pruned_init); [ -n "$6" ] && ! grep -qx "$s" $6 && continue; [ -f $B/$s.bddl ] || continue; cp $B/$s.bddl work/t3sub/${T}_${w}_$((i%2))/; i=$((i+1)); done
  local P=(); for k in 0 1; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8781+k)) --bddl-dir work/t3sub/${T}_${w}_$k --init-dir $I --limit 0 --episodes $E --max-steps 300 --out $O/${T}_${w}_$k.json > $O/${T}_${w}_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
  $PY - $O/${T}_${w} $N <<'PYEOF'
import json, glob, sys
X = [r for f in sorted(glob.glob(sys.argv[1] + "_?.json")) for r in json.load(open(f))]; ok = lambda r: bool(r["done"]) and not r["collided"]
print(sys.argv[1].split("/")[-1], "成功", sum(ok(r) for r in X), "/", len(X), "(期待", sys.argv[2], ") done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), flush=True)
PYEOF
  echo "$(date '+%H:%M') $w 終わり"
}
for w in $W; do case $w in
  fx) run fx work/t3lite/fx_bddl work/t3_fx_init 4 48;;
  u40) run u40 work/t3_u55 work/t3_u55_init 2 80 work/evalcfg/t3_u40.txt;;
  gh) run gh work/t3lite/gtr_bddl work/t3_gtr_init_h 2 132;;
esac; done
echo "自前の出力: $(cat $O/srv_${T}_8781.log | grep -av 'HTTP/1\|WARNING\|Warning\|warn' | cut -c1-160 | head -5 | tr '\n' '|')"
echo "$(date '+%H:%M') E2EG_DONE"
