#!/bin/zsh
# 11/14 work/t3sub_g(ft15k の Qwen + 44 次元の頭 head_f3 + 什器の経路)を 3 つの物差しに通す: 什器 12×4・u40 40×2・gtrh 66×2。終わりの印 G15_DONE
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; X=work/t3sub_g; O=$HOME/dev/PARC2026_pre/$S/fxh; HEAD=${1:-$S/fxh/head_f3.pt}
until ( set -o noclobber; echo "g15 $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); cleanup() { for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
die() { echo "停止: $1"; exit 1; }
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 4 ] || die "空きが 4GB 未満"
if [ ! -f $X/model_weights/qwen/.ft15k ]; then
  echo "$(date '+%Y-%m-%d %H:%M') 削除(Mac) work/t3sub_g/model_weights/qwen(1.6GB・t3sub_f の焼き込み済み ft13k の APFS 複製・元は work/t3sub_f に残る)— 理由: ft15k を焼き込む場所を空ける" >> records/2026-10-07/deletion_ledger_hf.txt
  rm -rf $X/model_weights/qwen
  $PY $S/bake_q.py $S/ft15k_q08 $X/model_weights/qwen 2>&1 | grep BAKE_DONE || die "焼き込み"
  touch $X/model_weights/qwen/.ft15k
fi
cp $HEAD $X/model_weights/head.pt
for k in 0 1; do rm -rf work/t3sub/fx_$k; mkdir -p work/t3sub/fx_$k; done; i=0
for f in work/t3_fx_init/*.pruned_init; do b=$S/fx_bddl/$(basename $f .pruned_init).bddl; [ -f $b ] || die "bddl なし $b"; cp $b work/t3sub/fx_$((i%2))/; i=$((i+1)); done; [ $i = 12 ] || die "什器 $i 本"
[ $(ls work/t3sub/u40b_0 work/t3sub/u40b_1 | grep -c bddl) = 40 ] || die "u40 の bddl"
[ $(ls work/t3sub/gh_0 work/t3sub/gh_1 | grep -c bddl) = 66 ] || die "gtrh の bddl"
cd $X; for k in 0 1; do p=$((8781+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srv_g15_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8781+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
[ $n = 2 ] || die "サーバが起動せず"
run() {   # 名前 bddl の接頭 init のディレクトリ ep 数 本数
  P=(); for k in 0 1; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8781+k)) --bddl-dir work/t3sub/$2_$k --init-dir $3 --limit 0 --episodes $4 --max-steps 300 --out $O/g15_$1_$k.json > $O/g15_$1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
  $PY - $O $1 $5 <<'PYEOF'
import json, glob, sys, collections
O, T, N = sys.argv[1:4]
X = [r for f in sorted(glob.glob(O + "/g15_" + T + "_?.json")) for r in json.load(open(f))]
ok = lambda r: bool(r["done"]) and not r["collided"]
print(T, "成功", sum(ok(r) for r in X), "/", len(X), "(期待", N, ") done", sum(bool(r["done"]) for r in X), "衝突", sum(bool(r["collided"]) for r in X), flush=True)
if T == "fx":
    G = collections.defaultdict(list)
    for r in X: G[r["task"]].append(r)
    for g, R in sorted(G.items()): print("  %-52s 成功 %d/%d done %d 衝突 %d step %s" % (g[2:54], sum(ok(r) for r in R), len(R), sum(bool(r["done"]) for r in R), sum(bool(r["collided"]) for r in R), [r["steps"] for r in R]), flush=True)
PYEOF
  echo "$(date '+%H:%M') $1 終わり"; }
run fx fx work/t3_fx_init 4 48
run u40 u40b work/t3_u55_init 2 80
run gh gh work/t3_gtr_init_h 2 132
for p in $SP; do kill $p 2>/dev/null || true; done; for p in $SP; do wait $p 2>/dev/null || true; done; SP=()
echo "  自前の出力: $(cat $O/srv_g15_878?.log | grep -a -v 'INFO:\|Loading weights\|fast path\|resource_tracker\|warnings.warn' | sort | uniq -c | cut -c1-120 | tr '\n' '|')"
echo "$(date '+%H:%M') G15_DONE"
