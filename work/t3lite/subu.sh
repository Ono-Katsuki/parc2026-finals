#!/bin/zsh
# ★ 11/12 提出の形 work/t3sub_u(t3sub_t + 下向きの速さの上限 DZCLIP .35)を env -i のサーバ 3 本で通す。
#   公式 4 課題 × init 0〜9(基準 subo2 30/40・衝突 0)→ u40 × 2(基準 subu 24/80・衝突 13)。mini4 の DZ.35 は o 30/30・u 26/80。
#   cadfar の後に走る(CADFAR_DONE か 停止 を待つ)。出力 work/t3lite/subu.out、印 SUBU_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; F=$HOME/dev/PARC2026_final/compe/t3/assets; O=$HOME/dev/PARC2026_pre/$D; setopt null_glob
until grep -q "CADFAR_DONE\|停止\|失敗" $S/cadfar.out 2>/dev/null; do sleep 60; done
until ( set -o noclobber; echo "subu $$" > $L ) 2>/dev/null; do sleep 30; done
SP=(); fail() { echo "$(date '+%H:%M') 停止: $1"; for p in $SP; do kill $p 2>/dev/null; done; rm -f $L; exit 1; }
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
T=work/t3sub_u; [ -f $T/policy_server.py ] || fail "置き場が無い"; grep -q 'T3_DZCLIP", ".35"' $T/policy_server.py || fail "上限の既定が .35 でない"
cmp -s $T/model_weights/head.pt $S/mini25/head_t2.pt || fail "置き場の頭が t2 でない"
cd $T; for k in 0 1 2; do p=$((8761+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvu_$p.out 2> $O/srvu_$p.err < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 90); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8761+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
[ $n = 3 ] || fail "提出サーバが起動しない($n/3)"
for k in 0 1 2; do wc -l < $O/srvu_$((8761+k)).out | tr -d ' ' > $O/srvu_$((8761+k)).n0; done
e2e() {   # 札 bddl の置き場の頭 init の置き場 本数
  local P=(); for k in 0 1 2; do rm -f $O/$1_$k.json; caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8761+k)) --bddl-dir work/t3sub/$2_$k --init-dir $3 --limit 0 --episodes $4 --max-steps 300 --out $O/$1_$k.json > $O/$1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  ./venv/bin/python - $O/$1 $1 $O/$5 <<'PYEOF'
import json, sys, time, os
L = lambda h: sum((json.load(open(h + "_%d.json" % k)) for k in range(3) if os.path.exists(h + "_%d.json" % k)), [])
R = L(sys.argv[1]); ok = [r for r in R if r["done"] and not r["collided"]]; md = sorted(r["steps"] for r in ok)[len(ok) // 2] if ok else "-"
print(time.strftime("%H:%M"), "提出サーバ", sys.argv[2] + ": 成功", len(ok), "/", len(R), "ep0", sum(r["ep"] == 0 for r in ok), "done", sum(bool(r["done"]) for r in R), "衝突", sum(bool(r["collided"]) for r in R), "成功本の中央 step", md)
B = {(r["task"], r["ep"]): r for r in L(sys.argv[3])}; s = lambda r: bool(r["done"] and not r["collided"]); P = [(r, B[(r["task"], r["ep"])]) for r in R if (r["task"], r["ep"]) in B]
print("   基準と対:", len(P), "本 得", sum(s(a) and not s(b) for a, b in P), "失", sum(s(b) and not s(a) for a, b in P), "| 衝突 基準だけ", sum(bool(b["collided"]) and not a["collided"] for a, b in P), "今回だけ", sum(bool(a["collided"]) and not b["collided"] for a, b in P))
for a, b in P:
    if s(b) and not s(a): print("   失:", a["task"][:70], "ep", a["ep"], "done", a["done"], "衝突", a["collided"], "step", a["steps"])
PYEOF
}
e2e subo3 off $F/init_files/libero_t3 10 subo2
e2e subu3 u40 work/t3_u55_init 2 subu
e2e subp3 pud work/t3_gtr_init_h 2 none   # ★ 11/12 プリンの掴む点(サーバへ移した定数の確認。mini4 では A_ 2/2・E_ は done だがトレイが動く・KS10 は不可)
for k in 0 1 2; do p=$((8761+k)); echo "標準出力 $p: 起動時 $(cat $O/srvu_$p.n0) 行 → 終了時 $(wc -l < $O/srvu_$p.out | tr -d ' ') 行 / 自前の行(INFO 以外) $(grep -vc '^INFO' $O/srvu_$p.out)"; done; grep -v "^INFO" $O/srvu_8761.out | cut -c1-200 | head -4
for p in $SP; do kill $p 2>/dev/null; done; sleep 3; rm -f $L; echo "$(date '+%H:%M') SUBU_DONE"
