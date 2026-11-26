#!/bin/zsh
# ★ 11/13 qft13: Qwen の掴む点(ft12k)を仕切り箱の学習用 init(gt_cad 388 枚、物差し init_c とは別)+ 公式 init 10〜49(gt_off 160 枚)+ 忘れ止め 600 例で追い学習 → ft13k。
#   根拠: 仕切り箱(物差し init_c・頭 c2・上限なし 41/80)は Qwen の掴む点が 5cm 超の 30 本で成功 5/27、5cm 以内は 36/50。SCENE2 奥は 8/8 本が 5cm 超(成功 1/8)。置き場所は中央 0.2cm で問題なし → 置く側(ft12p)は触らない。
#   → work/t3sub_x(t3sub_w の APFS 複製 + 新しい掴む Qwen)で答えを取り直し(仕切り箱 / u40 / gtrh / 配布)、頭 c2 で 4 物差し(c・u・g は上限なしで c2z と対、o は上限 .35 で c2 と対)。出力 work/t3lite/qft13.out、終わりの印 QFT13_DONE
setopt null_glob; cd ~/dev/PARC2026_pre || exit 1
PY=./venv/bin/python; S=work/t3lite; D=$S/mini27; F=$HOME/dev/PARC2026_final/compe/t3/assets; R=$S/refd/dref8.pt; N=$S/refd/near9b.pt; YN=$S/yawd/yaw1.pt; X=work/t3sub_x
L=work/t2eval/.mac_busy; until ( set -o noclobber; echo "qft13 $$" > $L ) 2>/dev/null; do sleep 20; done
die() { echo "$(date +%H:%M) 停止: $1"; rm -f $L; exit 1; }
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
[ $(free) -ge 6 ] || die "空きが 6GB 未満"
[ "$(ls $S/gt_cad | wc -l | tr -d ' ')" = 388 ] || die "gt_cad が 388 枚でない"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
if ! grep -q FT_DONE $S/ft13k_q08.log 2>/dev/null; then
  caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft13k_q08 --epochs 1 --lr 1e-4 --resume $S/ft12k_q08 --data $S/gt_cad,$S/gt_off --replay $S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover --replay-n 600 > $S/ft13k_q08.log 2>&1 < /dev/null
  grep -q FT_DONE $S/ft13k_q08.log || die "学習 ft13k"
fi
echo "$(date +%H:%M) ft13k: $(grep '学習の例' $S/ft13k_q08.log | cut -c1-120) $(grep 'step' $S/ft13k_q08.log | tail -1 | cut -c1-80)"
[ $(free) -ge 4 ] || die "空きが 4GB 未満(焼き込み前)"
if [ ! -f $X/model_weights/qwen/model.safetensors ] || [ -L $X/model_weights/qwen ]; then
  [ -d $X ] || cp -cR work/t3sub_w $X
  [ -L $X/model_weights/qwen ] && rm $X/model_weights/qwen
  $PY $S/bake_q.py $S/ft13k_q08 $X/model_weights/qwen 2>&1 | grep BAKE_DONE || die "焼き込み"
fi
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
q() {   # 出力 json、残りは env
  [ -f $S/$1 ] && grep -q QWEN_GTR_DONE $S/${1%.json}.log 2>/dev/null && return
  env SUB=$X ${@:2} $PY $S/qwen_gtr.py $S/$1 > $S/${1%.json}.log 2>&1 < /dev/null; grep -q QWEN_GTR_DONE $S/${1%.json}.log || die "Qwen の答え $1"; }
q ground13_cad.json LIST=work/evalcfg/t3_cad.txt INIT=work/t3_gtr_init_c EPS=8
q ground13_u40.json LIST=work/evalcfg/t3_u40.txt BDDL=work/t3_u55 INIT=work/t3_u55_init
q ground13_gtrh.json
q ground13_off.json LIST=work/evalcfg/t3_off4.txt BDDL=$F/bddl_files/libero_t3 INIT=$F/init_files/libero_t3 EPS=20
./venv/bin/python - <<'PYEOF'
import json, numpy as np
T = "work/t3lite/"
for a, b in (("ground12_cad.json", "ground13_cad.json"), ("ground12_u40.json", "ground13_u40.json"), ("ground12_gtrh.json", "ground13_gtrh.json"), ("ground_off5.json", "ground13_off.json")):
    for f in (a, b):
        G = json.load(open(T + f)); pk = [g["pick_xy"] * 100 for g in G]; pz = [abs(g["pick_z"]) * 100 for g in G]; pl = [g["place_xy"] * 100 for g in G if g.get("place_xy") is not None]
        print(f"{f:20s} n {len(G):3d} 掴む 中央 {np.median(pk):4.1f}cm 2.5cm超 {sum(x > 2.5 for x in pk):3d} 5cm超 {sum(x > 5 for x in pk):3d} 高さ 3cm超 {sum(x > 3 for x in pz):3d} | 置く 中央 {np.median(pl):4.1f} 2cm超 {sum(x > 2 for x in pl)}/{len(pl)}", flush=True)
PYEOF
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085 NROT=1 BOOKYC=90 CARRYG=1
ev() {   # $1 = 物差し(c u o g)
  local A=() E=2 Z=0
  case $1 in
    c) A=(--list work/evalcfg/t3_cad.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_c --qwen-json $S/ground13_cad.json); E=8;;
    u) A=(--qwen-json $S/ground13_u40.json);;
    o) A=(--list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $S/ground13_off.json); E=10; Z=.35;;
    g) A=(--list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground13_gtrh.json);;
  esac
  if [ "$(cat $D/q13_$1_?.log 2>/dev/null | grep -c EVAL_DONE)" != 3 ]; then
    local P=(); for k in 0 1 2; do env EVAL_EPS=$E DZCLIP=$Z YAWT=model YAWNET=$YN caffeinate -i $PY $S/mini4.py eval --ref $R --head $D/head_c2.pt $A --shard $k/3 --out $D/q13_$1_$k.json > $D/q13_$1_$k.log 2>&1 < /dev/null & P+=($!); done
    for p in $P; do wait $p; done
    [ "$(cat $D/q13_$1_?.log | grep -c EVAL_DONE)" = 3 ] || die "評価が完走せず $1"
  fi
  ./venv/bin/python - $D $1 <<'PYEOF'
import json, glob, sys, numpy as np
D, w = sys.argv[1:3]
def L(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        s = open(f).read().strip()
        for r in (json.loads(s) if s.startswith("[") else [json.loads(l) for l in s.splitlines() if l.strip()]): out[(r["task"], r["ep"])] = r
    return out
A = L("%s/q13_%s_?.json" % (D, w)); B = L("%s/%s_%s_?.json" % (D, "c2" if w == "o" else "c2z", w)); ok = lambda X, k: bool(X.get(k, {}).get("success"))
def s(X): return "%d/%d(done %d・衝突 %d・5cm 持ち上げ %d・step 中央 %.0f・本 %d/%d)" % (sum(ok(X, k) for k in X), len(X), sum(bool(r.get("done")) for r in X.values()), sum(bool(r.get("collided")) for r in X.values()), sum(r["lift"] > .05 for r in X.values()), np.median([r["steps"] for r in X.values()]), sum(ok(X, k) for k in X if "book" in k[0]), sum("book" in k[0] for k in X))
print({"c": "仕切り箱", "u": "u40", "o": "配布", "g": "gtrh"}[w], "ft13k", s(A), "| ft12k", s(B), "| 得", sum(ok(A, k) and not ok(B, k) for k in A), "失", sum(ok(B, k) and not ok(A, k) for k in A), flush=True)
PYEOF
}
for w in c u g o; do ev $w; echo "$(date +%H:%M) $w 済み"; done
rm -f $L; echo "$(date +%H:%M) QFT13_DONE"
