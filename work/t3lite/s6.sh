#!/bin/zsh
# ★ 11/12 s6: 公式の配布 4 課題 × 公式 init 10〜49 の例(gt_off 160 枚)で Qwen 2 本を短く追い学習(置く ft11 → ft12p、掴む ft7 → ft12k。忘れ止め 600 例)。
#   根拠: 公式の本は置き場所が 25.5cm ずれ(±5mm 留めなので置けない)・掴む点 4.4cm / 高さ +3.1cm。物差し o(init 0〜9)は学習に入れない。
#   → 提出の形 work/t3sub_r(t3sub_q の APFS 複製 + 新しい Qwen 2 本)で答えを取り直し(公式 / u40 / gtrh)、o を規則と頭 t2 で、u40・gtrh を頭 t2 で測る。出力 work/t3lite/s6.out、終わりの印 S6_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; F=$HOME/dev/PARC2026_final/compe/t3/assets; setopt null_glob
until grep -qE "S5_DONE|停止" $S/s5.out 2>/dev/null; do sleep 30; done
grep -q S5_DONE $S/s5.out || { echo "s5 が止まっている → 停止"; exit 1; }
[ "$(ls $S/gt_off | wc -l | tr -d ' ')" = 160 ] || { echo "gt_off が 160 枚でない → 停止"; exit 1; }
while [ -f $L ]; do sleep 30; done; echo "s6 $$" > $L; fail() { echo "$(date '+%H:%M') 停止: $1"; rm -f $L; exit 1; }
[ $(df -k ~ | tail -1 | awk '{print int($4/1048576)}') -ge 6 ] || fail "空きが 6GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
RP=$S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover
ft() {   # 元の LoRA → 出力
  [ -f $S/$2/adapter_model.safetensors ] && grep -q FT_DONE $S/$2.log 2>/dev/null && { echo "$2 は学習済み"; return; }
  caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/$2 --epochs 1 --lr 1e-4 --resume $S/$1 --data $S/gt_off,$S/gt_off,$S/gt_off --replay $RP --replay-n 600 > $S/$2.log 2>&1 < /dev/null
  grep -q FT_DONE $S/$2.log || fail "学習 $2"; echo "$(date '+%H:%M') $2: $(grep '学習の例' $S/$2.log) $(grep 'step' $S/$2.log | tail -1)"; }
ft ft11_q08 ft12p_q08; ft ft7_q08 ft12k_q08
[ -d work/t3sub_r ] || cp -Rc work/t3sub_q work/t3sub_r
$PY $S/bake_q.py $S/ft12k_q08 work/t3sub_r/model_weights/qwen 2>&1 | grep BAKE_DONE || fail "焼き込み 掴む"
$PY $S/bake_q.py $S/ft12p_q08 work/t3sub_r/model_weights/qwen_place 2>&1 | grep BAKE_DONE || fail "焼き込み 置く"
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
q() {   # 出力 json、残りは env
  env SUB=work/t3sub_r ${@:2} $PY $S/qwen_gtr.py $S/$1 > $S/${1%.json}.log 2>&1 < /dev/null; grep -q QWEN_GTR_DONE $S/${1%.json}.log || fail "Qwen の答え $1"; }
q ground_off5.json LIST=work/evalcfg/t3_off4.txt BDDL=$F/bddl_files/libero_t3 INIT=$F/init_files/libero_t3 EPS=20
q ground12_u40.json LIST=work/evalcfg/t3_u40.txt BDDL=work/t3_u55 INIT=work/t3_u55_init
q ground12_gtrh.json
./venv/bin/python - <<'PYEOF'
import json, numpy as np, collections
T = "work/t3lite/"
def show(f, by_task=False):
    G = json.load(open(T + f)); by = collections.defaultdict(list)
    for g in G: by[g["task"][:34] if by_task else "全体"].append(g)
    for t, L in by.items():
        pk = [g["pick_xy"] * 100 for g in L]; pz = [g["pick_z"] * 100 for g in L]; pl = [g["place_xy"] * 100 for g in L if g.get("place_xy") is not None]
        print(f"{f:22s} {t:36s} n {len(L):3d} 掴む 中央 {np.median(pk):5.1f}cm 3cm超 {sum(x > 3 for x in pk):3d} 高さ 中央 {np.median(pz):+5.1f} | 置く 中央 {np.median(pl) if pl else float('nan'):5.1f}cm 2cm超 {sum(x > 2 for x in pl):3d}/{len(pl)}", flush=True)
show("ground_off4.json", True); show("ground_off5.json", True); show("ground_gtrh.json"); show("ground12_gtrh.json"); show("ground12_u40.json")
PYEOF
R=$(cut -d' ' -f1 $D/refiners.txt); N=$(cut -d' ' -f2 $D/refiners.txt); [ -f $R ] && [ -f $N ] || fail "補正器が無い"
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
H=$S/mini25/head_t2.pt
sm() {
  [ "$(cat $D/$1_$2_?.log | grep -c EVAL_DONE)" = 3 ] || fail "評価 $1 $2"
  $PY - $D/$1_$2 $1 $2 <<'PYEOF'
import json, glob, sys, time
R = sum((json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "_?.json"))), []); S = [r for r in R if r["success"]]; md = lambda k: sorted(r.get(k, 0) for r in S)[len(S) // 2] if S else "-"
print(time.strftime("%H:%M"), sys.argv[2], sys.argv[3] + ": 成功", len(S), "/", len(R), "ep0", sum(r["ep"] == 0 for r in S), "持ち上げ", sum(r["lift"] > .03 for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 成功本の中央 step", md("steps"), "jerk", md("jerk"), "| 課題別 " + " ".join("%s %d/%d" % (t[9:20], sum(r["success"] for r in R if r["task"] == t), sum(r["task"] == t for r in R)) for t in sorted({r["task"] for r in R})) if sys.argv[3] == "o" else "", flush=True)
PYEOF
}
evo() {   # 札 頭 → 公式 3 課題 × init 0〜9(新しい Qwen の答え)
  local P=(); for k in 0 1 2; do EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $S/ground_off5.json --shard $k/3 --out $D/$1_o_$k.json > $D/$1_o_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sm $1 o; }
RULE4=1 evo q12r $H
evo q12 $H
P=(); for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --qwen-json $S/ground12_u40.json --shard $k/3 --out $D/q12_u_$k.json > $D/q12_u_$k.log 2>&1 < /dev/null & P+=($!); done
for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground12_gtrh.json --shard $k/3 --out $D/q12_g_$k.json > $D/q12_g_$k.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done; sm q12 u; sm q12 g
rm -f $L; echo S6_DONE
