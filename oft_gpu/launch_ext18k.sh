#!/bin/bash
# ★ 10/07 ユーザーの指示: r2tsel2 と r2tmargin(各 9k)の良い方を、
#   r2t3x(T3、18k)の学習の後に 9k の続きから 18k まで伸ばす(LR 定数・同じ配合・同じ seed、最終 ckpt の AdamW から --resume)。
#   どちらを伸ばすか: ~/data/parc/ext_leg.txt があればそれ。無ければ box の評価(t2colB と t2 の成功の合計)の多い方、同点は r2tmargin。
#   GPU 枠の終わり(15:17 JST 頃)に近いので 2,250 step ごとに保存して HF へ(途中で切れても最新の ckpt が残る)。最終評価は Mac(box の枠が残らない)。
#   使い方(box): setsid nohup bash ~/launch_ext18k.sh >> ~/data/parc/ext18k_launch.log 2>&1 < /dev/null &
set -u
P=$HOME/data/parc; KIT=/work/kit; RES=$P/results
say() { echo "$(date '+%m/%d %H:%M') [ext18k] $*"; }
trainer_running() { for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *python*train_oft_sft.py*) return 0;; esac; done; return 1; }
t3x_running() { for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *bash*launch_r2t3x.sh*) return 0;; esac; done; return 1; }
ST=$P/stamps
say "r2tmargin の学習済み + r2t3x の学習(と HF への写し)の終わりを待つ"
# ★ r2t3x の起動スクリプトが途中で落ちても、r2tmargin の学習の前や途中には動かない(学習を 2 本並べると GPU が足りない)
until [ -f "$ST/s20_r2tmargin_0" ] && ! t3x_running && ! trainer_running; do sleep 60; done
# 2 本の評価(t2colB)がそろうのを待つ(最大 60 分、指定があれば待たない)
w=0; until { [ -f "$RES/eval_r2tmargin_t2colB/DONE" ] && [ -f "$RES/eval_r2tsel2_t2colB/DONE" ]; } || [ -s "$P/ext_leg.txt" ] || [ $w -ge 60 ]; do sleep 60; w=$((w + 1)); done
trainer_running && { say "★ 別の学習が動いている → 止める"; exit 1; }
say "r2t3x の終わりを確認($(grep -a -c R2T3X_DONE $P/r2t3x_launch.log 2>/dev/null) 回 DONE)"
score() {  # score <leg>: t2colB と t2 の成功の数
  ~/venv_parc/bin/python - "$RES" "$1" <<'PY'
import glob, json, sys, numpy as np
res, leg = sys.argv[1:3]; s = 0
for r in ("t2colB", "t2"):
    for f in glob.glob(f"{res}/eval_{leg}_{r}/*.npz"):
        try:
            m = np.load(f, allow_pickle=True)["meta"]; m = json.loads(str(m.item() if m.shape == () else m))
            s += sum(bool(e.get("success")) for e in m["episodes"])
        except Exception:
            pass
print(s)
PY
}
if [ -s $P/ext_leg.txt ]; then LEG=$(head -1 $P/ext_leg.txt | tr -d ' \n'); say "伸ばすレッグ(指定): $LEG"
else
  a=$(score r2tsel2); b=$(score r2tmargin)
  if [ "$a" -gt "$b" ]; then LEG=r2tsel2; else LEG=r2tmargin; fi
  say "伸ばすレッグ(自動: t2colB+t2 の成功 r2tsel2 $a / r2tmargin $b): $LEG"
fi
case $LEG in r2tsel2|r2tmargin) ;; *) say "★ レッグ名が不正: $LEG"; exit 1;; esac
AD=$P/adapters/${LEG}_s0; D=/work/data_$LEG; OUT=/work/runs/${LEG}_s0
for f in "$AD/optimizer.pt" "$AD/trainer_state.json" "$AD/adapter_model.safetensors" "$D/GROUPS.json" "/work/task_meta_$LEG.json" /work/model_r1base/.complete; do
  [ -e "$f" ] || { say "★ $f が無い → 止める"; exit 1; }
done
export HF_MODELS=HF_MODELS_USER/parc2026-models PARC_P=$P PYBOOT=$(command -v python3)
export HF_MODELS_TOKEN=$(cat $P/.hf_token_models)
ENVS="PYTHONPATH=$KIT/oft PARC_OFT_MODEL=/work/oft_model PARC_CHUNK_STRIDE=8 PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CKPT_HOOK=$KIT/oft_gpu/ckpt_push.sh PARC_CKPT_KEEP=18000 ROOT=/work"
ARGS="--save-opt --model /work/model_r1base --vendor $KIT/finals_sub/vendor --data $D --loader $KIT/work --meta /work/task_meta_$LEG.json --out $OUT --steps 18000 --save-every 2250 --batch 4 --accum 16 --lr 5e-5 --seed 0"
cd /work && env $ENVS $HOME/venv_parc/bin/python $KIT/oft/train_oft_sft.py $ARGS --resume "$AD" --resume-check >> $P/train_${LEG}_ext.log 2>&1 \
  || { say "★ --resume-check に失敗(train_${LEG}_ext.log)"; exit 1; }
say "$(grep -a 'resume-check OK' $P/train_${LEG}_ext.log | tail -1)"
say "$LEG を 9k → 18k(2,250 step ごとに保存)"
cd /work && env $ENVS $HOME/venv_parc/bin/python $KIT/oft/train_oft_sft.py $ARGS --resume "$AD" >> $P/train_${LEG}_ext.log 2>&1
rc=$?
say "学習の終わり rc=$rc"
[ -d "$OUT/ckpt_18000" ] || { say "★ ckpt_18000 が無い(途中の ckpt は HF にある)"; exit 1; }
mkdir -p /work/ext_opt && mv "$OUT/ckpt_18000/optimizer.pt" /work/ext_opt/ 2>/dev/null
bash $KIT/oft_gpu/ckpt_push.sh "$OUT/ckpt_18000" 18000 99999 && say "ckpt_18000 を HF へ(adapters/${LEG}_s0/ckpt_18000)"
flock /work/.push.lock parc-home-sync data-push >> $HOME/push_ext.log 2>&1; say "data-push rc=$?"
say "EXT_DONE $LEG"
