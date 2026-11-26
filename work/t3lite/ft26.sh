#!/bin/zsh
# ★ 11/23 ft26a: 置き場の読み手(Qwen 0.8B の LoRA)を Mac で続きから学習。ft23b_q08 から、新しい全重ねの画 c7_all2(種 8)全部 + 忘れ止め 3,000 枚(c7_all 1,500 + 古い 7 組 1,500)・1 周・lr 1e-4・accum 4。
#   撮り足し c7gen3.sh の印を待つ → 忘れ止めの置き場(リンク)→ 学習(500 step ごとに _mid)→ 机上(c7_ho・gt_u40・gt_view_ho)→ 焼く。印 FT26_DONE。Mac は学習だけにする(通しと重ねない)
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; B=Qwen/Qwen3.5-0.8B; export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while ! grep -q C7GEN3_DONE $S/c7gen3.out; do /bin/sleep 30; done; while [ -e work/t2eval/.mac_busy ]; do /bin/sleep 5; done
L=work/t2eval/.mac_busy; ( set -o noclobber; echo "ft26 $$" > $L ) 2>/dev/null || { echo "★ ロックあり"; exit 1; }; trap "rm -f $L" EXIT
grep -v Gym $S/c7gen3.out | tail -2
./venv/bin/python - <<'P' || exit 1
import glob, os, random
S = "/Users/USER/dev/PARC2026_pre/work/t3lite/"; D = S + "ft26_rp"; os.makedirs(D, exist_ok=True)
for f in glob.glob(D + "/*"): os.unlink(f)
a = sorted(glob.glob(S + "c7_all/*.npz")); b = sorted(x for d in "gt_view gt_view2 gt_view3 gt_view_nz gt_pool gt_train gt_cover".split() for x in glob.glob(S + d + "/*.npz"))
random.Random(26).shuffle(a); random.Random(26).shuffle(b)
for i, f in enumerate(a[:1500] + b[:1500]): os.symlink(f, f"{D}/{i:04d}_{os.path.basename(f)}")
print("忘れ止め", len(os.listdir(D)), "枚(c7_all", len(a), "古い組", len(b), "から)", flush=True)
P
echo "$(date +%H:%M) 学習 開始"
./venv/bin/python $S/pod7/ft7.py $B $S/ft26a_q08 --resume $S/ft23b_q08 --data $S/c7_all2,$S/ft26_rp --epochs 1 --lr 1e-4 2>&1 | grep -E "学習の例|例:|重みの型|step [0-9]*(00|25|50|75)/|FT_DONE|Error|Traceback"
[ -f $S/ft26a_q08/adapter_model.safetensors ] || { echo "★ LoRA なし"; exit 1; }
echo "$(date +%H:%M) 机上"; ./venv/bin/python $S/pod7/qv7.py $B $S/ft26a_q08 $S/fxh/qv_ft26a.json $S/c7_ho $S/gt_u40 $S/gt_view_ho 2>&1 | grep -E "^c7_|^gt_|QV7_DONE|Error|Traceback"
echo "$(date +%H:%M) 焼く"; ./venv/bin/python $S/bake_q.py $S/ft26a_q08 $S/bake_ft26a 2>&1 | grep -E "BAKE_DONE|Error|Traceback"
echo "$(date +%H:%M) FT26_DONE"
