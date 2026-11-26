#!/bin/zsh
# ★ 11/23 夜 ft26b: ft23b から一から 2 周を 1 本で(ft23a → b で 2 周が全部の物差しで上回った・ユーザーの指示)。データは ft26a と同じ(c7_all2 + 忘れ止め ft26_rp)・lr 1e-4・accum 4。
#   学習 → 焼く → 通しの対(配布 off951 + 学習外 u951): u = 掴む・置くとも ft26b、v = 掴むだけ ft26b、p = 掴むだけ ft26a。Mac は 1 本ずつ。印 FT26B_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; B=Qwen/Qwen3.5-0.8B; export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
L=work/t2eval/.mac_busy; ( set -o noclobber; echo "ft26b $$" > $L ) 2>/dev/null || { echo "★ ロックあり"; exit 1; }
echo "$(date +%H:%M) 学習 開始"
./venv/bin/python $S/pod7/ft7.py $B $S/ft26b_q08 --resume $S/ft23b_q08 --data $S/c7_all2,$S/ft26_rp --epochs 2 --lr 1e-4 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*(00|25|50|75)/|FT_DONE|Error|Traceback"
[ -f $S/ft26b_q08/adapter_model.safetensors ] || { echo "★ LoRA なし"; rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy; exit 1; }
echo "$(date +%H:%M) 焼く"; ./venv/bin/python $S/bake_q.py $S/ft26b_q08 $S/bake_ft26b 2>&1 | grep -E "BAKE_DONE|Error|Traceback"
rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy
[ -f $S/bake_ft26b/model.safetensors ] || { echo "★ 焼いた重みなし"; exit 1; }
A=/Users/USER/dev/PARC2026_pre/work/t3lite/bake_ft26b
cp -R work/t3sub_kzs15fdcgymfwhdbgs work/t3sub_kzs15fdcgymfwhudbgs && ln -sfn $A work/t3sub_kzs15fdcgymfwhudbgs/model_weights/qwen && ln -sfn $A work/t3sub_kzs15fdcgymfwhudbgs/model_weights/qwen_place || exit 1
cp -R work/t3sub_kzs15fdcgymfwhdbgs work/t3sub_kzs15fdcgymfwhvdbgs && ln -sfn $A work/t3sub_kzs15fdcgymfwhvdbgs/model_weights/qwen || exit 1
echo "$(date +%H:%M) 通し"
$S/rq28.sh "kzs15fdcgymfwhudbg:off951 kzs15fdcgymfwhvdbg:off951 kzs15fdcgymfwhudbg:u951 kzs15fdcgymfwhvdbg:u951 kzs15fdcgymfwhpdbg:off951 kzs15fdcgymfwhpdbg:u951" > $S/fxh/rq28_b26.out 2>&1
echo "$(date +%H:%M) FT26B_DONE"
