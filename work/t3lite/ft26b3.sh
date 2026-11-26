#!/bin/zsh
# ★ 2 回目の乗り換え(step 3000・swap がまた増えて空き 5GB): Mac の学習は swap が 2GB/時 で増え、2 周の終わりまでディスクがもたない → step 1500 の途中の保存(_mid)が出たら止め、
#   新しいプロセスで同じ並び・同じ学習率の曲線の step 1500 から続ける(ft7r.py --skip-steps 3000・20 step ごとに MPS の置き場を返す。AdamW の慣性だけ初めから = 始め 20 step は慣らし)。
#   あとは ft26b.sh と同じ: 焼く → 通しの対 u・v・p。引数: 止める台本の pid・学習の pid。印 FT26B_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; B=Qwen/Qwen3.5-0.8B; export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
while ! grep -aq "step 3000/" $S/ft26b2.out; do kill -0 $2 2>/dev/null || { echo "★ 学習が先に止まった"; exit 1; }; /bin/sleep 2; done
kill $1; /bin/sleep 1; kill $2; /bin/sleep 20; kill -0 $2 2>/dev/null && { echo "★ 学習が止まらない"; exit 1; }
[ "$(cat work/t2eval/.mac_busy)" = "ft26b2 $1" ] && rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy
[ -f $S/ft26b_q08_mid/adapter_model.safetensors ] || { echo "★ 途中の保存なし"; exit 1; }
cp -R $S/ft26b_q08_mid $S/ft26b_q08_s3000 || exit 1
L=work/t2eval/.mac_busy; ( set -o noclobber; echo "ft26b3 $$" > $L ) 2>/dev/null || { echo "★ ロックあり"; exit 1; }
echo "$(date +%H:%M) 続き 開始 $(sysctl -n vm.swapusage | cut -c1-48)"
./venv/bin/python $S/pod7/ft7r.py $B $S/ft26b_q08 --resume $S/ft26b_q08_s3000 --skip-steps 3000 --data $S/c7_all2,$S/ft26_rp --epochs 2 --lr 1e-4 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*(00|25|50|75)/|FT_DONE|Error|Traceback"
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
