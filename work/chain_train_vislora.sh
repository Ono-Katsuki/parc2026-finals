#!/bin/zsh
# v044ベースライン評価の後に、素のπ₀.₅(pi05_libero_base)からv4と同一レシピ・同一データで学習→holdout評価
# 狙い: v044(順方向LIBERO追加学習済み)の事前分布がT3逆転と干渉している仮説のA/B。
#       変更点は開始チェックポイントだけ。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
while pgrep -f "NEVERMATCH_START_NOW" > /dev/null; do sleep 180; done
echo "=== base起点SFT 開始 $(date '+%m/%d %H:%M') ==="
./venv/bin/python work/train_sft_pi05.py \
  --policy work/pi05_libero_base_bf16 \
  --data work/pool_t3_v5_flat --labels work/t3_labels_v5.csv \
  --holdout 0 --holdout-file work/evalcfg/t3_holdout_v5.txt \
  --boundary-stride 1 --surface expert_vislora --lr 2.5e-5 --steps 2000 \
  --batch 2 --save-every 200 --save-full \
  --out work/sft_t3_vislora > work/t3_sft_vislora.log 2>&1
echo "学習終了 $(date '+%H:%M')"
[ -d work/sft_t3_vislora/checkpoint ] || { echo "★ checkpoint 無し"; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json \
         policy_preprocessor_step_2_normalizer_processor.safetensors \
         policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_vislora/checkpoint/$f" ] || cp "work/pi05_libero_base_bf16/$f" "work/sft_t3_vislora/checkpoint/$f"
done
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy
ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_vislora/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_vislora_server.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 50 --episodes 2 \
  --out work/eval_t3vislora_holdout.json > work/eval_t3vislora_holdout.log 2>&1
kill $SRV 2>/dev/null
sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
grep "成功" work/eval_t3vislora_holdout.log | tail -2
echo "=== base起点SFT+評価 完了 $(date '+%H:%M') ==="
