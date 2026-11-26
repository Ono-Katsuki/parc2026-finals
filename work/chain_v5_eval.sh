#!/bin/zsh
# v5学習の完了を待って: checkpoint配信 → holdout 50×2 評価 → 復元
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw
export PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre"
echo "=== v5評価チェーン待機 $(date '+%H:%M') ==="
while pgrep -f "train_sft_pi05" > /dev/null; do sleep 60; done
echo "学習終了 $(date '+%H:%M')"
sleep 20
if [ ! -d work/sft_t3_v5/checkpoint ]; then
  echo "★ checkpoint が無い"; ls work/sft_t3_v5; exit 1
fi
# processor 4ファイルはベースの物を使う（v4 と同じレシピ）
for f in policy_preprocessor.json policy_postprocessor.json \
         policy_preprocessor_step_2_normalizer_processor.safetensors \
         policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -e "work/sft_t3_v5/checkpoint/$f" ] || cp "finals_pi/model_weights/policy/$f" "work/sft_t3_v5/checkpoint/$f"
done
# フライパン生産（CPU sim）が残っていれば終了を待つ
while pgrep -f "make_t3_demos" > /dev/null; do sleep 30; done
cd finals_pi/model_weights
[ -e policy_v044_orig ] || mv policy policy_v044_orig
rm -f policy
ln -s "$HOME/dev/PARC2026_pre/work/sft_t3_v5/checkpoint" policy
cd ~/dev/PARC2026_pre
PARC_IMGFIX=1 ./venv/bin/python finals_pi/policy_server.py --port 8033 > work/t3_v5_server.log 2>&1 &
SRV=$!
for i in {1..60}; do curl -s -o /dev/null http://127.0.0.1:8033/ && break; sleep 5; done
sleep 5
echo "server 起動 $(date '+%H:%M') pid=$SRV"
./venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_holdout \
  --server-url http://127.0.0.1:8033 --limit 50 --episodes 2 \
  --out work/eval_t3v5_holdout.json > work/eval_t3v5_holdout.log 2>&1
kill $SRV 2>/dev/null
sleep 5
cd finals_pi/model_weights && rm -f policy && mv policy_v044_orig policy
cd ~/dev/PARC2026_pre
grep "成功" work/eval_t3v5_holdout.log | tail -3
echo "=== チェーン完了 $(date '+%H:%M') ==="
