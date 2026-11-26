#!/bin/zsh
# 10/07 組み合わせの 1 回目・2 回目(combo_chain_1007.sh / combo_chain2_1007.sh)の上げが終わったら、box の r2t3x が見る印 combo_1007_DONE.txt を HF_DATA2_USER の根に置く
cd ~/dev/PARC2026_pre
until grep -qE "COMBO2_DONE|COMBO2_ABORT" work/logs/combo_1007_done.log 2>/dev/null && grep -qE "LANGV_DONE|LANGV_ABORT" work/logs/combo_1007_done.log 2>/dev/null; do sleep 60; done
grep -qE "COMBO_DONE|COMBO2_DONE" work/logs/combo_1007_done.log || { echo "$(date '+%m/%d %H:%M') 両方 ABORT → 印は置かない(box は 40 分待って組み合わせ抜き)"; exit 0; }
n1=$(ls work/pool_combo_l90/*.npz | wc -l | tr -d ' '); n2=$(ls work/pool_combo_lp/*.npz | wc -l | tr -d ' '); n3=$(ls work/pool_lang_lp/*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "pool_combo_l90 $n1 / pool_combo_lp $n2 / pool_lang_lp $n3 ($(date '+%m/%d %H:%M'))" > /tmp/combo_1007_DONE.txt
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_file(path_or_fileobj="/tmp/combo_1007_DONE.txt", path_in_repo="combo_1007_DONE.txt",
    repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", commit_message="combo 10/07 done marker")
print("marker uploaded")
PY
echo "$(date '+%m/%d %H:%M') 印を置いた: $(cat /tmp/combo_1007_DONE.txt)"
