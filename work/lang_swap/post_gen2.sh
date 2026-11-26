#!/bin/zsh
# 10/02 15:15 post_gen.sh の続き(プローブがメモリを使い切って止まったので、直したプローブから)。プローブ → 注釈(3 並列)+ 籠の手本を HF へ
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/lang_swap/post_gen.pid
say "プローブ 再開始(batch 2、MPS のキャッシュを毎回解放)"
PYTHONPATH="$PWD/oft" oft/venv/bin/python work/lang_swap/probe.py --model /tmp/r1model > work/logs/lang_probe.log 2>&1
say "プローブ rc=$?"
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
for k in 0 1 2; do
  ( ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12 --out work/pool_mac_t12_objpos --shard $k/3 --workdir /tmp/annot_wd_a$k > work/logs/annot_t12_$k.log 2>&1
    ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12_rb --out work/pool_mac_t12_rb_objpos --shard $k/3 --workdir /tmp/annot_wd_b$k > work/logs/annot_rb_$k.log 2>&1 ) &
done
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY' > work/logs/lang_upload.log 2>&1
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path="work/pool_lang_swap",
    path_in_repo="pool_lang_swap", commit_message="pool_lang_swap: 籠の 4 種類の手本(10/02)")
print("UPLOAD_DONE")
PY
say "籠の手本の HF: $(tail -1 work/logs/lang_upload.log)"
wait
say "注釈 終了: $(grep -h ANNOT_DONE work/logs/annot_*_?.log | tr '\n' ' ')"
