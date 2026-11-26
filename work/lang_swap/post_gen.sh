#!/bin/zsh
# 10/02 生成の後: (1) 学習の試運転(MPS、補助課題つき 3 step)→ (2) R1 の収集ログの注釈(3 並列)+ (3) 籠の手本を HF へ
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/lang_swap/post_gen.pid
while kill -0 $(cat work/lang_swap/gen.pid) 2>/dev/null; do sleep 30; done
say "生成終了: $(ls work/pool_lang_swap/*.npz | wc -l | tr -d ' ') ファイル"
# (1) 試運転: R1 の焼き込み(Mac)を出発点、R1 自身 3 ファイル + 籠の手本 3 ファイル
rm -rf /tmp/r1model /tmp/smoke_out; mkdir -p /tmp/r1model
for f in work/f5rep27000_srv/model_weights/policy/*; do ln -s "$PWD/$f" /tmp/r1model/; done
ln -s "$PWD/work/f5rep27000_srv/model_weights/action_head--150000_checkpoint.pt" /tmp/r1model/
ln -s "$PWD/work/f5rep27000_srv/model_weights/proprio_projector--150000_checkpoint.pt" /tmp/r1model/
echo '{"own": 8, "lang": 10}' > /tmp/aux_grp/GROUPS.json
say "試運転 開始"
PYTHONPATH="$PWD/oft" oft/venv/bin/python oft/train_oft_sft.py --model /tmp/r1model --vendor "$PWD/finals_sub/vendor" \
    --data /tmp/aux_grp --loader "$PWD/work" --meta /tmp/none.json --out /tmp/smoke_out --steps 3 --save-every 3 \
    --batch 1 --accum 1 --lr 1e-4 --seed 0 --aux-weight 0.1 --aux-query-frac 0.5 > work/logs/lang_smoke_train.log 2>&1
say "試運転 rc=$?: $(grep -E '補助|step [0-9]+/3|保存|Traceback|Error' work/logs/lang_smoke_train.log | tail -6 | tr '\n' ' ')"
ls /tmp/smoke_out/ckpt_3 2>/dev/null | tr '\n' ' '; echo
# (1b) プローブ(ユーザーの指示): R1 の内部表現から指示された物の位置が読めるか
say "プローブ 開始"
PYTHONPATH="$PWD/oft" oft/venv/bin/python work/lang_swap/probe.py --model /tmp/r1model > work/logs/lang_probe.log 2>&1
say "プローブ rc=$?"
# (2) 注釈(3 並列、プールごとに出力を分ける)
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
for k in 0 1 2; do
  ( ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12 --out work/pool_mac_t12_objpos --shard $k/3 --workdir /tmp/annot_wd_a$k > work/logs/annot_t12_$k.log 2>&1
    ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12_rb --out work/pool_mac_t12_rb_objpos --shard $k/3 --workdir /tmp/annot_wd_b$k > work/logs/annot_rb_$k.log 2>&1 ) &
done
# (3) 籠の手本を HF へ(注釈と並行。ネットワーク待ち)
HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - <<'PY' > work/logs/lang_upload.log 2>&1
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path="work/pool_lang_swap", path_in_repo="pool_lang_swap",
                  commit_message="pool_lang_swap: 籠の 4 種類の手本(10/02)")
print("UPLOAD_DONE")
PY
say "籠の手本の HF: $(tail -1 work/logs/lang_upload.log)"
wait
say "注釈 終了: $(grep -h ANNOT_DONE work/logs/annot_*_?.log | tr '\n' ' ')"
