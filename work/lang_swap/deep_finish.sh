#!/bin/zsh
# 10/02 夜(ユーザーの指示): R1 の深掘り収集(deep_r1.sh)が終わったら、注釈(3 並列)→ HF へ →
#   マニフェストと kit を作り直す。最後に DEEP_FINISH_DONE(失敗は ★ の行)。box の起動はそのあと(Playwright)
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
echo $$ > work/lang_swap/deep_finish.pid
until grep -q "R1 の深掘り収集 終了" work/logs/deep_r1_run.log 2>/dev/null; do sleep 120; done
say "深掘り: $(ls work/pool_mac_t12_deep/*.npz | wc -l | tr -d ' ') ファイル、$(grep '完了:' work/logs/deep_r1_collect.log | tail -1)"
# R1 のサーバ(15GB)が落ちてから sim を 3 本(pgrep は負荷時に壊れるので pid で見る)
SRV=$(grep -o "サーバ pid [0-9]*" work/logs/deep_r1_run.log | tail -1 | grep -o "[0-9]*$")
for i in {1..60}; do [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null || break; sleep 5; done
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PYTHONUNBUFFERED=1
for k in 0 1 2; do
  ./venv/bin/python work/annotate_replay.py --pools work/pool_mac_t12_deep --out work/pool_mac_t12_deep_objpos --shard $k/3 \
      --workdir /tmp/annot_wd_d$k > work/logs/annot_deep_$k.log 2>&1 &
done
wait
say "注釈: $(grep -h ANNOT_DONE work/logs/annot_deep_?.log | tr '\n' ' ')"
[ "$(ls work/pool_mac_t12_deep_objpos 2>/dev/null | wc -l | tr -d ' ')" -gt 0 ] || { say "★ 注釈が 0 ファイル"; exit 1; }
for d in pool_mac_t12_deep pool_mac_t12_deep_objpos; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" <<'PY' || { say "★ $d の HF 送付に失敗"; exit 1; }
import os, sys
from huggingface_hub import HfApi
d = sys.argv[1]
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path=f"work/{d}",
    path_in_repo=d, commit_message=f"{d}(10/03、R1 の深掘り)")
print("UPLOAD_DONE", d)
PY
done
./venv/bin/python work/make_r2_manifest.py 2>&1 | grep -E "pool_mac_t12_deep|id|★" | tail -4
grep -q '"pool_mac_t12_deep"' work/evalcfg/r2_manifest.json || { say "★ マニフェストに pool_mac_t12_deep が入っていない"; exit 1; }
git add work/evalcfg/r2_manifest.json && git commit -q -m "マニフェスト: R1 の深掘り(pool_mac_t12_deep と注釈)を追加(deep_finish.sh)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | tail -2
say "kit $(shasum -a 256 ~/dev/parc_payload/code/kit.tar.zst | cut -c1-12) / マニフェスト $(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")"
say "DEEP_FINISH_DONE"
