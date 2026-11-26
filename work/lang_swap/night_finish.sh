#!/bin/zsh
# 10/02 夜: 注釈付け(R1 のログ)と籠の手本の追加生成が終わったら、HF へ送り、マニフェストと kit を作り直す
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
while kill -0 $(cat work/lang_swap/gen2.pid) 2>/dev/null || pgrep -f "work/annotate_replay.py" > /dev/null; do sleep 120; done
say "注釈: t12 $(ls work/pool_mac_t12_objpos | wc -l | tr -d ' ') / rb $(ls work/pool_mac_t12_rb_objpos | wc -l | tr -d ' ') ファイル、籠の手本 $(ls work/pool_lang_swap/*.npz | wc -l | tr -d ' ') ファイル"
for d in pool_mac_t12_objpos pool_mac_t12_rb_objpos pool_lang_swap; do
  HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" <<'PY' || { echo "★ $d の HF 送付に失敗"; exit 1; }
import os, sys
from huggingface_hub import HfApi
d = sys.argv[1]
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="HF_DATA2_USER/parc2026-data2", repo_type="dataset", folder_path=f"work/{d}",
    path_in_repo=d, commit_message=f"{d}(10/02 夜)")
print("UPLOAD_DONE", d)
PY
done
./venv/bin/python work/make_r2_manifest.py 2>&1 | tail -3
git add work/evalcfg/r2_manifest.json && git commit -q -m "マニフェスト: R1 自身の例の注釈・籠の手本の追加(10/02 夜、night_finish.sh)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
HF_TOKEN=$(cat ~/.hf_token_main) bash oft_gpu/pack_payload.sh kit 2>&1 | tail -2
say "kit $(shasum -a 256 ~/dev/parc_payload/code/kit.tar.zst | cut -c1-12) / マニフェスト $(./venv/bin/python -c "import json; print(json.load(open('work/evalcfg/r2_manifest.json'))['id'])")"
say "NIGHT_FINISH_DONE"
