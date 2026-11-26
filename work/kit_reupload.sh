#!/bin/bash
# 本体 payload アップロードの完了を待って、kit.tar.zst だけ作り直して再アップロードする。
# (リーク防止修正 d0621b6 を box へ届ける。[p] トリックで自分自身を pgrep で拾わない)
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
while pgrep -f "[p]ack_payload.sh" > /dev/null; do sleep 60; done
echo "本体完了を確認 $(date '+%H:%M')。kit を再パック"
rm -f "$HOME/dev/parc_payload/code/kit.tar.zst"
(cd "$HOME/dev/PARC2026_pre" && eval tar -cf - \
  "--exclude oft/model --exclude oft/venv --exclude '*__pycache__*'" \
  "--exclude finals_sub/model_weights/policy --exclude 'finals_sub/model_weights/*.pt' --exclude 'work/eval7_*'" \
  "oft oft_gpu finals_sub pipeline work/*.py work/*.sh work/evalcfg work/eval7" \
  "work/t3_bal work/t3_gen work/t3_holdout work/t3_holdout_v2 work/pool_labels.csv compe") \
  | zstd -T0 -5 -q -o "$HOME/dev/parc_payload/code/kit.tar.zst"
du -sh "$HOME/dev/parc_payload/code/kit.tar.zst"
./venv/bin/python - <<'EOF'
from huggingface_hub import HfApi
HfApi().upload_file(
    path_or_fileobj="/Users/USER/dev/parc_payload/code/kit.tar.zst",
    path_in_repo="code/kit.tar.zst",
    repo_id="katsukiono/parc2026-box", repo_type="dataset")
print("kit 再アップロード完了")
EOF
