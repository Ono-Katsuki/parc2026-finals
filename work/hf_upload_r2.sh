#!/bin/zsh
# R2 の Mac 収集プールを 2 つ目のデータアカウント(HF_DATA2_USER/parc2026-data2)へ送る(2026-09-24)。
#   HF_DATA_USER/parc2026-data は 98.6/100GB で頭打ちなので、R2 以降の自己収集は全部こちらに置く。
#   再実行すると未変更ファイルは飛ばされる(upload_folder はハッシュ差分)ので、収集の進行に合わせて何度でも回す。
#   nohup nice -n 15 zsh work/hf_upload_r2.sh > work/logs/hf_upload_r2.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
REPO=${REPO:-HF_DATA2_USER/parc2026-data2}
TOK=${TOK:-$HOME/.hf_token_data2}
say() { echo "$(date '+%m/%d %H:%M') $*"; }

dirs=(work/pool_mac_t12 work/pool_mac_t12_pi work/pool_mac_t12_rb work/pool_mac_t12_pi_rb)
for d in work/pool_servo_t12/*(/); do dirs+=("$d"); done

for d in "${dirs[@]}"; do
  [ -d "$d" ] || continue
  name=${d#work/}; n=$(ls "$d" | wc -l | tr -d ' '); sz=$(du -sh "$d" | cut -f1)
  say "== $name ($n ファイル, $sz)"
  for try in 1 2 3; do
    HF_TOKEN=$(cat "$TOK") ./venv/bin/python - "$d" "$name" "$REPO" <<'PY' && break
import os, sys
from huggingface_hub import HfApi
d, name, repo = sys.argv[1:4]
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
    folder_path=d, path_in_repo=name, repo_id=repo, repo_type="dataset",
    commit_message=f"add {name}")
print("uploaded", name, flush=True)
PY
    say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
done
say "HF_UPLOAD_R2_DONE"
