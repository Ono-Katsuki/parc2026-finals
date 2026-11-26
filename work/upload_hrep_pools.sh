#!/bin/zsh
# 1mm 選別つき人手再生の 3 プールを HF_DATA2_USER/parc2026-data2 へ上げる(2026-09-29)。r2_legs の r2_fetch_dir がここから取る。
# 3 本の再生チェーン(l90_replay_chain / l90_ol_replay_chain / lp_replay_chain)が終わるのを待つ。
#   nohup zsh work/upload_hrep_pools.sh >> work/logs/upload_hrep_pools.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
say "待機: 3 本の再生"
# ★ grep -q + pipefail は待たずに抜けるので出力を捨てる形
while ps -axo command | grep -E "l90_replay_chai[n].sh|l90_ol_replay_chai[n].sh|lp_replay_chai[n].sh|replay_fas[t].py" > /dev/null; do sleep 120; done
for d in work/pool_hrep_lp work/pool_l90_replay work/pool_l90_replay_ol; do
  [ -d "$d" ] || { say "★ $d が無い"; continue; }
  name=${d:t}; n=$(ls $d/*.npz 2>/dev/null | wc -l | tr -d ' '); sz=$(du -sh $d | cut -f1)
  say "== $name ($n ファイル, $sz)"
  for try in 1 2 3; do
    HF_TOKEN=$(cat ~/.hf_token_data2) ./venv/bin/python - "$d" "$name" <<'PY' && break
import os, sys
from huggingface_hub import HfApi
d, name = sys.argv[1:3]
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path=d, path_in_repo=name, repo_id="HF_DATA2_USER/parc2026-data2",
                                                  repo_type="dataset", commit_message=f"add {name}(1mm 選別つき人手再生)")
print("uploaded", name, flush=True)
PY
    say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
done
say "UPLOAD_HREP_DONE"
