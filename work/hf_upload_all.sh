#!/bin/zsh
# 全データ(work/pool_* と data_t3oft_synth)を新 HF アカウント HF_DATA_USER の非公開データセットへ、ディレクトリ単位で順次アップロード(2026-09-14)。
#   再実行すると未変更ファイルは飛ばされる(upload_folder はハッシュ差分)。pool_fast_struct は生成中なので最後に回し、後で再実行して差分を足す。
#   nohup zsh work/hf_upload_all.sh > work/logs/hf_upload_all.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
REPO=${REPO:-HF_DATA_USER/parc2026-data}
say() { echo "$(date '+%m/%d %H:%M') $*"; }
first=(work/pool_fast_t12 work/pool_human_spatial work/pool_human_object work/pool_human_goal work/pool_human_libero_10 work/pool_oft work/pool_pi05 work/pool_rp work/data_t3oft_synth work/pool_synth_mix)
rest=()
for d in work/pool_*; do [ -d "$d" ] && [ ! -L "$d" ] || continue; [[ " ${first[@]} " == *" $d "* ]] && continue; [ "$d" = work/pool_fast_struct ] && continue; rest+=("$d"); done
for d in "${first[@]}" "${rest[@]}" work/pool_fast_struct; do
  [ -d "$d" ] || continue
  name=$(basename "$d"); n=$(ls "$d" | wc -l | tr -d ' '); sz=$(du -sh "$d" | cut -f1)
  say "== $name ($n ファイル, $sz)"
  for try in 1 2 3; do
    ./venv/bin/python - "$d" "$name" "$REPO" <<'PY' && break
import sys
from huggingface_hub import HfApi
d, name, repo = sys.argv[1:4]
HfApi().upload_folder(folder_path=d, path_in_repo=name, repo_id=repo, repo_type="dataset",
                      commit_message=f"add {name}")
print("uploaded", name, flush=True)
PY
    say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
done
say "HF_UPLOAD_ALL_DONE"
