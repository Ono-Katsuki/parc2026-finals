#!/bin/zsh
# 10/30 R3 の T3 手本(10/28〜29 の格子チェーン、真っ黒な画像の 14 本は pool_t3g1028_black へ外した)を HF_DATA2_USER/parc2026-data2 へ。npz だけ・1 プール 1 commit・上げた後に本数を照合。
#   再実行すると未変更ファイルは飛ばされる(upload_folder はハッシュ差分)。
#   zsh work/hf_upload_r3.sh > work/logs/hf_upload_r3.log 2>&1
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
REPO=${REPO:-HF_DATA2_USER/parc2026-data2}
TOK=${TOK:-$HOME/.hf_token_data2}
say() { echo "$(date '+%m/%d %H:%M') $*"; }
dirs=(work/pool_t3g1028_p1a work/pool_t3g1028_p1b work/pool_t3g1028_p1d work/pool_t3g1028_p2a work/pool_t3g1028_p2b work/pool_t3g1028_p3a work/pool_t3g1028_p3b work/pool_t3art1028)
# ★ 11/01 引数があればそのプールだけ(例: zsh work/hf_upload_r3g.sh work/pool_t3g1101_d6ma work/pool_t3g1101_d6mb)
(( $# )) && dirs=("$@")
ok=1
for d in "${dirs[@]}"; do
  [ -d "$d" ] || { say "★ $d が無い"; ok=0; continue; }
  # ★ 11/01 PREFIX(例 t3pools/): HF_DATA2_USER が満杯 → katsukiono/parc2026-box の t3pools/ へ(REPO=katsukiono/parc2026-box TOK=~/.hf_token_main PREFIX=t3pools/)
  name=${PREFIX:-}${d#work/}; n=$(ls "$d"/*.npz | wc -l | tr -d ' '); sz=$(du -sh "$d" | cut -f1)
  say "== $name ($n 本, $sz)"
  done_=0
  for try in 1 2 3; do
    HF_TOKEN=$(cat "$TOK") ./venv/bin/python - "$d" "$name" "$REPO" <<'PY' && { done_=1; break; }
import os, sys, glob
from huggingface_hub import HfApi
d, name, repo = sys.argv[1:4]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(folder_path=d, path_in_repo=name, repo_id=repo, repo_type="dataset", allow_patterns=["*.npz"],
                  commit_message=f"add {name}(R3 の T3 格子の手本)")
hf = {f.path.split("/")[-1] for f in api.list_repo_tree(repo, path_in_repo=name, repo_type="dataset") if f.path.endswith(".npz")}
loc = {os.path.basename(p) for p in glob.glob(f"{d}/*.npz")}
print(f"  {name}: HF {len(hf)} / 手元 {len(loc)} {'OK' if loc == hf else '★ 不一致'}", flush=True)
raise SystemExit(0 if loc == hf else 1)
PY
    say "  ★ 失敗 (try $try) → 60 秒後に再試行"; sleep 60
  done
  [ $done_ = 1 ] || ok=0
done
[ $ok = 1 ] && say "HF_UPLOAD_R3_DONE" || say "HF_UPLOAD_R3_ABORT"
