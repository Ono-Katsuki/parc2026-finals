#!/bin/bash
# 次ラウンド用データの搬入: T2教師増補(pool_t2boost)・ノイズ反転(pool_t3_revn8)・追加反転(pool_t3_rev2)。
# 既存の data/*.tar.zst は触らない(チェーンのs01スタンプが効いたままになるため、
# 新しいプールは別名で置き、box側は次セッションに明示取得する)。
set -euo pipefail
H=$HOME/dev/PARC2026_pre
STG=$HOME/dev/parc_payload/data
mkdir -p "$STG"

pack() {  # pack <名前> <workからの相対ディレクトリ...>
  local name=$1; shift
  local out="$STG/$name.tar.zst"
  echo "tar: $name  ($*)"
  (cd "$H/work" && eval tar -cf - "$@") | zstd -T0 -5 -q -o "$out"
  du -sh "$out"
  "$H/venv/bin/python" - "$out" "data/$name.tar.zst" <<'EOF'
import sys
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2],
                    repo_id="katsukiono/parc2026-box", repo_type="dataset")
print("upload 完了:", sys.argv[2])
EOF
}

pack pool_t2boost   pool_t2boost
pack pool_t3_revn8  pool_t3_revn8
pack pool_t3_rev2   pool_t3_rev2
echo "=== 次ラウンド用プールの搬入完了 ==="
