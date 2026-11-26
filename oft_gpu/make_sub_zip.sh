#!/bin/bash
# マージ済みモデル → 提出 zip を組む(finals_sub テンプレート使用)。
#   make_sub_zip.sh <merged_model_dir> <out.zip>
# merged_model_dir が "TEMPLATE" のときは payload の soup 重みをそのまま使う。
#
# 検査(実測由来):
#   - compile() で全 py を検査(ast.parse は __future__ 位置違反を見逃す)
#   - config.json の _name_or_path にパスが残っていないか
#   - zip ≤ 20GB
set -euo pipefail
ROOT=${ROOT:-/work}
KIT=$ROOT/kit
SRC=${1:?merged model dir | TEMPLATE}
OUT=${2:?out zip}
W=$ROOT/payload/weights/soup          # アップロード済み提出 soup(hf_cache の供給元)
STAGE=$(mktemp -d "$ROOT/subzip.XXXX")
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/sub/model_weights"
# ★ 11/02 SUB_SERVER で policy_server.py だけ差し替えられる(R2 の本番の T1 = finals_gvss・T2 = finals_gvp1、ほかは finals_sub と同じ)
cp "${SUB_SERVER:-$KIT/finals_sub/policy_server.py}" "$STAGE/sub/policy_server.py"
cp "$KIT/finals_sub/requirements.txt" "$KIT/finals_sub/THIRD_PARTY_LICENSES.md" "$STAGE/sub/"
cp -r "$KIT/finals_sub/vendor" "$STAGE/sub/vendor"

# ★ 大物(重み)はコピーせず symlink。python zipfile はリンク先を読むので zip は完全体になる。
#   フルコピーは 15GB の2重化でディスクを食い切る(8/28に2回実測)。
free_mb=$(df -Pm "$(dirname "$OUT")" | tail -1 | awk '{print $4}')
[ "$free_mb" -ge 16000 ] || { echo "★ zip 出力先の空きが ${free_mb}MB (<16GB)。中断"; exit 1; }
if [ "$SRC" = "TEMPLATE" ]; then
  mkdir -p "$STAGE/sub/model_weights/policy"
  for f in "$W/policy"/*; do ln -s "$f" "$STAGE/sub/model_weights/policy/"; done
  for f in "$W"/*_checkpoint.pt; do ln -s "$f" "$STAGE/sub/model_weights/"; done
else
  mkdir -p "$STAGE/sub/model_weights/policy"
  find "$SRC" -maxdepth 1 -type f ! -name "*_checkpoint.pt" \
    -exec ln -s {} "$STAGE/sub/model_weights/policy/" \;
  for f in "$SRC"/*_checkpoint.pt; do ln -s "$f" "$STAGE/sub/model_weights/"; done
fi
# ★ hf_cache は transformers の動的モジュールキャッシュ(148KB)。15.7GBのsoup配下に
#   置いていたため、payload が消えると zip 工程ごと死んだ(box実測 8/30)。kit 同梱を優先。
HFC=$W/hf_cache
[ -d "$HFC" ] || HFC=${KIT:-/work/kit}/finals_sub/model_weights/hf_cache
[ -d "$HFC" ] || { echo "★ hf_cache が見つからない ($W/hf_cache も kit 側も無い)"; exit 1; }
ln -s "$HFC" "$STAGE/sub/model_weights/hf_cache"
# config.json だけはスクラブで書き換えるので実体コピーに差し替える
rm -f "$STAGE/sub/model_weights/policy/config.json"
if [ "$SRC" = "TEMPLATE" ]; then cp "$W/policy/config.json" "$STAGE/sub/model_weights/policy/"; \
else cp "$SRC/config.json" "$STAGE/sub/model_weights/policy/"; fi

echo "--- 検査: py は compile() で ---"
"${VENV:-$HOME/venv_parc}/bin/python" - "$STAGE/sub" <<'EOF'
import pathlib, sys
bad = []
for p in pathlib.Path(sys.argv[1]).rglob("*.py"):
    try:
        compile(p.read_text(), str(p), "exec")
    except SyntaxError as e:
        bad.append(f"{p}: {e}")
if bad:
    print("★ compile 失敗:\n" + "\n".join(bad)); sys.exit(1)
print("compile 全通過")
EOF

echo "--- 検査: _name_or_path ---"
"${VENV:-$HOME/venv_parc}/bin/python" - "$STAGE/sub/model_weights/policy/config.json" <<'EOF'
import json, sys
p = sys.argv[1]
cfg = json.load(open(p))
v = str(cfg.get("_name_or_path", ""))
if v.startswith("/") or "\\" in v or "home" in v or "Users" in v:
    cfg["_name_or_path"] = "openvla-oft"
    json.dump(cfg, open(p, "w"), indent=2)
    print(f"スクラブした: {v!r} → 'openvla-oft'")
else:
    print(f"_name_or_path OK: {v!r}")
EOF

echo "--- zip (pythonのzipfileで作成: boxにzipコマンドが無くても動く) ---"
"${VENV:-$HOME/venv_parc}/bin/python" - "$STAGE/sub" "$OUT" <<'ZIPEOF' || { echo "★ zip作成失敗"; exit 1; }
import os, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # 重みは圧縮不能なのでSTORED(高速)
    for root, _, files in os.walk(src, followlinks=True):
        for f in files:
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, src))
print("zip完了:", out)
ZIPEOF
SZ=$(du -sm "$OUT" | cut -f1)
echo "zip: $OUT (${SZ}MB)"
[ "$SZ" -le 20000 ] || { echo "★ 20GB 超過"; exit 1; }
sha256sum "$OUT" | tee "$OUT.sha256"
