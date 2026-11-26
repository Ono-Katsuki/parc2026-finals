#!/bin/zsh
# 3 段目(T3 45k)を焼いて zip → その後 T1/T2 を作り直す。
# ★ make_sub_zip.sh は KIT=$ROOT/kit を自分で決めるので ROOT=work/kitroot(kit → リポジトリの symlink)を渡す
setopt errexit
cd ~/dev/PARC2026_pre
R=$PWD; V=$R/work/venv_oft/bin/python; VEND=$R/finals_sub/vendor
A=$R/work/adapters; OUT=$HOME/Downloads
say() { echo "$(date '+%m/%d %H:%M') $*" }
free() { df -g / | tail -1 | awk '{print $4"G"}' }
zipit() { ROOT=$R/work/kitroot VENV=$R/work/venv_oft bash "$R/oft_gpu/make_sub_zip.sh" "$1" "$2" 2>&1 | tail -5 }
bake() {
  say "  焼き込み $(basename $2) → $(basename $3) (空き $(free))"
  "$V" "$R/oft_gpu/soup_from_adapters.py" --base "$1" --a "$2" --b "$2" --vendor "$VEND" --out "$3" 2>&1 | tail -2
  "$V" - "$3/config.json" <<'PY'
import json, sys
p=sys.argv[1]; c=json.load(open(p)); v=str(c.get("_name_or_path",""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    c["_name_or_path"]="openvla-oft"; json.dump(c, open(p,"w"), indent=2)
PY
}

say "1) T3 3 段目(45,000 step、公式 79/100)"
[ -e $R/work/m_t3best/config.json ] || bake "$R/work/m_t3a" "$A/t3oft2/ckpt_18000" "$R/work/m_t3best"
say "2) T3 zip"
zipit "$R/work/m_t3best" "$OUT/sub_t3_45000.zip"
rm -rf "$R/work/m_t3a" "$R/work/m_t3best"
say "   T3 完了 空き $(free)"

say "3) T1/T2: ベースを取り直して f5rep 27k を焼く"
[ -e $R/work/oft_base/config.json ] || "$V" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata",
                  local_dir=os.path.expanduser("~/dev/PARC2026_pre/work/oft_base"), max_workers=8)
print("BASE_OK")
PY
bake "$R/work/oft_base" "$A/f5rep/ckpt_27000" "$R/work/m_t12"
say "4) T1/T2 zip"
zipit "$R/work/m_t12" "$OUT/sub_t12_f5rep27000.zip"
rm -rf "$R/work/m_t12" "$R/work/oft_base"
say "BAKE_MAC2_DONE 空き $(free)"
ls -la $OUT/*.zip | awk '{print int($5/1000000)" MB", $9}'
