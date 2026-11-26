#!/bin/zsh
# Mac で提出モデルを焼いて zip にする(Pod 停止後)。
#   T1/T2: base + f5rep/ckpt_27000
#   T3   : 上に t3oft/ckpt_27000 → さらに t3oft2/ckpt_18000(公式 79/100)
# ★ 容量を食うので段ごとに中間を消す。ベースは T1/T2 の焼き込み後に不要
setopt errexit
cd ~/dev/PARC2026_pre
R=$PWD; V=$R/work/venv_oft/bin/python; VEND=$R/finals_sub/vendor
A=$R/work/adapters; B=$R/work/oft_base; OUT=$HOME/Downloads
export ROOT=$R KIT=$R VENV=$R/work/venv_oft
say() { echo "$(date '+%m/%d %H:%M') $*" }
free() { df -g / | tail -1 | awk '{print $4"G"}' }

bake() {  # bake <base> <adapter> <out>
  say "  焼き込み $(basename $2) → $(basename $3) (空き $(free))"
  "$V" "$R/oft_gpu/soup_from_adapters.py" --base "$1" --a "$2" --b "$2" --vendor "$VEND" --out "$3" 2>&1 | tail -3
  "$V" - "$3/config.json" <<'PY'
import json, sys
p=sys.argv[1]; c=json.load(open(p)); v=str(c.get("_name_or_path",""))
if v.startswith("/") or "home" in v or "Users" in v or "workspace" in v:
    c["_name_or_path"]="openvla-oft"; json.dump(c, open(p,"w"), indent=2)
PY
}

say "1) T1/T2: base + f5rep 27k"
[ -e $R/work/m_t12/config.json ] || bake "$B" "$A/f5rep/ckpt_27000" "$R/work/m_t12"
say "2) T1/T2 の zip"
[ -f $OUT/sub_t12_f5rep27000.zip ] || bash "$R/oft_gpu/make_sub_zip.sh" "$R/work/m_t12" "$OUT/sub_t12_f5rep27000.zip" 2>&1 | tail -4
say "   空き $(free)"

say "3) T3 2 段目: + t3oft 27k"
rm -rf "$B"   # ベースはもう要らない(HF から再取得可)
echo "$(date '+%Y-%m-%d %H:%M') rm work/oft_base (15GB、公開 OFT ベース。Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata から再取得可。T3 焼き込みの枠)" >> ~/deletion_ledger.txt
bake "$R/work/m_t12" "$A/t3oft/ckpt_27000" "$R/work/m_t3a"
rm -rf "$R/work/m_t12"
say "4) T3 3 段目: + t3oft2 18k(45,000 step、公式 79/100)"
bake "$R/work/m_t3a" "$A/t3oft2/ckpt_18000" "$R/work/m_t3best"
rm -rf "$R/work/m_t3a"
say "5) T3 の zip"
bash "$R/oft_gpu/make_sub_zip.sh" "$R/work/m_t3best" "$OUT/sub_t3_45000_mac.zip" 2>&1 | tail -4
rm -rf "$R/work/m_t3best"
say "BAKE_MAC_DONE 空き $(free)"
ls -la $OUT/*.zip | awk '{print int($5/1000000)" MB", $9}'
