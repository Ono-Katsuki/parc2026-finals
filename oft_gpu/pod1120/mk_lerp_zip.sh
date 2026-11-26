#!/bin/bash
# ★ 11/21 T2: Pod で測った混ぜた版(/work/<名>/policy。run_t2lerp.sh の段 0.*)を、提出 zip にする(Pod の上で。Mac は空きが 12GB で zip + expert が入らない)。
#   元の zip = HF HF_MODELS_USER の候補(r3t2m4 41k・sha8 4e83c9ee・サーバは plain = LB 0.708 の版と同じ)の expert だけを、その場で書き換える(work/t2eval/patch_expert_zip.py。
#   expert 以外の digest と、書き換え後のテンソルを 1 本ずつ照らす)。最後に zip の中の重みと、測った policy の全テンソルの digest が同じことを確かめる。
#   usage: mk_lerp_zip.sh <名 例 lerp50>   出力 /work/zip/sub_t2_<名>_plain.zip   印 LERPZIP_DONE(権利の表記は Mac で zip_notice.py <zip> pi)
set -uo pipefail
N=$1; P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; SRC=/work/$N/policy; X=/work/$N/expert; Z=/work/zip/sub_t2_${N}_plain.zip
say() { echo "$(date -u '+%m/%d %H:%M:%S') lerpzip: $*"; }
die() { say "★ $*"; exit 1; }
[ -f $SRC/model.safetensors ] || die "混ぜた版が無い $SRC"
[ -f $P/results/memg_${N}_t2/DONE ] || die "この版は測り終えていない"
[ -f $K/work/t2eval/patch_expert_zip.py ] || die "patch_expert_zip.py が無い(Mac から /work/kit/work/t2eval/ へ)"
[ -e $Z ] && die "zip が既にある $Z"
mkdir -p /work/zip /work/dl
if [ ! -f $X/expert.safetensors ]; then rm -rf $X; $PY $K/oft_gpu/export_expert.py $SRC $X > /work/zip/export_$N.log 2>&1 || die "expert の書き出し失敗"; tail -2 /work/zip/export_$N.log | awk '{print substr($0,1,260)}'; fi
[ -s $X/expert.safetensors ] && [ -s $X/MANIFEST.json ] || die "expert が揃っていない"
say "元の zip を取る"
z=$(HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl'))" HF_MODELS_USER/parc2026-models pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip | tail -1) || die "zip が取れない"
[ "$(sha256sum "$z" | cut -c1-8)" = 4e83c9ee ] || die "元の zip の sha が違う"
mv "$z" $Z || die "移せない"
$PY $K/work/t2eval/patch_expert_zip.py $Z $X > /work/zip/patch_$N.log 2>&1 || { tail -3 /work/zip/patch_$N.log; die "書き換え失敗"; }; grep -v Warn /work/zip/patch_$N.log | tail -2 | awk '{print substr($0,1,260)}'
$PY - $Z $SRC <<'PYZ' || die "照らし合わせ失敗"
import sys, zipfile, tempfile, os, shutil
sys.path.insert(0, "/work/kit/oft_gpu")
from export_expert import digest
from safetensors import safe_open
z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None, "CRC"
d = tempfile.mkdtemp(dir="/work"); n = "model_weights/policy/model.safetensors"
with z.open(n) as s, open(d + "/m.safetensors", "wb") as o: shutil.copyfileobj(s, o, 1 << 24)
with safe_open(d + "/m.safetensors", "pt") as fa, safe_open(sys.argv[2] + "/model.safetensors", "pt") as fb:
    ka, kb = sorted(fa.keys()), sorted(fb.keys()); assert ka == kb, "キーが違う"
    da, db = digest(fa, ka), digest(fb, kb)
shutil.rmtree(d); assert da == db, f"zip の重みが測った版と違う {da[:12]} {db[:12]}"
print("zip の重み = 測った版(全テンソルの digest", da[:16] + ")・本数", len(z.infolist()))
PYZ
$PY $K/validate_submission.py $Z --static 2>&1 | tail -3 | awk '{print substr($0,1,200)}'
say "LERPZIP_DONE $Z $(stat -c %s $Z) バイト sha256 $(sha256sum $Z | cut -c1-64)"
