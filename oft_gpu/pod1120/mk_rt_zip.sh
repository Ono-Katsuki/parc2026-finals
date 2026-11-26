#!/bin/bash
# ★ 11/21 夜 T2: レグ(run_t2rt.sh)の最終の expert が出たら、その場で提出 zip を作る(最終の memG と並べて。今日の枠に間に合わせるため。出すかどうかは対の比べの後で決める)。
#   元の zip = HF HF_MODELS_USER の候補(r3t2m4 41k・sha8 4e83c9ee・plain)を先に取っておき、印 hfx_<step> を待って expert だけを書き換える。
#   最後に zip の中の重みと、学習の最終 ckpt の全テンソルの digest が同じことを確かめる。平均化のサーバ・権利の表記は Mac で(swap_server.py・zip_notice.py)。
#   usage: mk_rt_zip.sh <step 例 14000>   出力 /work/zip/sub_t2_r3t2rtc<step>_plain.zip   印 RTZIP_DONE
set -uo pipefail
N=$1; P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; SRC=/work/pi/runs/pi_r3t2rt/checkpoint; X=/work/exp_r3t2rt/expert_$N; Z=/work/zip/sub_t2_r3t2rtc${N}_plain.zip
say() { echo "$(date -u '+%m/%d %H:%M:%S') rtzip: $*"; }
die() { say "★ $*"; exit 1; }
[ -f $K/work/t2eval/patch_expert_zip.py ] || die "patch_expert_zip.py が無い"
[ -e $Z ] && die "zip が既にある $Z"
mkdir -p /work/zip /work/dl
say "元の zip を取る"
z=$(HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl'))" HF_MODELS_USER/parc2026-models pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip | tail -1) || die "zip が取れない"
[ "$(sha256sum "$z" | cut -c1-8)" = 4e83c9ee ] || die "元の zip の sha が違う"
say "元の zip OK → expert_$N を待つ"
until [ -f $P/stamps_rt2/hfx_$N ]; do sleep 20; done
[ -s $X/expert.safetensors ] && [ -s $X/MANIFEST.json ] || die "expert が揃っていない"
mv "$z" $Z || die "移せない"
$PY $K/work/t2eval/patch_expert_zip.py $Z $X > /work/zip/patch_rt$N.log 2>&1 || { tail -3 /work/zip/patch_rt$N.log; die "書き換え失敗"; }; grep -v Warn /work/zip/patch_rt$N.log | tail -2 | awk '{print substr($0,1,260)}'
$PY - $Z $SRC <<'PYZ' || die "照らし合わせ失敗"
import sys, zipfile, tempfile, shutil
sys.path.insert(0, "/work/kit/oft_gpu")
from export_expert import digest
from safetensors import safe_open
z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None, "CRC"
d = tempfile.mkdtemp(dir="/work"); n = "model_weights/policy/model.safetensors"
with z.open(n) as s, open(d + "/m.safetensors", "wb") as o: shutil.copyfileobj(s, o, 1 << 24)
with safe_open(d + "/m.safetensors", "pt") as fa, safe_open(sys.argv[2] + "/model.safetensors", "pt") as fb:
    ka, kb = sorted(fa.keys()), sorted(fb.keys()); assert ka == kb, "キーが違う"
    da, db = digest(fa, ka), digest(fb, kb)
shutil.rmtree(d); assert da == db, f"zip の重みが学習の最終と違う {da[:12]} {db[:12]}"
print("zip の重み = 学習の最終(全テンソルの digest", da[:16] + ")・本数", len(z.infolist()))
PYZ
$PY $K/validate_submission.py $Z --static 2>&1 | tail -3 | awk '{print substr($0,1,200)}'
say "RTZIP_DONE $Z $(stat -c %s $Z) バイト sha256 $(sha256sum $Z | cut -c1-64)"
