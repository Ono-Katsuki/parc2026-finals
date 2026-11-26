#!/bin/bash
# 11/21 夜: 作り直し版 28k(HF runs/pod1120/r3t2rtp/expert_28000)の提出 zip を Pod で作る(元の zip 4e83c9ee の expert を書き換え → 平均化のサーバ → 権利の表記 → 検査)
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; Z=/work/zip/sub_t2_r3t2rtc28000_te10.zip
say() { echo "$(date -u '+%H:%M:%S') mk28: $*"; }; die() { say "★ $*"; exit 1; }
[ -e $Z ] && die "zip が既にある"
mkdir -p /work/dl28
HF_TOKEN=$(cat $P/.hf_token_main) $PY -c "from huggingface_hub import snapshot_download as d; d('katsukiono/parc2026-box', repo_type='dataset', local_dir='/work/dl28', allow_patterns=['runs/pod1120/r3t2rtp/expert_28000/*'])" > /dev/null 2>&1 || die "expert が取れない"
X=/work/dl28/runs/pod1120/r3t2rtp/expert_28000; [ -s $X/expert.safetensors ] && [ -s $X/MANIFEST.json ] || die "expert が揃っていない"
say "expert OK"
z=$(HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl28'))" HF_MODELS_USER/parc2026-models pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip | tail -1) || die "zip が取れない"
[ "$(sha256sum "$z" | cut -c1-8)" = 4e83c9ee ] || die "元の zip の sha が違う"
mv "$z" $Z || die "移せない"
$PY $K/work/t2eval/patch_expert_zip.py $Z $X > /work/zip/patch_rt28000.log 2>&1 || { tail -3 /work/zip/patch_rt28000.log; die "書き換え失敗"; }; grep -v Warn /work/zip/patch_rt28000.log | tail -1 | awk '{print substr($0,1,260)}'
$PY $K/work/t2eval/pte/swap_server.py $Z $K/work/t2eval/pte/srv_sub/policy_server.py || die "サーバ差し替え失敗"
$PY $K/work/t2eval/pte/zip_notice.py $Z pi 2>&1 | tail -2 | awk '{print substr($0,1,200)}'
$PY $K/validate_submission.py $Z --static 2>&1 | tail -1 | grep -q "PASS" || die "検査が通らない"
say "MK28_DONE $(stat -c %s $Z) sha256 $(sha256sum $Z | cut -c1-64)"
