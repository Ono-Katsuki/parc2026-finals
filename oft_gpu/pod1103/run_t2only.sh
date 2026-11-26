#!/bin/bash
# ★ 11/04 新しい Pod で T2 r3t2m5 + T3 の位置当て(4B)。前の Pod は T2 の学習が 10,000 step 付近で落ち、run.sh がそのまま最後まで進んで自動停止した(監査ログ stop 02:49:15、
#   ディスク 150GB に Qwen 27GB を足した満杯が最有力・未確認)。★ 自動停止は成果(expert の HF 退避と T3G_DONE)を確かめたときだけ。失敗では止めない(見張りが締め切り + 1h で止める)。
#   材料: T2 41k の zip(4e83c9ee)・dgte_t2sm2(5,713)・今回の手本 HF data/pod1103/dagt2_41k_fill.tar(通し 364・ppds50〜52)。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; ST=$P/stamps_pod; mkdir -p $ST /work/dl /work/pi /work/t3g
T0=$(cat $ST/t0 2>/dev/null || { date +%s | tee $ST/t0; }); DEADLINE=${POD_DEADLINE:-$((T0 + 7 * 3600))}
say() { echo "$(date -u '+%m/%d %H:%M:%S') t2only[$(( ($(date +%s) - T0) / 60 ))分]: $*"; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_ENABLE_HF_TRANSFER=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1
pod_stop() {
  local id key; id=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); key=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
  say "Pod を止める($1)"; RUNPOD_API_KEY=$key runpodctl stop pod "$id"
}
if ! kill -0 "$(cat $ST/watchdog_pid 2>/dev/null)" 2>/dev/null; then
  setsid bash -c "sleep \$(( $DEADLINE + 3600 - \$(date +%s) )); echo \"\$(date -u) 締め切り+1h stop\" >> $P/pod_watchdog.log; id=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); RUNPOD_API_KEY=\$(tr '\\0' '\\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p') runpodctl stop pod \$id >> $P/pod_watchdog.log 2>&1" > /dev/null 2>&1 < /dev/null &
  echo $! > $ST/watchdog_pid
fi
hfget() { HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('HF_MODELS_USER/parc2026-models', sys.argv[1], repo_type='dataset', local_dir='/work/dl'))" "$1"; }
if [ ! -f $ST/data ]; then
  say "材料"
  if [ ! -f /work/t2_41k/policy/model.safetensors ]; then
    z=$(hfget pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip) || { say "★ zip"; exit 1; }
    [ "$(sha256sum "$z" | cut -c1-8)" = 4e83c9ee ] || { say "★ zip の sha256"; exit 1; }
    $PY - "$z" /work/t2_41k/policy <<'PYZ' || { say "★ 展開"; exit 1; }
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1]); dst = sys.argv[2]
mp = [n for n in z.namelist() if n.endswith("model_weights/policy/model.safetensors")]; assert len(mp) == 1
pre = mp[0][: -len("model.safetensors")]; tmp = dst + ".tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for n in z.namelist():
    if n.startswith(pre) and not n.endswith("/"):
        o = os.path.join(tmp, n[len(pre):]); os.makedirs(os.path.dirname(o), exist_ok=True)
        with z.open(n) as s, open(o, "wb") as d: shutil.copyfileobj(s, d, 1 << 24)
shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst)
PYZ
    rm -f "$z"
  fi
  mkdir -p $P/r3gen
  for rel in data/r3t2m4/dgte_t2sm2.tar data/pod1103/dagt2_41k_fill.tar; do t=$(hfget $rel) || { say "★ $rel"; exit 1; }; tar --no-same-owner -xf "$t" -C $P/r3gen && rm -f "$t"; done
  a=$(ls $P/r3gen/dgte_t2sm2 | grep -c 'npz$'); b=$(ls $P/r3gen/dagt2_fill_41k | grep -c 'npz$'); c=$(ls $P/r3gen/ppds50_i0 | grep -c 'npz$')
  say "  dgte_t2sm2 $a・通し $b・ppds50 $c"; [ "$a" = 5713 ] && [ "$b" = 364 ] && [ "$c" = 186 ] || { say "★ 本数が違う"; exit 1; }
  cp $K/work/t2eval/r3t2m3_memE.txt $P/r3t2m_memE.txt; touch $ST/data
fi
df -h /workspace | tail -1
( PARC_FIN=/work/finrepo bash $K/oft_gpu/pod1103/pod_t3g.sh >> /work/t3g/run.log 2>&1 ) &
G=$!
say "T2 の学習(t2train.sh)"
POD_DEADLINE=$DEADLINE bash $K/oft_gpu/pod1103/t2train.sh >> $P/t2train.log 2>&1; rc=$?
wait $G
df -h /workspace | tail -1; du -sh /workspace/* 2>/dev/null | sort -h | tail -6
say "t2train rc=$rc・expert 印 $(ls $ST | grep -c hfx_r3t2m5)・T3G $(grep -c T3G_DONE /work/t3g/run.log)"
if [ "$rc" = 0 ] && [ -f $ST/hfx_r3t2m5_20000 ] && grep -q T3G_DONE /work/t3g/run.log; then say "T2ONLY_DONE"; pod_stop "成果を確かめた"; else say "★ 成果が揃っていない → 止めない(ログを見る)"; fi
