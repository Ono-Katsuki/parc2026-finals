#!/bin/bash
# ★ 10/30 r3x の box 起動(新しいインスタンス 1 本で全部)。記録 records/2026-10-30/r3x.md。~/r3x に置いて setsid で:
#   setsid nohup bash ~/r3x/r3x_boot.sh >> ~/r3x/boot.log 2>&1 < /dev/null &
# 1) 覚えた成功の頑健さ: r3mem 45k(HF HF_MODELS_USER pi/r3/r3mem/ckpt_45000)と π ベースを memS(seed 43)・memN(観測ノイズ σ 0.01)・
#    memM(σ 0.003)で対に測る(r3_pi.sh の評価レーン、学習レーンは p20 の印があるので学習しない)
# 2) 6 つ済んだら π のレーンを止め、T2 の残りを平均化 OFT で(r3_datagen.sh、dgte_i0 の続き。DG_PASSES=0・DG_TRACKS=T2)
date '+%m/%d %H:%M:%S UTC'
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
[ -d /work ] && [ ! -L /work ] && [ -z "$(ls -A /work)" ] && rmdir /work; mkdir -p /opt/dlami/nvme/work; [ -e /work ] || ln -s /opt/dlami/nvme/work /work
S3=s3://S3_BUCKET/data/katsuki-ono
P=$HOME/data/parc; ST=$P/stamps
if [ ! -f /work/.parc_pulled ]; then
  echo "data-pull"; parc-home-sync data-pull --exclude "parc/runs/*" --exclude "parc/zips/*" --exclude "parc/pools_r2_*" --exclude "parc/resume_r3/*" --exclude "parc/r3gen/*" >> ~/data_pull.log 2>&1 && touch /work/.parc_pulled; tail -1 ~/data_pull.log | cut -c1-200
fi
aws s3 sync $S3/parc/r3gen/ $P/r3gen/ --exclude "*" --include "dgte_i0/*" --include "dgte_t1m200/*" --only-show-errors
for d in dgte_i0 dgte_t1m200; do echo "$d: $(ls $P/r3gen/$d/*.npz 2>/dev/null | wc -l) 本"; done
wc -l $P/r3mem_mem*.txt
df -h ~/data /opt/dlami/nvme | cat
[ -s $P/.hf_token ] || { [ -s ~/hf_token_main.txt ] && cp ~/hf_token_main.txt $P/.hf_token && chmod 600 $P/.hf_token && echo "  .hf_token を hf_token_main から作った"; }
for t in .hf_token .hf_token_data .hf_token_data2 .hf_token_models; do [ -s $P/$t ] && echo "  $t あり" || echo "  ★ $t が無い"; done
(
set -e
export HF_TOKEN=$(cat ~/hf_token_main.txt)
python -m pip -q install huggingface_hub zstandard 2>/dev/null || true
get() { python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', sys.argv[1], repo_type='dataset', local_dir='/work/payload'))" "$1"; }
if [ ! -f /work/kit/work/collect_dpo.py ]; then get code/kit.tar.zst; mkdir -p /work/kit && tar --zstd -xf /work/payload/code/kit.tar.zst -C /work/kit; fi
sha256sum /work/payload/code/kit.tar.zst | cut -c1-16
cp ~/r3x/r3_pi.sh ~/r3x/make_mix.py ~/r3x/launch_r3pi.sh ~/r3x/r3_seen_ruler.py ~/r3x/r3mem_select.py ~/r3x/launch_r3mem.sh /work/kit/oft_gpu/
cp ~/r3dg/r3_datagen.sh ~/r3dg/launch_r3dg.sh ~/r3dg/dg_te_server.py /work/kit/oft_gpu/
cp ~/r3x/collect_dpo.py /work/kit/work/collect_dpo.py
grep -q 'mem\[SNM\]' /work/kit/oft_gpu/r3_pi.sh && grep -q PARC_OBS_SIGMA /work/kit/work/collect_dpo.py && grep -q PARC_TASKS_ORDER /work/kit/work/collect_dpo.py \
  && grep -q 'TE_BUDGET_SEC = 10 \*\* 9' /work/kit/oft_gpu/dg_te_server.py && echo "kit: r3x の上書き済み(物差し S/N/M・観測ノイズ・ファイル順・安全弁なしの平均化サーバ)"
LP=/work/LIBERO-plus
if [ ! -f $LP/libero/libero/__init__.py ]; then get code/libero_code.tar.zst; mkdir -p $LP && tar --zstd -xf /work/payload/code/libero_code.tar.zst -C $LP; rm -f /work/payload/code/libero_code.tar.zst; fi
n=$(ls $LP/libero/libero/assets/scenes 2>/dev/null | wc -l)
if [ "$n" -lt 263 ]; then rm -rf $LP/libero/libero/assets; get assets/libero_assets.tar.zst; tar --zstd -xf /work/payload/assets/libero_assets.tar.zst -C $LP/libero/libero; rm -f /work/payload/assets/libero_assets.tar.zst; fi
echo "scenes $(ls $LP/libero/libero/assets/scenes | wc -l)"
for d in "bddl_files/libero_90x:bddl_files/libero_90x" "init_files/libero_90x:init_files/libero_90x" "init_files_newobj/libero_90x:init_files/libero_newobj/libero_90x"; do
  mkdir -p "$LP/libero/libero/${d#*:}" && cp -R "/work/kit/work/l90x_assets/${d%%:*}/." "$LP/libero/libero/${d#*:}/"
done
for s in init_files bddl_files; do T=$LP/libero/libero/$s/libero_t3; [ -L "$T" ] && rm -f "$T"; done
su=""; [ "$(id -u)" = 0 ] || su="sudo -n"
dpkg -s libmagickwand-dev >/dev/null 2>&1 || { $su apt-get update -qq && $su env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmagickwand-dev > /work/wand_apt.log 2>&1; }
dpkg -s libmagickwand-dev >/dev/null 2>&1 && echo "ImageMagick: 入った" || echo "★ ImageMagick が入らない(/work/wand_apt.log)"
# r3mem の最終 ckpt(学習はしないのでベンチも飛ばす)
RUN=/work/pi/runs/pi_r3mem; mkdir -p $RUN
HF_TOKEN=$(cat $P/.hf_token_models) python -c "from huggingface_hub import snapshot_download as s; s('HF_MODELS_USER/parc2026-models', repo_type='dataset', allow_patterns='pi/r3/r3mem/ckpt_45000/*', local_dir='/work/hfck')"
rm -rf $RUN/ckpt_45000; mv /work/hfck/pi/r3/r3mem/ckpt_45000 $RUN/ckpt_45000
[ "$(stat -c %s $RUN/ckpt_45000/model.safetensors)" = 10503552640 ] && echo "r3mem ckpt_45000: 取れた(10,503,552,640 B)"
echo "BATCH=8(10/30 r3x: 学習しないのでベンチを飛ばす)" > $RUN/bench.txt
) || { echo "★ 準備が失敗 → 起動しない"; exit 1; }
[ -f $ST/p20_r3_r3mem ] || { echo "★ p20_r3_r3mem の印が無い(学習レーンが 45k をやり直す)→ 起動しない"; exit 1; }
df -h / /opt/dlami/nvme | cat
echo "== 1) 物差し memS memN memM $(date '+%H:%M:%S UTC')"
R3MEM_SETS='memS memN memM' bash /work/kit/oft_gpu/launch_r3mem.sh
t0=$(date +%s)
while :; do
  k=0; for s in memS memN memM; do for b in r3memc45000 pibase_r3mem; do [ -f $ST/r3e_${b}_$s ] && k=$((k + 1)); done; done
  [ $k -eq 6 ] && break
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "★ 4h で 6 つ済まない($k)→ 先に進む"; break; }
  sleep 60
done
echo "物差し $k/6 済み $(date '+%H:%M:%S UTC')"
/home/katsuki-ono/venv_parc/bin/python ~/r3x/r3mem_compare.py > ~/r3x/compare.txt 2>&1; tail -20 ~/r3x/compare.txt
# π のレーンを止める(setsid のグループごと、PID で)
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*) g=$(ps -o pgid= -p ${p#/proc/} | tr -d ' '); [ -n "$g" ] && kill -TERM -- -$g 2>/dev/null && echo "止めた: pgid $g";; esac; done
for _ in $(seq 1 24); do   # launch_r3dg.sh は r3_pi.sh が 1 本でも残っていると起動しない → 消えるまで最大 2 分待つ
  sleep 5; left=""; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_pi.sh*|*policy_server.py*|*collect_dpo.py*) left="$left ${p#/proc/}";; esac; done
  [ -z "$left" ] && break
done
[ -n "$left" ] && echo "★ 残り:$left"
( flock -w 900 9; parc-home-sync data-push > ~/r3x/push1.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
echo "== 2) T2 の残り(平均化 OFT、dgte_i0 の続き)$(date '+%H:%M:%S UTC')"
export DG_PASSES=0 DG_TRACKS=T2
bash /work/kit/oft_gpu/launch_r3dg.sh
echo "R3X_BOOT_DONE $(date '+%H:%M:%S UTC')"
