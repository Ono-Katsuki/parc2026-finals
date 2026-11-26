#!/bin/bash
# ★ 10/29 暗記の密度テスト r3mem の box 起動(新しいインスタンス 1 本で全部)。~/r3mem に置いて setsid で:
#   setsid nohup bash ~/r3mem/r3mem_boot.sh >> ~/r3mem/boot.log 2>&1 < /dev/null &
# 中身: r3dg_1029.ipynb のセル 1・2 と同じ準備 + S3 から r3gen/dgte_t1m200 を戻す + ~/r3mem の上書き 7 本を kit へ → launch_r3mem.sh
date '+%m/%d %H:%M:%S UTC'
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
[ -d /work ] && [ ! -L /work ] && [ -z "$(ls -A /work)" ] && rmdir /work; mkdir -p /opt/dlami/nvme/work; [ -e /work ] || ln -s /opt/dlami/nvme/work /work
S3=s3://S3_BUCKET/data/katsuki-ono
if [ ! -f /work/.parc_pulled ]; then
  echo "data-pull"; parc-home-sync data-pull --exclude "parc/runs/*" --exclude "parc/zips/*" --exclude "parc/pools_r2_*" --exclude "parc/resume_r3/*" --exclude "parc/r3gen/*" >> ~/data_pull.log 2>&1 && touch /work/.parc_pulled; tail -1 ~/data_pull.log | cut -c1-200
fi
aws s3 sync $S3/parc/r3gen/dgte_t1m200/ ~/data/parc/r3gen/dgte_t1m200/ --only-show-errors
echo "dgte_t1m200: $(ls ~/data/parc/r3gen/dgte_t1m200/*.npz 2>/dev/null | wc -l) 本"; wc -l ~/data/parc/r3mem_mem*.txt
df -h ~/data /opt/dlami/nvme | cat
[ -s ~/data/parc/.hf_token ] || { [ -s ~/hf_token_main.txt ] && cp ~/hf_token_main.txt ~/data/parc/.hf_token && chmod 600 ~/data/parc/.hf_token && echo "  .hf_token を hf_token_main から作った"; }
for t in .hf_token .hf_token_data .hf_token_data2 .hf_token_models; do [ -s ~/data/parc/$t ] && echo "  $t あり" || echo "  ★ $t が無い"; done
(
set -e
export HF_TOKEN=$(cat ~/hf_token_main.txt)
python -m pip -q install huggingface_hub zstandard 2>/dev/null || true
get() { python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', sys.argv[1], repo_type='dataset', local_dir='/work/payload'))" "$1"; }
if [ ! -f /work/kit/work/collect_dpo.py ]; then get code/kit.tar.zst; mkdir -p /work/kit && tar --zstd -xf /work/payload/code/kit.tar.zst -C /work/kit; fi
sha256sum /work/payload/code/kit.tar.zst | cut -c1-16
cp ~/r3mem/r3_pi.sh ~/r3mem/make_mix.py ~/r3mem/launch_r3pi.sh ~/r3mem/r3_seen_ruler.py ~/r3mem/r3mem_select.py ~/r3mem/launch_r3mem.sh /work/kit/oft_gpu/
cp ~/r3mem/collect_dpo.py /work/kit/work/collect_dpo.py
grep -q R3_NO_GEN /work/kit/oft_gpu/r3_pi.sh && grep -q 'startswith("dgte_")' /work/kit/oft_gpu/make_mix.py && echo "kit: r3mem 用の 7 本で上書き済み"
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
) || { echo "★ 準備が失敗 → 起動しない"; exit 1; }
df -h / /opt/dlami/nvme | cat
echo "== launch $(date '+%H:%M:%S UTC')"
bash /work/kit/oft_gpu/launch_r3mem.sh
echo "R3MEM_BOOT_DONE $(date '+%H:%M:%S UTC')"
