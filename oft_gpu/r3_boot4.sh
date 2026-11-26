#!/bin/bash
# ★ 11/02 R3 の 5 セッション目(r3_boot3 から R2 のプールを外した版)。元: 11/01 R3 の 4 セッション目の準備(r3_boot2.sh を元に)。記録 records/2026-10-30/r3x.md「次のセッションの段取り」。
#   (1) /work を NVMe に・data-pull(★ 除外を足した: evalpart = results の複製・選び出しの symlink の置き場 = 実体で降りてくる・R2 のプール = /work へ別に)
#   (2) kit・LIBERO-plus・assets・ImageMagick(r3_boot2.sh と同じ)
#   (3) kit に repo の最新を重ねる(~/r3x/kit_overlay_1101.tgz: oft_gpu・work の .py・teacher・audit・新しい一覧)+ T3 の物差し・統計・点検・格子の課題(~/r3x/*.tgz)
#   (4) R2 のプールを /work へ(~/data/parc/pools_r2_<id> は /work への symlink)。T3 の手本は box_chain が取る
#   usage: setsid nohup bash ~/r3x/r3_boot4.sh >> ~/r3_boot4.log 2>&1 < /dev/null &
echo "== start $(date)"
(
date; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
[ -d /work ] && [ ! -L /work ] && [ -z "$(ls -A /work)" ] && rmdir /work; mkdir -p /opt/dlami/nvme/work; [ -e /work ] || ln -s /opt/dlami/nvme/work /work; ls -la /work | head -3
if [ ! -f /work/.parc_pulled ]; then
  echo "data-pull(出力は ~/data_pull.log)"
  parc-home-sync data-pull --exclude "parc/runs/*" --exclude "parc/zips/*" --exclude "parc/pools_r2_*" --exclude "parc/evalpart/*" \
    --exclude "parc/r3gen/dgte_t1sel/*" --exclude "parc/r3gen/dgte_t1sm/*" --exclude "parc/r3gen/dgte_t1sm2/*" \
    --exclude "parc/r3gen/dgte_t2sel/*" --exclude "parc/r3gen/dgte_t2sm/*" >> ~/data_pull.log 2>&1 && touch /work/.parc_pulled
  tail -1 ~/data_pull.log | cut -c1-200
fi
df -h ~/data /opt/dlami/nvme | cat
ls ~/hf_token_main.txt ~/data/parc/.hf_token ~/data/parc/.hf_token_* 2>&1 | sed 's/^/  /'
[ -s ~/data/parc/.hf_token ] || { [ -s ~/hf_token_main.txt ] && cp ~/hf_token_main.txt ~/data/parc/.hf_token && chmod 600 ~/data/parc/.hf_token && echo "  .hf_token を hf_token_main から作った"; }
) || { echo "★ 段で失敗 rc=$?"; exit 1; }
echo "== 次の段 $(date)"
(
set -e
export HF_TOKEN=$(cat ~/hf_token_main.txt)
python -m pip -q install huggingface_hub zstandard 2>/dev/null || true
get() { python -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', sys.argv[1], repo_type='dataset', local_dir='/work/payload'))" "$1"; }
if [ ! -f /work/kit/oft_gpu/r3_pi.sh ]; then get code/kit.tar.zst; mkdir -p /work/kit && tar --zstd -xf /work/payload/code/kit.tar.zst -C /work/kit; fi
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
# (3) repo の最新を kit に重ねる・T3 の物差しなど
# ★ 11/02 kit_overlay_1102 = 1101 以降の変更 44 本(teacher_x --rim・r3_gen_grid_box の RIM・rim_b・ラメキン/皿の作り手・一覧)+ r3_pi_v2.sh(= repo の r3_pi.sh、launch_r3t*.sh が要求)
for t in kit_overlay_1101 kit_overlay_1102 t3assets f5stats quality grid_p5; do
  [ -f ~/r3x/$t.tgz ] && tar -xzf ~/r3x/$t.tgz -C /work/kit && echo "  重ねた: $t" || echo "  ★ ~/r3x/$t.tgz が無い"
done
cp /work/kit/oft_gpu/r3_pi.sh /work/kit/oft_gpu/make_mix.py /work/kit/oft_gpu/launch_r3pi.sh /work/kit/oft_gpu/launch_r3t2m.sh ~/r3x/ 2>/dev/null || true
grep -q 'r2\*|r3\*' /work/kit/oft_gpu/box_chain.sh && echo "  box_chain: R2_ONLY は r3* も" || echo "  ★ box_chain の R2_ONLY が古い"
df -h / /opt/dlami/nvme | cat
) || { echo "★ 段で失敗 rc=$?"; exit 1; }
# ★ 11/02 r3_boot4: R2 のプール(73GB、OFT の box_chain 用)は取らない。R3 の T1/T2/T3 の再開(π)は ~/data の r3gen・再開点と HF の t3pools だけを使う。
#   box の残りが約 21h なので起動を短くする(r3_boot3 は 40 分のうち R2 のプールが大きい)。
echo "== R3_BOOT4_DONE $(date)"
