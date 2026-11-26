#!/bin/zsh
# 移行(118GB)を待たず、自前構築した /workspace/w2 で走らせる列(2026-09-08)。
#   1) rp_fastsetup.sh の FASTSETUP_DONE を待つ
#   2) data_t3oft の転送完了を待って rp_t3_oft.sh(T3 を f5rep 27k 起点の OFT で学習 → 公式評価)
#   3) LIBERO-plus の textures が揃ったら rp_soup_eval.sh(f5rep 27k × risonly 36k の重み平均)
#      ※ t1r(Background/Light)は textures が要る。T3 は要らないので先に回す。
cd ~/dev/PARC2026_pre
H="root@POD_IP"; PT=17018
S="ssh -p $PT -o ConnectTimeout=20 $H"
ENVW='ROOT=/workspace/w2 LP=/workspace/parc/LIBERO-plus VENV=/workspace/w2/venv_parc PYBOOT=/workspace/vb/bin/python P=/workspace/w2/state FIN=/workspace/w2/finrepo KIT=/workspace/w2/kit'
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "1) fastsetup を待つ"
for i in $(seq 1 120); do
  eval $S "'grep -c FASTSETUP_DONE /workspace/fastsetup.log 2>/dev/null'" | grep -qv '^0$' && break
  eval $S "'grep -c \"★\" /workspace/fastsetup.log 2>/dev/null'" | grep -qv '^0$' && { say "★ fastsetup にエラー"; eval $S "'tail -20 /workspace/fastsetup.log'"; exit 1 }
  sleep 60
done
say "FASTSETUP 完了"

say "2) データ転送を待つ(rsync)"
for i in $(seq 1 120); do
  pgrep -f "[r]sync -a --partial work/data_t3oft" > /dev/null || break
  sleep 30
done
n=$(eval $S "'ls /workspace/w2/pools/data_t3oft/*.npz 2>/dev/null | wc -l'")
[ "$n" -ge 4 ] || { say "★ data_t3oft が $n 本"; exit 1 }
say "  data_t3oft $n 本"

say "3) T3 OFT 学習+評価を着火"
scp -P $PT oft_gpu/rp_t3_oft.sh oft_gpu/rp_soup_eval.sh $H:/workspace/w2/ || exit 1
eval $S "'cd /workspace/w2 && mkdir -p state/logs && nohup env $ENVW bash rp_t3_oft.sh > state/logs/t3_oft.log 2>&1 & sleep 30; tail -5 /workspace/w2/state/logs/t3_oft.log'"
say "T3OFT_LAUNCHED"

say "4) T3 の学習が終わるのを待ち、textures が揃っていれば soup 評価も回す"
for i in $(seq 1 480); do
  eval $S "'grep -c T3_OFT_DONE /workspace/w2/state/logs/t3_oft.log 2>/dev/null'" | grep -qv '^0$' && break
  sleep 120
done
say "T3_OFT_DONE"
tex=$(eval $S "'ls /workspace/parc/LIBERO-plus/libero/libero/assets/textures 2>/dev/null | wc -l'")
say "  textures $tex 枚"
if [ "${tex:-0}" -ge 50 ]; then
  eval $S "'cd /workspace/w2 && nohup env $ENVW bash rp_soup_eval.sh > state/logs/soup_eval.log 2>&1 & sleep 20; tail -3 /workspace/w2/state/logs/soup_eval.log'"
  say "SOUP_LAUNCHED"
else
  say "SOUP_SKIPPED (textures 未移行)"
fi
