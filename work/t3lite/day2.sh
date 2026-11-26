#!/bin/zsh
# ★ 11/07 高さの基準のバグを直して測り直す(A 修正のみ / B 寄せてから降りる)→ Qwen 全データ
set -e
cd ~/dev/PARC2026_pre; D=work/t3lite/mini3b; J=work/t3lite/ground5_ft5_q08_u40.json; L=work/t2eval/.mac_busy
while [ -f $L ]; do sleep 30; done; echo "day2 $$" > $L; trap 'rm -f $L' EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for g in .03 .012; do
  for k in 0 1 2; do SENSE_GATE=$g caffeinate -i ./venv/bin/python work/t3lite/mini3.py eval --sense-teacher --ref work/t3lite/refd/dref4.pt --qwen-json $J --shard $k/3 --out $D/fx${g}_$k.json > $D/fx${g}_$k.log 2>&1 & done; wait
  n=$(cat $D/fx${g}_*.log | grep -c EVAL_DONE); [ "$n" = 3 ] || { echo "評価が $n/3 本しか完走せず停止"; exit 1; }
  echo "== gate $g"; cat $D/fx${g}_*.log | grep EVAL_DONE | awk '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
done
echo SENSE_FIX_DONE
rm -f $L; trap - EXIT; unset PYTHONPATH
zsh work/t3lite/qwen_all.sh
test -f work/t3lite/ft7_q08/adapter_config.json
echo DAY2_DONE
