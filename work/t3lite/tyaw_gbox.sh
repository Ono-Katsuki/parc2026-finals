#!/bin/zsh
# ★ 11/11 箱物(バター・クリームチーズ・プリン = 高さ 1.8〜2.7cm)は先生の掴む高さ(原点 + 2cm)が箱の上の空中だった → 手本の高さ(原点 −1.2〜+0.8cm)へ下げて測る
cd ~/dev/PARC2026_pre; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PLACE_HYS=1 PLACE_NEAR=.04 TFIX=1 WIDE=1 MISSW=.002 INHAND=1 HF_HUB_OFFLINE=1 BDDL=work/t3lite/gtr_bddl INIT=work/none RIM=1
S=work/t3lite; K=pick_up_the_butter,pick_up_the_cream_cheese,pick_up_the_chocolate_pudding
for z in 03 04 02; do
  rm -f $S/tyaw_gbox_z$z.jsonl
  env YAW=obj OFF=0,0,-0.$z ./venv/bin/python $S/tyaw.py $K 0,1 $S/tyaw_gbox_z$z.jsonl < /dev/null > $S/tyaw_gbox_z$z.log 2>&1
  echo "掴む高さ −${z}mm(原点 + 2cm から): 成功 $(grep -c '"ok": true' $S/tyaw_gbox_z$z.jsonl) / $(wc -l < $S/tyaw_gbox_z$z.jsonl | tr -d ' ') 持ち上げ $(./venv/bin/python -c "import json,sys; print(sum(json.loads(l)['lift']>0.03 for l in open('$S/tyaw_gbox_z$z.jsonl')))") 完走 $(grep -c TYAW_DONE $S/tyaw_gbox_z$z.log)"
done
echo GBOX_DONE
