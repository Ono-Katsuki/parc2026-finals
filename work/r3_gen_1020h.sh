#!/bin/zsh
# 10/20 05:10 u55 の生成の後半を 2 本で手伝う(r3_gen_1020.sh の組み合わせ 2 本が終わって CPU が 2 本空いたため)。
#   受け持ち = u55 の shard 0 の 22〜28 番 + shard 1 の 20〜28 番(16 課題、work/r3_gen_1020h_names.txt)。
#   元の shard 0 は 21 番、shard 1 は 19 番を終えた所で止める(見張りが kill。保存は print の前なので行の直後に止めれば壊れない)。
#   設定は r3_gen_1020.sh と同じ(TX_BLACK_REDRAW=6 ほか)。種だけ別(5210+i)。出力は別の置き場 work/pool_t3u1020h(summary_{0,1}.json が元の 2 本と重ならないように)。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
echo "$(date '+%m/%d %H:%M') 手伝いの生成開始"
NAMES=$(grep -v '^$' work/r3_gen_1020h_names.txt | paste -sd'|' -)
for i in 0 1; do
  nice -n 5 ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --exclude-bench /nonexistent --mech "A|C|D|E" --inits 12 --vis --vis-force \
    --init-dir work/t3_u55_train_init --seed $((5210+i)) --shard $i/2 --out work/pool_t3u1020h > work/logs/t3u1020h_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') GEN1020H_DONE u55 後半 $(ls work/pool_t3u1020h/*.npz 2>/dev/null | wc -l | tr -d ' ') 本"
