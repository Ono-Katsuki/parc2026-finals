#!/bin/bash
# ★ 10/30 R3 の穴埋め: 先生 v1 を box で(records/2026-10-30/r3x.md の 2)。~/r3x/teacher に先生のコードと lp40_stems.txt を置いて:
#   bash ~/r3x/r3tchr.sh setup        … hphase(HF katsukiono/parc2026-box code/teacher_hphase_1030.tar)・コード・stem の名前を kit へ、T1 の穴の一覧
#   bash ~/r3x/r3tchr.sh smoke        … 1 本だけ試す(/work/tv1_smoke)
#   bash ~/r3x/r3tchr.sh run <N> <穴の一覧> <出力名> [backs] [追加の引数]  … N 本の shard を setsid・nice 10 で(出力 $P/r3gen/<出力名>)。
#     2 周目の例: run 4 r3holes_T1 tchr_t1b 90 --replay-tol 1.0(時間切れは早めに引き継ぐ・再生のずれは手本が sim の一続きなので許す)
#     1 課題 1 本(back は 1 つ。同じ課題・init に別の手本を混ぜると覚えるときにぶつかる)。真っ黒な照明の回も手本にする(--min-bright 0)
# 平均化 OFT の採点条件の失敗(r3gen/dgte_i0)から引き継ぎ、引き継ぐ前の再生の画像も撮る(--prefix-img)→ 最初からの通しの成功手本を作る材料。
#   データ作り(GPU)と並べるので nice 10。sim の描画は EGL(GPU)。
set -uo pipefail
P=$HOME/data/parc; KIT=/work/kit; LP=/work/LIBERO-plus; PY=$HOME/venv_parc/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PARC_LIBERO=$LP PYTHONPATH=$LP:$KIT
export __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
case ${1:-} in
setup)
  for f in work/rh_official.py oft/convert_data.py work/evalcfg/unsolvable_base.txt work/evalcfg/tc.json compe/t1 pipeline/environment.py; do
    [ -e "$KIT/$f" ] && echo "kit に $f あり" || echo "★ kit に $f が無い"
  done
  mkdir -p $KIT/work/teacher $KIT/work/pool_human_lp40
  cp ~/r3x/teacher/*.py $KIT/work/teacher/
  while read -r s; do [ -n "$s" ] && : > "$KIT/work/pool_human_lp40/$s.npz"; done < ~/r3x/teacher/lp40_stems.txt
  echo "stem の名前 $(ls $KIT/work/pool_human_lp40 | wc -l)"
  HF_TOKEN=$(cat $P/.hf_token) python -c "from huggingface_hub import hf_hub_download as d; print(d('katsukiono/parc2026-box', 'code/teacher_hphase_1030.tar', repo_type='dataset', local_dir='/work/payload'))"
  tar -xf /work/payload/code/teacher_hphase_1030.tar -C $KIT/work/teacher && echo "hphase $(ls $KIT/work/teacher/hphase | wc -l)"
  $PY ~/r3x/r3_holes.py $KIT/work/evalcfg/tc.json $P --gens dgte_i0
  ;;
smoke)
  rm -rf /work/tv1_smoke; mkdir -p /work/tv1_smoke
  # 基タスクごとに 1 本 → 40 本のうち 1 本(shard 0/40)だけ
  cd $KIT && nice -n 10 $PY work/teacher/teacher_v1.py --pool-dirs $P/r3gen/dgte_i0 --tasks-file $P/r3holes_T1.txt --no-ruler-skip --prefix-img \
    --allow-replay-mismatch --per-base 1 --shard 0/40 --backs 35 --out /work/tv1_smoke --workdir /work/tv1_wd_smoke 2>&1 | tail -25
  ls -la /work/tv1_smoke
  ;;
run)   # run <N> <穴の一覧(r3holes_T1 等)> <出力名(tchr_t1 等)> [backs] [先生への追加の引数...]
  N=${2:?shard 数}; HL=${3:?穴の一覧の名前}; ON=${4:?出力名}; BK=${5:-35}; shift 5 2>/dev/null || shift $#; OUT=$P/r3gen/$ON; mkdir -p $OUT
  for i in $(seq 0 $((N - 1))); do
    ( cd $KIT && setsid nohup nice -n 10 $PY work/teacher/teacher_v1.py --pool-dirs $P/r3gen/dgte_i0 --tasks-file $P/$HL.txt --no-ruler-skip --prefix-img \
        --allow-replay-mismatch --per-base 1000 --min-bright 0 --backs "$BK" --out $OUT --workdir /work/tv1_wd_${ON}_$i --shard $i/$N "$@" > $P/r3tchr_${ON}_$i.log 2>&1 < /dev/null & ) > /dev/null 2>&1   # ★ 外側の出力も切る(呼んだ側のパイプを握ったまま残り、カーネルが待ち続けた)
  done
  sleep 5; ps -eo pid,etime,cmd | grep 'teacher_v1[.]py' | cut -c1-120
  ;;
*) echo "usage: r3tchr.sh setup|smoke|run <N> <穴の一覧> <出力名> [backs] [追加の引数]"; exit 1;;
esac
