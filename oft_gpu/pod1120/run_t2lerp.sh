#!/bin/bash
# ★ 11/21 T2: 候補(r3t2m4 41k)と作り直し版(r3t2rt 28k)の重みを混ぜた版(pi_lerp.py)を、同じ Pod の memG 400 × 1 の対で測る。
#   ユーザーの指示
#   → 作り直し版そのまま(309 対 320・得 13 失 24)は LB に出さない。成功が落ちず形が残る混ぜ方があるかを先に手元の対で確かめる。
#   usage: run_t2lerp.sh "<段の並び 例: 0.5 cand>"   段 = 混ぜる割合 α(0 < α < 1。1 に近いほど作り直し版)か cand(候補そのもの)か prev(前の Pod の結果を HF から取って機械の差を見る)
#   段ごとに memG($P/results/memg_<名>_t2)→ 候補が測り済みなら対の比べを $P/pod_compare_lerp_t2.txt に足す(比べ済みは飛ばす)。
#   材料: 候補 = HF HF_MODELS_USER の zip(sha8 4e83c9ee)・作り直し版 = HF katsukiono runs/pod1120/r3t2rtp/expert_28000 を候補に載せ直す(rebuild_from_expert.py が digest を確かめる)。
#   印 T2LERP_DONE。★ 自動停止は付けない(成果を Mac に取って確かめてから手で消す)。途中で落ちたら ★ を出して止まる
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; TF=$P/r3t2m_memE.txt; RES=$P/results; H=$HOME/r3x/pod1120
CAND=/work/r3t2m4_c41000/policy; CTAG=r3t2m4c41000; RT=/work/r3t2rt_c28000/policy; CMP=$P/pod_compare_lerp_t2.txt; NS=${NS:-3}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1
say() { echo "$(date -u '+%m/%d %H:%M:%S') t2lerp: $*"; }
die() { say "★ $*"; exit 1; }
hfget() {  # hfget <repo> <token 名> <パス> → 落とした場所を表示
  HF_TOKEN=$(cat $P/.hf_token_$2) $PY -c "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir='/work/dl'))" "$1" "$3"
}
hfdir() {  # hfdir <repo> <token 名> <dir のパス> → /work/dl/<dir のパス> に落とす
  HF_TOKEN=$(cat $P/.hf_token_$2) $PY -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], repo_type='dataset', local_dir='/work/dl', allow_patterns=[sys.argv[2] + '/*'])" "$1" "$3"
}
sha8() { sha256sum "$1" | cut -c1-8; }
policy_from_zip() {  # policy_from_zip <zip> <出力 dir>(model_weights/policy の中身を <出力>/ へ)
  $PY - "$1" "$2" <<'PYZ'
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1]); dst = sys.argv[2]
mp = [n for n in z.namelist() if n.endswith("model_weights/policy/model.safetensors")]
assert len(mp) == 1, mp
pre = mp[0][: -len("model.safetensors")]
tmp = dst + ".tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for n in z.namelist():
    if n.startswith(pre) and not n.endswith("/"):
        o = os.path.join(tmp, n[len(pre):]); os.makedirs(os.path.dirname(o), exist_ok=True)
        with z.open(n) as s, open(o, "wb") as d:
            shutil.copyfileobj(s, d, 1 << 24)
shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst); print("  policy", sorted(os.listdir(dst)))
PYZ
}
memg() { bash $K/oft_gpu/pod1103/pod_memg.sh "$@" >> $P/pod_memg.log 2>&1; }   # memg <名前> <policy dir> <課題一覧> <サーバ本数> <ポート>
cmp1() {  # cmp1 <A の名> <B の名> <見出し>(両方 DONE のときだけ。比べ済みは飛ばす)
  local A=$RES/memg_$1 B=$RES/memg_$2
  [ -f $A/DONE ] && [ -f $B/DONE ] || return 0
  grep -q "^== $1 vs $2 " $CMP 2>/dev/null && return 0
  { echo "== $1 vs $2 $3($(date -u '+%m/%d %H:%M:%S'))"
    $PY $K/oft_gpu/pair_compare.py $A $B $TF --names $1,$2 2>&1 | tail -8
    $PY $H/rt_terms.py $A $B --names $1,$2 2>&1
    $PY $H/rt_split.py $A $B $TF $H/rep_tids_bundle_t2U.txt --names $1,$2 2>&1; } >> $CMP
  say "比べ $1 vs $2 → $CMP"
}

mkdir -p $RES /work/dl
[ -s $TF ] || cp $K/work/t2eval/r3t2m3_memE.txt $TF
[ "$(grep -c . $TF)" = 400 ] || die "課題一覧が 400 行でない"
[ "$(grep -c . $H/rep_tids_bundle_t2U.txt)" = 3129 ] || die "差し替えた課題の一覧が 3129 行でない"
# --- 材料 1: 候補
if [ ! -f $CAND/model.safetensors ]; then
  say "候補の zip を取る"; z=$(hfget HF_MODELS_USER/parc2026-models models pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip | tail -1) || die "zip が取れない"
  [ "$(sha8 "$z")" = 4e83c9ee ] || die "zip の sha が違う"
  policy_from_zip "$z" $CAND || die "policy の取り出し失敗"; rm -f "$z"
fi
[ "$(sha8 $CAND/model.safetensors)" = 38bbadd3 ] || die "候補の重みの sha が違う"
say "候補 OK(38bbadd3)"
# --- 材料 2: 作り直し版 28k(expert を候補に載せ直す。digest が元の ckpt と一致しなければ rebuild が消して止まる)
if [ ! -f $RT/model.safetensors ]; then
  say "作り直し版の expert を取る"; hfdir katsukiono/parc2026-box main runs/pod1120/r3t2rtp/expert_28000 || die "expert が取れない"
  E=/work/dl/runs/pod1120/r3t2rtp/expert_28000; [ -s $E/expert.safetensors ] && [ -s $E/MANIFEST.json ] || die "expert が揃っていない"
  $PY $K/oft_gpu/rebuild_from_expert.py --base $CAND --expert $E --out $RT || die "載せ直し失敗"
  [ -f $RT/model.safetensors ] || die "載せ直した重みが無い"
fi
say "作り直し版 OK($(sha8 $RT/model.safetensors))"

for st in $1; do
  case $st in
    cand) say "段 cand"; memg ${CTAG}_t2 $CAND $TF $NS 8590; [ -f $RES/memg_${CTAG}_t2/DONE ] || die "候補の memG が終わらない" ;;
    prev)  # 前の Pod(POD_ID)の結果: 同じ A40・同じ DC。機械の差が 0 なら、前の Pod の作り直し版 28k の結果もそのまま対に使える
      if [ ! -f $RES/memg_${CTAG}_prev/DONE ]; then
        say "段 prev"; t=$(hfget katsukiono/parc2026-box main runs/pod1120/pod_memg_rt_t2.tar | tail -1) || die "前の結果が取れない"
        rm -rf /work/prev; mkdir -p /work/prev; tar xf "$t" -C /work/prev --no-same-owner || die "展開失敗"; rm -f "$t"
        for n in r3t2rtc28000 $CTAG; do d=$(find /work/prev -maxdepth 4 -type d -name "memg_${n}_t2" | head -1); [ -n "$d" ] || die "前の結果に memg_${n}_t2 が無い"
          [ "$(ls $d | grep -c 'npz$')" = 400 ] || die "前の結果 $n が 400 本でない"; rm -rf $RES/memg_${n}_prev; mv $d $RES/memg_${n}_prev; touch $RES/memg_${n}_prev/DONE; done
      fi ;;
    0.*) n=lerp$(echo $st | awk '{printf "%02d", $1 * 100}'); say "段 $n(α $st)"
      if [ ! -f /work/$n/policy/model.safetensors ]; then rm -rf /work/$n; mkdir -p /work/$n
        $PY $H/pi_lerp.py $CAND $RT /work/$n/policy $st 2>&1 | tee /work/$n/lerp.log | tail -3; grep -q PI_LERP_DONE /work/$n/lerp.log || die "混ぜ失敗 $n"; fi
      memg ${n}_t2 /work/$n/policy $TF $NS 8590; [ -f $RES/memg_${n}_t2/DONE ] || die "$n の memG が終わらない" ;;
    *) die "知らない段 $st" ;;
  esac
  # 比べ: 混ぜた版 対 候補(この Pod)・候補 この Pod 対 前の Pod・混ぜた版 対 作り直し版(前の Pod。機械の差が 0 のときだけ読む)
  for d in $RES/memg_lerp*_t2; do [ -d $d ] || continue; n=$(basename $d); n=${n#memg_}
    cmp1 $n ${CTAG}_t2 "混ぜた版 対 候補(同じ Pod)"; cmp1 $n r3t2rtc28000_prev "混ぜた版 対 作り直し版 28k(前の Pod の結果)"; done
  cmp1 ${CTAG}_t2 ${CTAG}_prev "参考(機械の違いだけ): 候補 この Pod 対 前の Pod"
  say "段 $st 終わり: $(ls $RES | tr '\n' ' ')"
done
say "T2LERP_DONE $1"
