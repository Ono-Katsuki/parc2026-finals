#!/bin/bash
# ★ 11/02 16:xx UTC T2 の続き(r3t2m4)。15:01 に box が t3lite の特徴抽出(メモリ食い尽くし)で固まり、Stop で /work ごと r3t2m3 の 100k 以降を失った。
#   ユーザーの指示→ HF の T2 候補 80k(pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip、sha256 4038015e)の重みから、
#   r3t2m3 と同じ配合(dgte_t2sm2・新しい手本 ×8・make_mix の引数も同じ)で学習だけ。評価レーンは立てない(評価は Mac)。
#   学習率: r3t2m3 の 80k 時点の値(2.5e-5、総 140k・warmup 3.3% の cosine で 0.411 倍 = 1.03e-5)を山に、warmup 3.3% → cosine で 0。
#     総 step は R3T2M4_STEPS(枠の締め切りに合わせて呼ぶ側が決める)。AdamW の状態は無い(zip は重みだけ)= 新しい周期。
#   ckpt は R3T2M4_CKPT ごと + 最終。export_expert.py で expert だけ(約 0.7GB)を HF HF_MODELS_USER pi/r3/r3t2m4/expert_<step> へ
#     (Mac で oft_gpu/rebuild_from_expert.py で素の π(v044)に差し込んで戻す。expert 以外は素の π と同じ)。
#   R3T2M4_END_BY(epoch 秒): 過ぎたら学習レーンが再開点を書いて止まる(枠が尽きる前に取り出すため)。
#   記録 records/2026-10-30/r3x.md。usage: R3T2M4_END_BY=<epoch> setsid nohup bash ~/r3x/launch_r3t2m4.sh >> ~/data/parc/r3t2m4.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_parc/bin/python; PYV=$HOME/venv_pi/bin/python; TC=$K/work/evalcfg/tc.json; ST=$P/stamps
T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'
TAG=r3t2m4; RUN=/work/pi/runs/pi_$TAG; MIX=/work/mix_r3_$TAG; INIT=/work/t2_80k/policy; XD=/work/exp_$TAG
STEPS=${R3T2M4_STEPS:-28000}; LR=${R3T2M4_LR:-1.03e-5}; CKE=${R3T2M4_CKPT:-4000}
say() { echo "$(date -u '+%m/%d %H:%M:%S') launch_r3t2m4: $*"; }
running() { local p a; for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"$1"*) return 0;; esac; done; return 1; }
# ★ 11/02 16:3x レーンは bash -c の最後のコマンドとして exec され、コマンド行は「bash .../r3_pi.sh」だけになる(TAG は環境変数)
#   → コマンド行の TAG= では見つからず、見張りがすぐ抜けた。r3_pi.sh のプロセスの環境の TAG で見る
lane_alive() { local p; for p in /proc/[0-9]*; do case "$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)" in
  *r3_pi.sh*) tr '\0' '\n' < "$p/environ" 2>/dev/null | grep -qx "TAG=$TAG" && return 0;; esac; done; return 1; }
if [ "${EXPORT_ONLY:-0}" != 1 ]; then
lane_alive && { say "★ 既に $TAG のレーンが動いている"; exit 1; }
[ -n "${R3T2M4_END_BY:-}" ] || { say "★ R3T2M4_END_BY(epoch 秒)が無い → 起動しない"; exit 1; }
for f in "$K/oft_gpu/r3_pi.sh" "$K/oft_gpu/make_mix.py" "$K/oft_gpu/boost_select.py" "$K/oft_gpu/r3_select_demos.py" "$K/oft_gpu/export_expert.py" "$K/work/train_sft_pi05_fast.py" "$TC"; do
  [ -f "$f" ] || { say "★ $f が無い"; exit 1; }
done
grep -q -- "--skip" "$K/oft_gpu/r3_select_demos.py" || { say "★ r3_select_demos.py が古い"; exit 1; }
grep -q R3_POLICY_INIT "$K/oft_gpu/r3_pi.sh" || { say "★ r3_pi.sh に R3_POLICY_INIT が無い"; exit 1; }
mkdir -p "$ST" /work/dl

# 0) 出発点 = HF の T2 候補 80k の zip の model_weights/policy
if [ ! -f "$INIT/model.safetensors" ]; then
  say "80k の zip を HF から"
  Z=$(HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$PY" - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download("HF_MODELS_USER/parc2026-models", "pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip", repo_type="dataset", local_dir="/work/dl"))
PY
) || { say "★ zip を取れない"; exit 1; }
  sha=$(sha256sum "$Z" | cut -c1-8); [ "$sha" = 4038015e ] || { say "★ zip の sha256 が違う($sha)"; exit 1; }
  "$PY" - "$Z" /work/t2_80k <<'PY' || { say "★ zip から policy を取り出せない"; exit 1; }
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1]); dst = sys.argv[2]
mp = [n for n in z.namelist() if n.endswith("model_weights/policy/model.safetensors")]
assert len(mp) == 1, mp
pre = mp[0][: -len("model.safetensors")]
names = [n for n in z.namelist() if n.startswith(pre) and not n.endswith("/")]
tmp = dst + ".tmp"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp + "/policy")
for n in names:
    rel = n[len(pre):]
    os.makedirs(os.path.dirname(f"{tmp}/policy/{rel}") or ".", exist_ok=True)
    with z.open(n) as s, open(f"{tmp}/policy/{rel}", "wb") as d:
        shutil.copyfileobj(s, d, 1 << 24)
shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst)
print("policy", sorted(os.listdir(dst + "/policy")))
PY
  rm -f "$Z"
fi
[ -f "$INIT/model.safetensors" ] || { say "★ $INIT が無い"; exit 1; }

# 1) 選び出し dgte_t2sm2(resume_r3t2m3.sh と同じ引数。data-pull で実体が降りていれば作らない)
SKIP=_smooth_src,evr1gv_i0,dagt1_roll,dagt2_roll,dgte_t1sm,dgte_t1sel,dgte_t2sm,dgte_t2sel,dgte_t1sm2
PREFER=ppds29_i0,ppds30_i0,ppds31_i0,ppds26_i0,ppds27_i0,ppds28_i0,dagt2_fill_memG,dagt2_fill_memE,ppds11_i0,ppds12_i0,ppds13_i0,tplcan_i0
if [ -z "$(ls "$P/r3gen/dgte_t2sm2" 2>/dev/null)" ]; then
  say "選び出し dgte_t2sm2"
  "$PY" "$K/oft_gpu/r3_select_demos.py" "$P" "$TC" --cats "$T2CATS" --out dgte_t2sm2 --skip "$SKIP" --prefer "$PREFER" || { say "★ 選び出しに失敗"; exit 1; }
fi
n=$(ls "$P/r3gen/dgte_t2sm2"/*.npz 2>/dev/null | wc -l); [ "$n" -gt 5000 ] || { say "★ dgte_t2sm2 が $n 本しか無い → 起動しない"; exit 1; }

# 2) 配合(r3_pi.sh の make_mix と同じ引数)+ 新しい手本 ×8
if [ ! -f "$MIX/GROUPS.json" ]; then
  mkdir -p /work/pi
  say "配合を作る(dgte_t2sm2 $n 本)"
  "$PYV" "$K/oft_gpu/make_mix.py" --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "$T2CATS" --jerk-drop 0 --l90-share 0 --ruler-init-min 0 \
    --sources "$P/r3gen/dgte_t2sm2" --jerk-cache /work/pi/jerk_cache.json --tc "$TC" --out "$MIX" --meta-out /work/pi/mix_meta_$TAG.json \
    > "$P/r3_mix_$TAG.log" 2>&1 || { say "★ make_mix 失敗"; tail -20 "$P/r3_mix_$TAG.log"; exit 1; }
  cp "$MIX/MIX.md" "$P/r3_mix_$TAG.md" 2>/dev/null
  "$PYV" "$K/oft_gpu/boost_select.py" "$MIX" "${R3T2M4_BOOST:-8}" || { say "★ 新しい手本の倍率を掛けられない → 起動しない"; exit 1; }
fi
[ -f "$MIX/BOOST.json" ] || { say "★ $MIX に BOOST.json が無い → 起動しない"; exit 1; }

# 3) 学習レーンだけ(評価は Mac)
ENVS="TAG=$TAG R3_POLICY_INIT=$INIT R3_SOURCES=none R3_NO_GEN=1 R3_GEN_POOLS=dgte_t2sm2 R3_CATS='$T2CATS' R3_STEPS=$STEPS R3_LR=$LR R3_CKPT_EVERY=$CKE R3_HF_EVERY=1000000000 R3_EVAL_SETS='' R3_BASE_SETS='' R3_JERK_DROP=0 R3_RULER_INIT_MIN=0 PARC_REC_JOINT=1"
say "起動(手本 $n 課題・$STEPS step・lr $LR・ckpt $CKE ごと・締め切り $(date -u -d @"$R3T2M4_END_BY" '+%H:%M UTC')): $ENVS"
setsid nohup bash -c "cd /work && LANE=train $ENVS R3_END_BY=$R3T2M4_END_BY bash $K/oft_gpu/r3_pi.sh" >> "$P/r3_lane_${TAG}_train.log" 2>&1 < /dev/null &
LP=$!
say "LAUNCH_R3T2M4_OK(レーン pid $LP)"
fi

# 4) ckpt ができたら expert だけを HF へ(レーンが印 r3ck_<TAG>_<n> を付けた後 = 書き終わり)
export_one() {  # export_one <n>
  local n=$1 d="$RUN/ckpt_$1"
  rm -rf "$XD/expert_$n"
  "$PYV" "$K/oft_gpu/export_expert.py" "$d" "$XD/expert_$n" || return 1
  HF_TOKEN=$(tr -d '\n' < "$P/.hf_token_models") "$PY" - "$XD/expert_$n" "pi/r3/$TAG/expert_$n" <<'PY' || return 1
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset",
                      commit_message=f"r3 r3t2m4 {sys.argv[2]} (expert only)")
print("HFUP_OK", sys.argv[2])
PY
  touch "$ST/hfx_${TAG}_$n"
}
# ★ 11/02 16:29 起動直後はレーンのプロセスがまだ exec 前で見つからず、見張りがすぐ抜けた → 待ってから見る。抜けるのは 2 回続けて居ないとき
sleep 60; gone=0
while :; do
  alive=0; lane_alive && alive=1
  [ $alive = 0 ] && gone=$((gone + 1)) || gone=0
  for s in "$ST"/r3ck_${TAG}_*; do
    [ -e "$s" ] || continue; n=${s##*_}
    [ -f "$ST/hfx_${TAG}_$n" ] && continue
    [ -f "$RUN/ckpt_$n/model.safetensors" ] || continue
    say "ckpt $n → expert を HF へ"
    export_one "$n" && say "  ckpt $n: HF pi/r3/$TAG/expert_$n" || say "★ ckpt $n の取り出しに失敗"
  done
  [ $gone -ge 2 ] && break
  sleep 60
done
grep -a -E "学習完了|R3_TRAIN_DONE|★" "$P/r3_lane_${TAG}_train.log" | tail -3
say "R3T2M4_DONE($(ls "$ST"/hfx_${TAG}_* 2>/dev/null | sed 's/.*_//' | sort -n | tr '\n' ' '))"
