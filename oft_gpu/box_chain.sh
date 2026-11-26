#!/bin/bash
# 配布GPU環境で「学習→soup→zip→評価」を連続で回すチェーン(ストレージ実測対応版)。
# Jupyter のセルから: !mkdir -p ~/data/parc && HF_PAYLOAD=... bash box_chain.sh 2>&1 | tee -a ~/data/parc/chain.log
#
# ★ ストレージ実測(8/28): `/` は資料の1.7TBではなく **194GBで空き65GB**。
#   予算設計: ピーク≦56GB。
#   - venv / 学習データ → $HOME(40GB, 10分毎自動永続。次セッションの再構築も不要になる)
#   - 提出zip・アダプタ・結果 → ~/data(100GB, data-pushで永続)
#   - ベース(15)+soup重み(15)+LIBERO(10)+レッグsoup(15,1本ずつ) → /work(揮発)
#   - tar は抽出後に即削除。soupは per-seedマージを作らず**アダプタをα/2で順次焼き込み**
#     (soup = base + Δ1/2 + Δ2/2 で数学的に同値。一時45GB→15GB)
#   - レッグは**逐次処理**(学習→soup→zip→評価→soup削除)で大物を同時に持たない
#
# 再開設計: ステージは「スタンプ AND 成果物の実在」。インスタンスが死んでも
# セル再実行で途中から(アダプタ/zip/結果は永続側にあるので学習・評価はやり直さない)。
set -uo pipefail
# R2 レッグ(r2*)の定義は oft_gpu/r2_legs.sh(データは HF_DATA_USER/parc2026-data)
[ -f "$(dirname "$0")/r2_legs.sh" ] && source "$(dirname "$0")/r2_legs.sh"

# ===== 設定 =====
export ROOT=${ROOT:-/work}
export HF_PAYLOAD=${HF_PAYLOAD:?例: export HF_PAYLOAD=<hfユーザ>/parc2026-box}
BASE_REPO="Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata"
KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; FIN=$ROOT/finrepo
VENV=${VENV:-$HOME/venv_parc}; PY=$VENV/bin/python
P=$HOME/data/parc; ST=$P/stamps; RES=$P/results; ZIPS=$P/zips
# ★ R2(09/20): プールは ~/data(98GB 別マウント)に置く。/ は空き 65GB−定常 40GB で R2 プール(pool_rp 21+
#   fast_struct 15+pi05 7+mac_t12 3+mac_t12_pi 6+fast_t12 1+servo 1 ≈ 53GB)が入らない。mix は symlink なので
#   学習中もプールが要る。~/data の予算: プール 53+アダプタ 8+zip 2 本 30 = 91GB → 負けた zip は評価後に消す(下)。
DATA=${DATA:-$P/pools}               # 学習データ(プール)
LEGS=${LEGS:-"t3 t3m t2 f5 d18"}; SEEDS=${SEEDS:-"0 1"}; STEPS=${STEPS:-2000}
# ★ 09/30: R2 レッグだけのときは $DATA(旧プール)を一切使わない。データは r2_prep_data.sh が $P/pools_r2_<id>/ に用意する
R2_ONLY=1; for _l in $LEGS; do case $_l in r2*|r3*) ;; *) R2_ONLY=0;; esac; done   # ★ 10/31 R3 のレッグも旧プール(dpo_data 等、HF から消えて 404)を取らない
mkdir -p "$P" "$ST" "$RES" "$ZIPS" "$ROOT" "$DATA"
# ★ ~/data は data-push した分がS3に載るだけで、新規インスタンスでは空で始まる(実測:
#   セッション3でスタンプ/アダプタが復元されず t3 を再学習した)。チェーンは push しか
#   していなかったので、インスタンス初回だけ pull で復元する。マーカーは揮発側($ROOT)。
# ★ 09/30(点検 4 回目): pull が失敗しても印を付けて進んでいた → 再開点・アダプタが欠けたまま step 0 から学習し、次の push で S3 の
#   再開点を上書きしうる(偽の box で再現)。失敗したら印を付けずに止める(再実行で取り直す)。両レーンと r2_prep_data が同時に来ても pull は 1 回
if [ ! -f "$ROOT/.parc_pulled" ] && command -v parc-home-sync >/dev/null; then
  exec 6>"$ROOT/.pull.lock"; command -v flock >/dev/null && flock 6
  if [ ! -f "$ROOT/.parc_pulled" ]; then
    echo "初回 data-pull で ~/data を復元"
    # ★ 09/30: 途中 ckpt(runs/、HF にある)と zip(作り直せる)は戻さない(S3 は溜まる一方なので、戻す量を ~/data に収める)
    # ★ 10/01: 出力(1 ファイル 1 行・約 2 万行)はセルに流さずログへ。セルに流すと表示が固まりカーネルが [*] のまま抜けなくなった
    echo "  data-pull の出力は $HOME/data_pull.log へ"
    parc-home-sync data-pull --exclude "parc/runs/*" --exclude "parc/zips/*" >> "$HOME/data_pull.log" 2>&1; _rc=$?
    tail -2 "$HOME/data_pull.log" | cut -c1-200
    [ "$_rc" = 0 ] || { echo "★ data-pull 失敗(rc=$_rc)。~/data が欠けたまま進むと再開点・アダプタを失うので止める(再実行で取り直す)"; exit 1; }
    touch "$ROOT/.parc_pulled"
  fi
  command -v flock >/dev/null && flock -u 6
fi
[ -f "$ROOT/.parc_pulled" ] || touch "$ROOT/.parc_pulled"   # parc-home-sync が無い環境(Mac の試験)
# ★ 09/30: box は起動から 12 時間で必ず止まる(延長ボタンは効かない)。止まる前に学習の再開点と評価の途中結果を push する見張りを
#   1 インスタンスに 1 本だけ起こす(両レーンから呼ばれても錠で 1 本。レーンを止めても残るよう別セッション)。oft_gpu/deadline_guard.sh
if [ -n "${OMNICAMPUS_SESSION_DEADLINE_CAP:-}" ] && [ -f "$KIT/oft_gpu/deadline_guard.sh" ] && command -v setsid >/dev/null; then
  ROOT="$ROOT" PARC_P="$P" setsid bash "$KIT/oft_gpu/deadline_guard.sh" </dev/null >/dev/null 2>&1 &
fi
# ★ HFトークンの自動復元。`~/.cache/huggingface` は /opt/dlami/nvme/cache への
#   symlink で**新インスタンスと共に消える**が、`~/data` は S3 側で残る。
#   huggingface_hub は ~/.cache/huggingface/token があれば自動で読むので、
#   ここで戻しておけば以後**誰もトークンの値に触る必要が無い**(手入力も不要)。
if [ ! -s "$HOME/.cache/huggingface/token" ] && [ -s "$P/.hf_token" ]; then
  mkdir -p "$HOME/.cache/huggingface"
  cp "$P/.hf_token" "$HOME/.cache/huggingface/token"
  chmod 600 "$HOME/.cache/huggingface/token"
  echo "HFトークンを ~/data から復元した(値は扱わない)"
fi
export HF_HOME=$ROOT/hf HF_HUB_CACHE=$ROOT/hf
# ★ 09/30(点検): HF_HOME を /work/hf に移すので上の ~/.cache の復元は読まれない。端末で起こしたレーン(セル 1 の HF_TOKEN を
#   持たない)でも payload(kit・アセット)を取れるよう、未設定なら同じ控えを環境変数で渡す(値は表示しない)
[ -z "${HF_TOKEN:-}" ] && [ -s "$P/.hf_token" ] && export HF_TOKEN=$(cat "$P/.hf_token")
export MPLBACKEND=Agg   # Jupyterカーネルのinlineバックエンドが子プロセスを殺すため

say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"
        df -h / "$HOME" 2>/dev/null | tail -2 | awk '{print "  disk:", $6, "avail", $4}'
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
          --format=csv,noheader 2>/dev/null | awk '{print "  gpu:", $0}'; }
stamp() { touch "$ST/$1"; }
# ===== 2 レーン運転(09/25 ユーザーの指示) =====
#   LANE=train: s00〜s20(学習)だけ回して評価はしない。LANE=eval: 学習せず、各レッグのアダプタ(s20 stamp)を待って s30〜s80 を回す。
#   未指定なら従来どおり直列。起動は Jupyter の別セル/端末で 2 本: 先に LANE=train、s15(ベンチ)の stamp が付いたら LANE=eval。
#   GPU は 96GB なので学習(~40GB)と推論(~16GB)は同居できる。soup の CPU マージ(15GB)は空き RAM を見てから。
LANE=${LANE:-}
wait_stamp() {  # wait_stamp <stamp> [<path>] [<最大時間 h>]: 学習レーンの成果を待つ(5 分ごと、1 時間ごとに報告)
  local st=$1 path=${2:-} maxh=${3:-40} t=0
  while ! { [ -f "$ST/$st" ] && { [ -z "$path" ] || [ -e "$path" ]; }; }; do
    [ $t -ge $((maxh*3600)) ] && { echo "★ $st を ${maxh}h 待っても来ない"; return 1; }
    [ $((t % 3600)) -eq 0 ] && say "eval レーン: $st 待ち($((t/3600))h)"
    sleep 300; t=$((t+300))
  done; return 0
}
wait_ram() {  # wait_ram <GB>: 空き RAM がそれ以上になるまで待つ(soup の CPU マージ 15GB を学習と同居させるため)
  local need=$1 t=0
  while [ "$(free -g 2>/dev/null | awk '/Mem:/{print $7}')" -lt "$need" ] 2>/dev/null; do
    [ $t -ge 7200 ] && { echo "(空き RAM ${need}GB 待ち 2h 超 → 続行)"; return 0; }
    sleep 120; t=$((t+120))
  done; return 0
}
need() { [ -f "$ST/$1" ] && [ -e "$2" ] && return 1 || return 0; }  # 0=やる
persist() {  # ★ 09/30(点検): 再開点の背景 push(oft_gpu/resume_push.sh、学習中)と同じ錠で直列にする。
  #   ほかの push が 15 分で終わらなければ今回は飛ばす(評価レーンを push 待ちで止めない。走っている push が大半を送る)
  command -v parc-home-sync >/dev/null || return 0
  if command -v flock >/dev/null; then
    ( flock -w 900 9 || { echo "(data-push 中のため今回の push は飛ばす)"; exit 0; }; parc-home-sync data-push ) 9>"$ROOT/.push.lock" || true
  else parc-home-sync data-push || true; fi; }
# ★ R2(09/20): モデルは 3 つ目のアカウント HF_MODELS_USER/parc2026-models(非公開)へ。トークンは $P/.hf_token_models。
#   アダプタ(~1GB)は全レッグ、zip(15GB)は物差しで基準を超えたレッグだけ(100GB 枠に 6 本しか入らない)。失敗は致命にしない。
export HF_MODELS=${HF_MODELS:-HF_MODELS_USER/parc2026-models}
hf_models_token() { [ -n "${HF_MODELS_TOKEN:-}" ] || { [ -s "$P/.hf_token_models" ] && export HF_MODELS_TOKEN=$(cat "$P/.hf_token_models"); }; [ -n "${HF_MODELS_TOKEN:-}" ]; }
# ★ 09/30: ~/data の S3 は消したものを反映しない(parc-home-sync の data-push / data-pull は --delete を付けない方針)。R1 の zip などが
#   溜まって 197GiB になり、新しいインスタンスの data-pull が ~/data(98GiB)からあふれた。手元で消すものは S3 からも消す。
#   置き場は /etc/parc/home-sync.env(PARC_HOME_BUCKET_PATTERN・PARC_DATA_REGION・PARC_ACCOUNT)から。無ければ既定
if [ -z "${PARC_DATA_S3:-}" ]; then
  _pat=$(grep -m1 '^PARC_HOME_BUCKET_PATTERN=' /etc/parc/home-sync.env 2>/dev/null | cut -d= -f2-)
  _reg=$(grep -m1 '^PARC_DATA_REGION=' /etc/parc/home-sync.env 2>/dev/null | cut -d= -f2-)
  _acc=$(grep -m1 '^PARC_ACCOUNT=' /etc/parc/home-sync.env 2>/dev/null | cut -d= -f2-)
  if [ -n "$_pat" ] && [ -n "$_reg" ] && [ -n "$_acc" ]; then PARC_DATA_S3="s3://${_pat//\{region\}/$_reg}/data/$_acc/parc"; PARC_DATA_REGION=$_reg
  else PARC_DATA_S3=s3://S3_BUCKET/data/katsuki-ono/parc; PARC_DATA_REGION=us-east-1; fi
fi
export PARC_DATA_S3 PARC_DATA_REGION
s3_rm() {  # s3_rm <~/data/parc からの相対パス> [r = ディレクトリごと]。S3 に無くても・aws が無くても止めない
  command -v aws >/dev/null || return 0
  if [ -n "${2:-}" ]; then aws s3 rm "$PARC_DATA_S3/$1/" --recursive --region "${PARC_DATA_REGION:-us-east-1}" --only-show-errors
  else aws s3 rm "$PARC_DATA_S3/$1" --region "${PARC_DATA_REGION:-us-east-1}" --only-show-errors; fi || echo "(S3 から消せなかった: $1)"
  return 0
}
# ★ 09/30: 最初の組を 6 本にすると、AdamW 込みのアダプタ(3.36GiB)× 6 で ~/data(プールの後の空き 30GiB)が 5・6 本目で 5GB を切り、
#   guard_disk で止まる。HF に上がったアダプタは手元(と S3)の optimizer.pt(2.08GiB)を消す。続きを回すとき(本命)は HF から戻す
drop_opt() {  # drop_opt <leg> <seed>
  local ad=$P/adapters/$1_s$2 sz
  [ -f "$ad/optimizer.pt" ] && [ -f "$ST/hfup_adapters_$1_s$2" ] || return 0
  sz=$(du -sh "$ad/optimizer.pt" | cut -f1)
  rm -f "$ad/optimizer.pt" && s3_rm "adapters/$1_s$2/optimizer.pt" \
    && echo "$(date '+%F %T') rm $ad/optimizer.pt ($sz) と S3 の同じもの 理由: ~/data を空ける(6 本で足りない)。HF $HF_MODELS の adapters/$1_s$2 に有り、続きを回すときは戻す" >> "$P/deletion_ledger.txt" \
    && echo "  ~/data を空けた: $ad/optimizer.pt(${sz}、HF に有り)"
}
hf_up() {  # hf_up <ローカル(dir|file)> <repo 内パス>
  hf_models_token || { echo "(HF_MODELS トークン無し: $2 は上げない)"; return 0; }
  [ -f "$ST/hfup_$(echo "$2" | tr / _)" ] && return 0
  "${PYBOOT:-python3}" - "$1" "$2" <<'PYU' && touch "$ST/hfup_$(echo "$2" | tr / _)" || echo "★ HF 退避失敗: $2(続行)"
import os, sys
from huggingface_hub import HfApi
src, dst = sys.argv[1:3]; api = HfApi(token=os.environ['HF_MODELS_TOKEN']); repo = os.environ['HF_MODELS']
api.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
if os.path.isdir(src): api.upload_folder(folder_path=src, path_in_repo=dst, repo_id=repo, repo_type='dataset', commit_message='add '+dst)
else: api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo, repo_type='dataset', commit_message='add '+dst)
print('HF 退避:', dst)
PYU
}
t12_count() {  # t12_count <eval名> → 成功(衝突なし)本数/総本数 を stdout
  "$PY" - "$RES/eval_$1" <<'PYC'
import sys, json, numpy as np, pathlib
ok=n=0
for f in sorted(pathlib.Path(sys.argv[1]).glob('*.npz')):
    try: m=json.loads(str(np.load(f, allow_pickle=True)['meta']))
    except Exception: continue
    for e in m.get('episodes', []): n+=1; ok+= bool(e.get('success') and not e.get('collided'))
print(ok, n)
PYC
}
r2_zip_policy() {  # r2_zip_policy <leg> [<t2評価名>] [<t1r評価名>]: 基準超えなら HF へ、未満なら zip を消して ~/data を空ける
  local leg=$1 t2n=${2:-} t1n=${3:-} keep=0 s2="-" s1="-"
  [ -n "$t2n" ] && [ -d "$RES/eval_$t2n" ] && { s2=$(t12_count "$t2n" | cut -d' ' -f1); [ "${s2:-0}" -ge "${R2_ZIP_MIN_T2:-105}" ] && keep=1; }
  [ -n "$t1n" ] && [ -d "$RES/eval_$t1n" ] && { s1=$(t12_count "$t1n" | cut -d' ' -f1); [ "${s1:-0}" -ge "${R2_ZIP_MIN_T1:-320}" ] && keep=1; }
  # ★ 09/30(点検): 本命(r2eb)は提出候補なので基準によらず残す(以前は基準未満だと本命の zip も消していた)
  is_eb "$leg" && keep=1   # r2eb / r2t1eb / r2t2eb
  echo "zip 方針 $leg: t2=$s2/160(基準 ${R2_ZIP_MIN_T2:-105}) t1r=$s1/360(基準 ${R2_ZIP_MIN_T1:-320}) → $([ $keep = 1 ] && echo 退避 || echo 削除)"
  echo "$leg t2=$s2 t1r=$s1 keep=$keep" >> "$RES/zip_policy.txt"
  if [ $keep = 1 ] || [ "${R2_KEEP_ALL_ZIPS:-0}" = 1 ]; then hf_up "$ZIPS/sub_${leg}.zip" "zips/sub_${leg}.zip"
  else rm -f "$ZIPS/sub_${leg}.zip"; s3_rm "zips/sub_${leg}.zip"; echo "$(date '+%F %T') rm $ZIPS/sub_${leg}.zip (R2 基準未満・アダプタは HF に有り)" >> "$P/deletion_ledger.txt"; fi
}
has() { case " $LEGS " in *" $1 "*) return 0;; *) return 1;; esac; }
drop_leg() { LEGS=$(echo " $LEGS " | sed "s/ $1 / /g" | xargs); }
# ★ box実測(8/29): `~/data` は `/` とは**別マウント**(/dev/loop5 98GB)。`/`だけ見ていると
#   zips側の枯渇(x52のzip生成が13.5GBで停止)を検出できない。両方を見る。
free_mb() { df -Pm "$1" 2>/dev/null | tail -1 | awk '{print $4}'; }
# ★ 09/30(点検): 学習の出力をセルへ流す。以前は `| tail -20` で 1 レッグ(5 時間)の間セルに何も出なかった。box は「セルの
#   出力が 1h 無いと止まる」ので、学習レーンのセルに進み具合を流し続ける(★ 10/01 訂正: 「出力が流れていれば 12h 延命」は誤り。
#   起動から 12h で必ず止まり延長もできない → 止まる前の保存は oft_gpu/deadline_guard.sh)。
#   step の行は 50 本に 1 本(1,000 step ≈ 9 分ごと)、★・保存・再開点の push・エラーはすぐ、最後に末尾 20 行。全部は train_<leg>.log に残る
#   (awk が途中で落ちても cat が残りを読み捨てる = 前の tee と学習本体が SIGPIPE で道連れにならない)
train_progress() {
  awk '{ buf[NR % 20] = $0 }
       /^step [0-9]+\// { if (++n % 50 == 0) { print; fflush() } next }
       /★|保存|resume_push|Traceback|Error|error/ { print; fflush() }
       END { print "--- 学習ログの末尾 ---"; for (i = NR - 19; i <= NR; i++) if (i > 0) print buf[i % 20]; fflush() }'
  cat > /dev/null; }
tree_bytes() {  # tree_bytes <dir>: 中の通常ファイルの大きさの合計(バイト)。読めなければ -1
  "${PYBOOT:-python3}" -c "import os,sys; print(sum(os.path.getsize(os.path.join(r,f)) for r,_,fs in os.walk(sys.argv[1]) for f in fs))" "$1" 2>/dev/null || echo -1; }
guard_disk() {  # 作業領域(/)と成果物領域(zips)の両方が5GB未満で止める
  local f1 f2; f1=$(free_mb /); f2=$(free_mb "$ZIPS")
  [ "${f1:-0}" -ge 5000 ] || { echo "★ / の空きが ${f1}MB。中断"; exit 1; }
  [ "${f2:-0}" -ge 5000 ] || { echo "★ zips($ZIPS)の空きが ${f2}MB。中断"; exit 1; }
}
# ★ 09/30: 評価レーンは学習が無い間に並列を増やす(t12_eval の EVAL_PAR_IDLE)。学習レーンは始める前に印($ROOT/.train_pending)を置き、
#   学習が要る GPU(TRAIN_GPU_NEED_MIB、既定 56000)が空くまで待つ(評価レーンが EVAL_PAR まで減らす。最大 20 分)。印は学習レーンの終わりに消す
gpu_for_train() {
  [ "$LANE" = train ] || return 0
  touch "$ROOT/.train_pending"
  command -v nvidia-smi >/dev/null || return 0
  local need=${TRAIN_GPU_NEED_MIB:-56000} fr i
  for i in $(seq 1 120); do
    fr=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    if [ -z "$fr" ] || [ "$fr" -ge "$need" ]; then return 0; fi
    [ "$i" = 1 ] && echo "  GPU の空き ${fr} MiB < ${need} MiB → 評価レーンが並列を減らすのを待つ"
    sleep 10
  done
  echo "★ 20 分待っても GPU が ${need} MiB 空かない(空き ${fr} MiB)→ そのまま始める"
}
envsim() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
                  PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
  # ★ 09/30(点検): EGL の vendor 設定(無いと描画が 274 倍遅い)は s03(box_setup)が / に書くだけで、新しいインスタンスでは
  #   s03 がスタンプで飛ぶ。/ に無ければ自前の json を環境変数で指す(root 不要)
  if [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && [ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]; then
    printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$ROOT/egl_10_nvidia.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES=$ROOT/egl_10_nvidia.json
  fi; }
wait_http() {  # wait_http <url> <logfile> [回数(5 秒ごと)] [サーバの pid]
  for _ in $(seq 1 "${3:-120}"); do
    # ★ 09/30(点検): サーバの生死を先に見る(落ちたのにポートの別サーバが答えて「起動した」扱いになるのを防ぐ)
    [ -n "${4:-}" ] && ! kill -0 "$4" 2>/dev/null && { echo "★ サーバが落ちた"; tail -5 "$2"; return 1; }
    curl -s -o /dev/null "$1" && return 0
    grep -q "Traceback" "$2" 2>/dev/null && { echo "★ サーバ起動失敗"; tail -5 "$2"; return 1; }
    sleep 5
  done; echo "★ サーバ起動タイムアウト"; return 1
}
gpu_hours() { echo "経過: $(( ($(date +%s) - ${CHAIN_T0:-$(date +%s)}) / 60 )) 分"; }
export CHAIN_T0=${CHAIN_T0:-$(date +%s)}
PYBOOT=$(command -v python3)
# ★ 09/30(点検): r2eb(本命 1 エポック)の元(R2_EPOCH_FROM)を固定する。配合・印・アダプタ・HF の途中 ckpt の名前は「r2eb」だけで、
#   元を変えて(または付け忘れて既定の r2main で)流し直すと、別の元の続きを黙って学習・評価していた。最初の元を $P に残して照合する
if has r2eb; then
  _pin=$P/r2eb_from.txt
  if [ -s "$_pin" ]; then
    if [ -n "${R2_EPOCH_FROM:-}" ] && [ "$R2_EPOCH_FROM" != "$(cat "$_pin")" ]; then
      echo "★ r2eb は $(cat "$_pin") の続きとして始めてある(R2_EPOCH_FROM=$R2_EPOCH_FROM と違う)。作り直すなら次を全部片付けてから"
      echo "  (★ 09/30 点検 4 回目: 以前の一覧は zip・tier1・物差しの印と結果が抜けていて、古い r2eb の結果を黙って使い回した)"
      echo "  印: ${_pin} ${ST}/s10_r2eb ${ST}/s20_r2eb_0 ${ST}/s30_r2eb_soup ${ST}/tier1_sub_r2eb_* ${ST}/s60_t12_r2eb_* ${ST}/hfup_adapters_r2eb_s0 ${ST}/hfup_zips_sub_r2eb.zip"
      echo "  成果物: ${P}/adapters/r2eb_s0 ${P}/runs/r2eb_s0 ${P}/resume/r2eb_* ${ZIPS:-$P/zips}/sub_r2eb.zip* ${P}/results/eval_r2eb_* ${P}/results/tier1_sub_r2eb_* ${P}/evalpart/eval_r2eb_* ${ROOT}/.ckpt_tried_r2eb_c*"
      echo "  HF($HF_MODELS): adapters/r2eb_s0(途中 ckpt 込み)と zips/sub_r2eb.zip"
      exit 1
    fi
    export R2_EPOCH_FROM=$(cat "$_pin")
  elif [ -n "${R2_EPOCH_FROM:-}" ]; then
    [ "$LANE" = eval ] || echo "$R2_EPOCH_FROM" > "$_pin"
  else
    echo "★ r2eb には R2_EPOCH_FROM(診断の勝ち筋: r2main / r2no90 / r2nohr / r2mode)が要る(既定は置かない)"; exit 1
  fi
  echo "r2eb の元: $R2_EPOCH_FROM"
fi
fetch() {  # fetch <repo内パス> <展開先ディレクトリ|-> ; tar は抽出後に削除
  local rp=$1 dst=$2 f
  f=$("$PYBOOT" - "$rp" <<EOF
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("$HF_PAYLOAD", sys.argv[1], repo_type="dataset", local_dir="$ROOT/payload"))
EOF
) || return 1
  if [ "$dst" != "-" ]; then
    mkdir -p "$dst"
    tar --zstd -xf "$f" -C "$dst" 2>> "$P/untar_err.log" || return 1
    rm -f "$f"
  fi
  return 0
}
# レッグ soup が消えている(zip正本)場合に zip から復元する
soup_from_zip() {  # soup_from_zip <leg> → 変数 SOUP を設定
  local leg=$1
  SOUP=$ROOT/model_${leg}
  if [ ! -e "$SOUP/config.json" ]; then
    rm -rf "$ROOT/tmp_unzip_$leg"; mkdir -p "$ROOT/tmp_unzip_$leg"
    unzip -qo "$ZIPS/sub_$leg.zip" "model_weights/*" -d "$ROOT/tmp_unzip_$leg"
    SOUP="$ROOT/tmp_unzip_$leg/model_weights/policy"
    cp "$ROOT/tmp_unzip_$leg/model_weights/"*_checkpoint.pt "$SOUP/" 2>/dev/null || true
  fi
}

# ===== s00: 環境調査 =====
say "s00 環境調査"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  df -h; ls "$HOME/dataset" 2>/dev/null | head -30; } > "$P/env_report.txt" 2>&1 || true

# ===== s01: コード + 学習データ(データは $HOME に置き永続) =====
"$PYBOOT" -c "import huggingface_hub" 2>/dev/null || pip -q install huggingface_hub \
  || pip -q install --user huggingface_hub
# ★ 取得は1成果物=1スタンプ。束ねると「kitだけセル1で存在→全部スキップ」の
#   誤判定でLIBERO-plusが欠けたまま進む(セッション1で実際に踏んだ回帰)。
# ★ 09/30(点検): セル 1 で展開した kit があれば、それを正として控えから戻さない。以前は印(s01_kit)が無いと、セル 1 の新しい kit の上に
#   ~/data の古い控えを展開して上書きしていた(古いコード・古いマニフェストで走る)。セル 1 の tar は ~/data の控えにも写して最新にする
if [ -e "$KIT/oft/train_oft_sft.py" ]; then
  [ -f "$ST/s01_kit" ] || stamp s01_kit
  if [ -s "$ROOT/payload/code/kit.tar.zst" ] && ! cmp -s "$ROOT/payload/code/kit.tar.zst" "$P/kit.tar.zst"; then
    cp "$ROOT/payload/code/kit.tar.zst" "$P/kit.tar.zst" && echo "s01 kit の控えをセル 1 の版に更新(~/data)"
  fi
fi
if need s01_kit "$KIT/oft/train_oft_sft.py"; then
  # ★ 永続側(~/data)に kit の控えがあれば、HFに触れずにそこから復元する。
  #   これで「新インスタンス→data-pull→チェーン起動」がトークン無しで通る。
  if [ -f "$P/kit.tar.zst" ]; then
    say "s01 kit復元(~/data の控えから)"; mkdir -p "$KIT"
    tar --zstd -xf "$P/kit.tar.zst" -C "$KIT" && stamp s01_kit
  fi
fi
if need s01_kit "$KIT/oft/train_oft_sft.py"; then
  say "s01 kit取得"; fetch code/kit.tar.zst "$KIT" || exit 1; stamp s01_kit
  cp "$ROOT/payload/code/kit.tar.zst" "$P/kit.tar.zst" 2>/dev/null || true
fi
if need s01_lp "$LP/libero/libero/__init__.py"; then
  say "s01 LIBERO-plus取得"; fetch code/libero_code.tar.zst "$LP" || exit 1; stamp s01_lp
fi
[ -e "$LP/libero/libero/__init__.py" ] || { echo "★ LIBERO-plus が無い(payloadの code/libero_code.tar.zst を確認)"; exit 1; }
if need s01_fin "$FIN/evaluate.sh"; then
  say "s01 公式ハーネス取得"; fetch code/finrepo.tar.zst "$FIN" || exit 1; stamp s01_fin
fi
# ★ 公式ハーネスの罠: register_t3のinit読込はLIBERO側 init_files/libero_t3 を見るが、
#   実体は finrepo/compe/t3/assets/init_files にある(実測: FileNotFoundError→track3が
#   0タスクのまま総合0.000。エラーは「他トラックは継続」で握られ静かに壊れる)。
#   さらに libero_code.tar.zst は Mac の ~/dev/PARC2026_final を指す壊れたsymlinkを
#   運んでくる(Mac側LIBERO-plusの実物がsymlink)ので、symlinkなら除去してから作る。
#   実測: init_files と bddl_files の**両方**が壊れたsymlinkだった(8/29)。
for _sub in init_files bddl_files; do
  T3D="$LP/libero/libero/$_sub/libero_t3"
  [ -L "$T3D" ] && rm -f "$T3D"
  mkdir -p "$T3D"
  ln -sf "$FIN/compe/t3/assets/$_sub/libero_t3/"* "$T3D/" 2>/dev/null || true
done
# ★ 09/30 LIBERO-90 の変種(kit の work/l90x_assets: bddl / init / 物体配置の init)を LIBERO-plus へ写す。
#   box の libero_code には無い(09/29 に Mac で作った)。ベンチ l90b の評価に要る。毎回写して kit の版に揃える
if [ -d "$KIT/work/l90x_assets" ]; then
  for _d in "bddl_files/libero_90x:bddl_files/libero_90x" "init_files/libero_90x:init_files/libero_90x" \
            "init_files_newobj/libero_90x:init_files/libero_newobj/libero_90x"; do
    mkdir -p "$LP/libero/libero/${_d#*:}" && cp -R "$KIT/work/l90x_assets/${_d%%:*}/." "$LP/libero/libero/${_d#*:}/"
  done
  say "s01 LIBERO-90 の変種 → LIBERO-plus($(ls "$LP/libero/libero/bddl_files/libero_90x" | wc -l | tr -d ' ') bddl)"
fi
# ★ 09/30: 以下の旧プール(payload の 8 月の tar)は R2 レッグだけのときは取らない。
#   以前は R2 の r2_fetch_dir が「$DATA に 1 本でもあれば取り直さない」判定で、ここで置いた古い pool_pi05 をそのまま使っていた
if [ "$R2_ONLY" = 1 ]; then say "s01 旧プールの取得は飛ばす(R2 レッグだけ。データは r2_prep_data.sh)"; fi
if [ "$R2_ONLY" != 1 ] && need s01_data "$DATA/dpo_data"; then
  say "s01 学習データ取得(${HOME}側・次回以降は再利用)"
  fetch data/dpo_data.tar.zst "$DATA" || exit 1
  fetch data/pool_pi05.tar.zst "$DATA" || exit 1
  fetch data/pool_t3_scripted.tar.zst "$DATA" || true
  fetch data/pool_dagger.tar.zst "$DATA" || true
  stamp s01_data
fi
if [ "$R2_ONLY" != 1 ] && need s01_d18 "$DATA/pool_dagger"; then
  if fetch data/pool_dagger.tar.zst "$DATA" 2>/dev/null; then
    say "s01 DAggerプール取得"; stamp s01_d18
  else
    echo "(DAggerプール未着 → d18 は自動スキップ)"
  fi
fi
# ★ F41: 接近区間つき反転プール(2026-08-30)。従来プールは課題の後半しか含まず、
#   評価はホーム姿勢から始まるのに全デモが0.75m先の把持済み状態から始まっていた。
if [ "$R2_ONLY" != 1 ] && need s01_f41 "$DATA/pool_t3_f41"; then
  if fetch data/pool_t3_f41.tar.zst "$DATA" 2>/dev/null; then
    say "s01 F41プール取得(接近区間つき)"; stamp s01_f41
  else
    echo "(F41プール未着 → t3f は自動スキップ)"
  fi
fi
if [ "$R2_ONLY" != 1 ] && need s01_rev "$DATA/pool_t3_rev"; then
  if fetch data/pool_t3_rev.tar.zst "$DATA" 2>/dev/null; then
    say "s01 反転プール取得"; stamp s01_rev
  else
    echo "(反転プール未着 → t3/t3m は自動スキップ)"
  fi
fi
guard_disk

# ===== s02: ベースモデル + 提出soup重み =====
if need s02 "$ROOT/oft_model/config.json"; then
  say "s02 ベースモデル取得 ($BASE_REPO)"
  "$PYBOOT" - <<EOF || exit 1
from huggingface_hub import snapshot_download
snapshot_download("$BASE_REPO", local_dir="$ROOT/oft_model")
EOF
  stamp s02
fi
# ★ baseline soup(15GB)は測定完了後にHFから削除した(容量確保)。無くても
#   レッグの学習・評価・zipは回る(hf_cacheはkit同梱)。**取得失敗を致命にしない**。
#   baselineの対応評価/oftsoupのT3評価をやり直すときだけ再アップロードが要る。
if need s02_soup "$ROOT/payload/weights/soup/policy/config.json"; then
  say "s02 soup重み取得(15GB・任意)"
  if "$PYBOOT" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$HF_PAYLOAD", repo_type="dataset", allow_patterns="weights/soup/**",
                  local_dir="$ROOT/payload")
EOF
  then stamp s02_soup
  else echo "(baseline soup は取得できず。baseline評価系のみ不可・レッグは続行)"; fi
fi
guard_disk

# ===== s03: venv($HOME側) + sim + 検証 =====
# ★ マーカーは pins_ok(tokenizersピン復元まで含む新版setupの成果物)。
#   旧 lib_ok のままだと修正済みsetupがスキップされる。
if need s03 "$VENV/pins_v2"; then
  say "s03 セットアップ"
  VENV="$VENV" ROOT="$ROOT" HF_PAYLOAD="$HF_PAYLOAD" bash "$KIT/oft_gpu/box_setup.sh" || exit 1
  touch "$VENV/pins_v2"
  stamp s03
fi
# ★ 09/30(点検): 新しいインスタンスでは /work が空で、s01_lp は assets 抜きの tar から LIBERO-plus を戻す。assets を入れるのは s03
#   (box_setup)だけで、s03 はスタンプ($P)と pins_v2($HOME)が残っていると飛ぶ → 評価が全部 0.1 秒で失敗して空振りし(08/31 に 2 回、
#   手で assets_fix2)、zip 方針が「基準未満」で zip を消していた。毎回 scenes を数え、足りなければ取り直す(両レーンが同時に来ても 1 回)
_assets_ok() { [ "$(ls "$LP/libero/libero/assets/scenes" 2>/dev/null | wc -l)" -ge 263 ]; }
if ! _assets_ok; then
  exec 8>"$ROOT/.assets.lock"; command -v flock >/dev/null && flock 8
  if ! _assets_ok; then
    say "s03b LIBERO アセット取得(scenes $(ls "$LP/libero/libero/assets/scenes" 2>/dev/null | wc -l) < 263)"
    rm -rf "$LP/libero/libero/assets"
    fetch assets/libero_assets.tar.zst "$LP/libero/libero" || { echo "★ アセットの取得失敗"; exit 1; }
  fi
  command -v flock >/dev/null && flock -u 8
  _assets_ok || { echo "★ アセットの scenes が $(ls "$LP/libero/libero/assets/scenes" 2>/dev/null | wc -l)(263 未満)"; exit 1; }
fi
# ★ 09/30(点検 4 回目): Sensor Noise の動きぶれ(noise_1〜10。物差しでは t2 の 2 タスク・l90b の 4 タスク、公式 tier1 にも出る)は
#   ImageMagick(Python の Wand と本体の libMagickWand)が要る。box_setup はどちらも入れておらず(入れていたのは Runpod の準備だけ)、
#   無いと収集器がそのタスクで落ち(rc=1)、t2・l90b が全レッグで印を付けられない = 3 つの判定がどれも出ない。
#   Wand は $HOME の venv に残るが、本体(apt、/ 側)はインスタンスごとに消えるので、インスタンスごとに確かめて入れる(印は /work)。
#   入らなければ評価レーンは動きぶれのタスクだけ抜いて測る(seed はタスクの並びに依らないので、残りのタスクで対応が取れる)
_wand_ok() { "$PY" - <<'PYW' >/dev/null 2>&1
import ctypes, io
import numpy as np
from PIL import Image
from wand.api import library as L
from wand.image import Image as W
L.MagickMotionBlurImage.argtypes = (ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double)
b = io.BytesIO(); Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(b, format="PNG")
with W(blob=b.getvalue()) as w:
    L.MagickMotionBlurImage(w.wand, 20.0, 10.0, 30.0)
    assert len(w.make_blob()) > 0
PYW
}
NO_MOTION_BLUR=${NO_MOTION_BLUR:-0}
if [ ! -f "$ROOT/.wand_ok" ]; then
  exec 7>"$ROOT/.wand.lock"; command -v flock >/dev/null && flock 7
  if [ ! -f "$ROOT/.wand_ok" ] && ! _wand_ok; then
    say "s03c 動きぶれ(Sensor Noise の noise_1〜10)用の ImageMagick を入れる"
    "$PY" -c "import wand" 2>/dev/null || "$PY" -m pip install -q Wand > "$ROOT/wand_pip.log" 2>&1
    if ! _wand_ok; then
      _su=""; [ "$(id -u)" = 0 ] || _su="sudo -n"
      { $_su apt-get update -qq && $_su env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmagickwand-dev; } > "$ROOT/wand_apt.log" 2>&1
    fi
  fi
  command -v flock >/dev/null && flock -u 7
  if [ -f "$ROOT/.wand_ok" ] || _wand_ok; then touch "$ROOT/.wand_ok"; echo "動きぶれ(ImageMagick): 使える"
  else
    NO_MOTION_BLUR=1
    echo "★ 動きぶれ(Sensor Noise の noise_1〜10)に要る ImageMagick を入れられない($ROOT/wand_pip.log・$ROOT/wand_apt.log)"
    echo "  → 物差しから動きぶれのタスクを抜いて測る(t2 40→38・l90b 112→108)。本命の公式 tier1 はそのタスクで落ちるので、それまでに手で入れる"
  fi
fi
export PARC_OFT_MODEL=$ROOT/oft_model
if [ "$LANE" = eval ]; then say "eval レーン: 学習レーンの s15(ベンチ)を待つ"; wait_stamp s15 "$P/bench.txt" 6 || exit 1; fi
VENDOR=$KIT/finals_sub/vendor
guard_disk

# ===== s10: データ整形 =====
if [ -d "$DATA/pool_t3_rev" ] && need s10_t3 "$ROOT/data_t3"; then
  say "s10 T3 反転プール変換(holdout除外込み)"
  "$PY" "$KIT/oft_gpu/rev_to_dpo.py" --src "$DATA/pool_t3_rev" --out "$ROOT/data_t3" \
    --exclude "$KIT/work/evalcfg/t3_holdout_stems.txt" && stamp s10_t3
  "$PY" - <<EOF
import glob, json
import numpy as np
meta = {}
for f in glob.glob("$ROOT/data_t3/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    meta[m["task_id"]] = {"suite": "libero_t3", "category": m["category"]}
json.dump(meta, open("$ROOT/task_meta_t3.json", "w"))
print("task_meta_t3:", len(meta))
EOF
fi
if [ -d "$DATA/pool_t3_f41" ] && need s10_t3f "$ROOT/data_t3f"; then
  say "s10 F41プール変換(holdout除外込み)"
  "$PY" "$KIT/oft_gpu/rev_to_dpo.py" --src "$DATA/pool_t3_f41" --out "$ROOT/data_t3f" \
    --exclude "$KIT/work/evalcfg/t3_holdout_stems.txt" && stamp s10_t3f
  "$PY" - <<EOF
import glob, json
import numpy as np
meta = {}
for f in glob.glob("$ROOT/data_t3f/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    meta[m["task_id"]] = {"suite": "libero_t3", "category": m.get("category", "Track3 Reversal")}
json.dump(meta, open("$ROOT/task_meta_t3f.json", "w"))
print("task_meta_t3f:", len(meta), "タスク /", len(glob.glob("$ROOT/data_t3f/*.npz")), "ファイル")
EOF
fi
[ -d "$ROOT/data_t3f" ] || { echo "(F41データ無し → t3f を外す)"; drop_leg t3f; drop_leg t3fb; }
[ -d "$ROOT/data_t3" ] || { echo "(T3データ無し → t3/t3m/t3b を外す)"; drop_leg t3; drop_leg t3m; drop_leg t3b; }
if { has t3m || has t3b; } && need s10_t3m "$ROOT/data_t3m"; then
  if [ -d "$DATA/pool_t3_v6" ]; then
    say "s10 mix[t3m] 反転+合成"
    mkdir -p "$ROOT/data_t3m"
    for f in "$ROOT/data_t3"/*.npz; do ln -sf "$f" "$ROOT/data_t3m/rev__$(basename "$f")"; done
    find "$DATA/pool_t3_v6" -name "*.npz" | while read -r f; do
      ln -sf "$f" "$ROOT/data_t3m/v6_$(basename "$(dirname "$f")")__$(basename "$f")"; done
    find "$DATA/pool_t3_frypan" -name "*.npz" 2>/dev/null | while read -r f; do
      ln -sf "$f" "$ROOT/data_t3m/fp__$(basename "$f")"; done
    if [ "${T3M_V5:-0}" = 1 ]; then
      find "$DATA/pool_t3_v5" -name "*.npz" | while read -r f; do
        ln -sf "$f" "$ROOT/data_t3m/v5_$(basename "$(dirname "$f")")__$(basename "$f")"; done
    fi
    "$PY" - <<EOF
import glob, json
import numpy as np
meta = {}
for f in glob.glob("$ROOT/data_t3m/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    meta[m["task_id"]] = {"suite": "libero_t3", "category": m.get("category", "Track3 Reversal")}
json.dump(meta, open("$ROOT/task_meta_t3m.json", "w"))
print("task_meta_t3m:", len(meta), "タスク /", len(glob.glob("$ROOT/data_t3m/*.npz")), "ファイル")
EOF
    stamp s10_t3m
  else
    echo "(合成プール無し → t3m/t3b を外す)"; drop_leg t3m; drop_leg t3b
  fi
fi
for leg in t1 t2 f5; do
  if { has "$leg" || has "${leg}b"; } && need "s10_$leg" "$ROOT/data_$leg"; then
    say "s10 mix[$leg]"
    "$PY" "$KIT/oft_gpu/make_mix.py" --leg "$leg" \
      --dpo "$DATA/dpo_data" --pi05 "$DATA/pool_pi05" \
      --tc "$KIT/work/evalcfg/tc.json" \
      --out "$ROOT/data_$leg" --meta-out "$ROOT/task_meta_$leg.json" && stamp "s10_$leg"
  fi
done
# bal: 7 カテゴリ均等配合(pool_pi05/oft/t2boost/lp + lp_lang)。data_bal/ は stride 別グループ
#   (stride10/stride8/human)に分かれ、train_oft_sft が GROUPS.json を見て stride を切り替える。
#   プールは $DATA に置く(pack_payload の対象には未追加。必要なら data-push で持ち込む)。
if { has bal || has balb; } && need s10_bal "$ROOT/data_bal"; then
  say "s10 mix[bal] 7カテゴリ均等 cap=${BAL_CAP:-1500}"
  "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "${BAL_CAP:-1500}" \
    --sources "$DATA/pool_pi05,$DATA/pool_oft,$DATA/pool_t2boost,$DATA/pool_lp" \
    --lang-pool "$DATA/pool_lp_lang" --jerk-cache "$DATA/lp_jerk_cache.json" \
    --tc "$KIT/work/evalcfg/tc.json" \
    --out "$ROOT/data_bal" --meta-out "$ROOT/task_meta_bal.json" \
    2>&1 | tee "$P/mix_bal.txt" && stamp s10_bal
fi
# R2: r2* レッグの配合(oft_gpu/r2_legs.sh)。プールは HF_DATA_USER/parc2026-data から $DATA へ
# ★ 09/30(点検): eval レーンはデータも配合も使わない。以前は eval レーンも r2_fetch_all を呼び、/work/.r2_manifest が無い(学習レーンが
#   まだ書いていない)と配合の印と data_<leg> を消していた = 学習レーンが作っている最中の配合を壊しうる
if echo " $LEGS " | grep -qE " r[23]" && [ "$LANE" != eval ]; then
  r2_fetch_all || { say "★ R2 のデータが用意できていない(上の r2_prep の表示を見ること。事前に bash /work/kit/oft_gpu/r2_prep_data.sh)"; exit 1; }
  for leg in $LEGS; do
    case $leg in r2*|r3*) need "s10_$leg" "$ROOT/data_$leg" && { say "s10 mix[$leg]"; r2_mix "$leg" && stamp "s10_$leg"; };; esac
  done
fi
# baseline soup を bare サーバの期待レイアウト(頭部が model 直下)へ(symlink、容量ゼロ)
if [ ! -e "$ROOT/model_baseline/config.json" ] && [ -d "$ROOT/payload/weights/soup" ]; then
  mkdir -p "$ROOT/model_baseline"
  ln -sf "$ROOT/payload/weights/soup/policy/"* "$ROOT/model_baseline/"
  ln -sf "$ROOT/payload/weights/soup/"*_checkpoint.pt "$ROOT/model_baseline/"
fi

# ===== s15: 20step ベンチでバッチを決める =====
if need s15 "$P/bench.txt"; then
  say "s15 学習ベンチ"
  if [ -z "${BENCH_LEG:-}" ]; then
    for c in f5 t2 t3m t3; do [ -d "$ROOT/data_$c" ] && BENCH_LEG=$c && break; done
  fi
  [ -n "${BENCH_LEG:-}" ] || { echo "★ ベンチに使える mix が無い"; exit 1; }
  echo "ベンチ対象レッグ: $BENCH_LEG"
  for B in 4 2 1; do
    A=$((16 / B))
    echo "--- batch=$B accum=$A ---"
    if PARC_CHUNK_STRIDE=10 PYTHONPATH="$KIT/oft" "$PY" "$KIT/oft/train_oft_sft.py" \
        --model "$ROOT/oft_model" --vendor "$VENDOR" \
        --data "$ROOT/data_$BENCH_LEG" --loader "$KIT/work" \
        --meta "$ROOT/task_meta_$BENCH_LEG.json" \
        --out "$ROOT/runs/bench" --steps 20 --bench 20 --batch "$B" --accum "$A" \
        2>&1 | tee /tmp/bench_$B.log; then
      echo "BATCH=$B ACCUM=$A" > "$P/bench.txt"
      grep -E "秒|sec|step" /tmp/bench_$B.log | tail -3 >> "$P/bench.txt"
      break
    fi
    echo "(batch=$B は失敗 → 半分にする)"
  done
  [ -f "$P/bench.txt" ] || { echo "★ ベンチ全滅"; exit 1; }
  stamp s15
fi
# ★ 09/30(点検): 以前は source <(… | sed 's/ /\n/') で読み、読めないと黙って batch=1(学習量 1/4)になっていた(Mac の bash 3.2 では
#   実際に 1 になる)。数字を直接取り出し、読めなければ止める
BATCH=$(grep -o "^BATCH=[0-9]*" "$P/bench.txt" | head -1 | cut -d= -f2)
ACCUM=$(grep -o "ACCUM=[0-9]*" "$P/bench.txt" | head -1 | cut -d= -f2); ACCUM=${ACCUM:-16}
[ -n "$BATCH" ] && [ "$BATCH" -ge 1 ] 2>/dev/null || { echo "★ $P/bench.txt から batch を読めない: $(head -2 "$P/bench.txt" 2>/dev/null | tr '\n' ' ')"; exit 1; }
echo "採用: batch=$BATCH accum=$ACCUM"

# ===== 評価関数 =====
tier1() {  # tier1 <zip名(拡張子無)> <track>
  local z=$1 tr=$2 tag rc; tag="tier1_${z}_${tr}"
  # ★ スタンプ鍵は_v2(初版は失敗評価もスタンプしてしまう穴があった)
  if need "${tag}_v2" "$RES/$tag.json"; then
    [ -s "$ZIPS/$z.zip" ] || { echo "★ $z.zip が無い。tier1をスキップ"; return 1; }
    # ★ evaluate.sh は zip を /tmp(=/) に約15GB展開する。空きが足りないまま走ると
    #   / を食い潰して評価もログも壊れる(実測)。16GB無ければスタンプせず見送る。
    # evaluate.sh の展開先は /tmp(=/)。zip自体の置き場は別マウントなので両方見る。
    local free16 freez; free16=$(free_mb /); freez=$(free_mb "$ZIPS")
    [ "${free16:-0}" -ge 16000 ] || { echo "★ /の空き${free16}MB<16GB。tier1 $tag を見送り(次回再実行)"; return 1; }
    [ "${freez:-0}" -ge 2000 ] || { echo "★ zipsの空き${freez}MB<2GB。tier1 $tag を見送り"; return 1; }
    say "s50 公式評価 $z / $tr"
    envsim
    # ★ tier1はzip検証+動作確認が目的(勝敗判定はtier2の対応評価)。既定20ep/タスクは
    #   過剰で1track約1hかかる(実測)→5epに削減。TIER1_EPSで変更可。
    # ★ 公式evaluate.shは「--track track1 track2 track3」をハードコードしTRACK環境変数を
    #   読まない(実測: 3トラック二重実行)。追加引数は後置され argparse は後勝ちなので
    #   --track を渡して1トラックに絞る。tail は score行がタスク一覧の前に出るため40行。
    (cd "$FIN" && SERVER_PORT=8000 PATH="$VENV/bin:$PATH" \
      bash evaluate.sh "$ZIPS/$z.zip" --n-episodes "${TIER1_EPS:-5}" --track "$tr" 2>&1 | tee "$P/$tag.log" | tail -40)
    rc=$?
    J=$(grep -oE "/[^ ]*result[^ ]*\.json" "$P/$tag.log" | tail -1)
    # ★ evaluate.sh は**タスクが1つも生成できなくても rc=0 を返す**(2026-08-31実測)。
    #   LIBERO-plus の assets ツリーが消えていた時、error:1.0 / n_tasks:0 /
    #   elapsed 0.014秒 の json を吐いて「成功」扱いになり、スコア 0.000 が
    #   スタンプされて再実行不能になった。rc と json の存在だけでは足りない。
    #   **評価されたタスク数が正の値であること**を成功条件に加える。
    NT=0
    [ -n "$J" ] && [ -s "$J" ] && NT=$("$PY" - "$J" <<'PYEOF' 2>/dev/null || echo 0
import json,sys
d=json.load(open(sys.argv[1]))
def dig(x):
    # ★ 公式の結果は {"tracks":[{"overall_metrics":{"n_tasks":N},...}]} と
    #   **リストの内側**に入る(pipeline/pipeline.py:35-47, scorer.py:105)。
    #   dict にしか再帰しない版は正常な結果でも 0 を返し、tier1 が常に失敗扱いになる
    #   ＝毎回再実行してGPUを焼き、結果が1件も残らない(独立監査で判明)。
    if isinstance(x,dict):
        for k in ("n_tasks","num_tasks","task_num"):
            v=x.get(k)
            if isinstance(v,(int,float)) and v==int(v): return int(v)
        if isinstance(x.get("tasks"),(list,dict)): return len(x["tasks"])
        for v in x.values():
            n=dig(v)
            if n: return n
    elif isinstance(x,(list,tuple)):
        for v in x:
            n=dig(v)
            if n: return n
    return 0
print(dig(d))
PYEOF
)
    if [ "$rc" -eq 0 ] && [ -n "$J" ] && [ -s "$J" ] && [ "${NT:-0}" -gt 0 ]; then
      cp "$J" "$RES/$tag.json"; stamp "${tag}_v2"
    else
      echo "★ tier1 $tag 失敗(rc=$rc n_tasks=${NT:-0})。スタンプせず次回再実行"
      cp "$P/$tag.log" "$RES/${tag}.failed.log" 2>/dev/null || true
      [ -n "$J" ] && [ "${NT:-0}" -eq 0 ] && \
        echo "  ★ n_tasks=0 → 環境側の欠損を疑え(LIBERO-plus assets が消えていないか)"
    fi
    gpu_hours
  fi
}
t3_eval() {  # t3_eval <モデルdir|TEMPLATE> <名前>
  # ★ local の引数は実行前に一括展開されるので、同一文内で $name を参照すると
  #   set -u で unbound になる(実測)。代入を分ける。
  local model=$1 name=$2 srv
  srv=$ROOT/srv_$name
  if need "s60_t3_$name" "$RES/t3_${name}_holdout.json"; then
    say "s60 T3 対応評価: $name"
    rm -rf "$srv"; mkdir -p "$srv/model_weights"
    cp "$KIT/finals_sub/policy_server.py" "$srv/"; ln -s "$KIT/finals_sub/vendor" "$srv/vendor"
    if [ "$model" = "TEMPLATE" ]; then
      ln -s "$ROOT/payload/weights/soup/policy" "$srv/model_weights/policy"
      ln -s "$ROOT/payload/weights/soup/"*_checkpoint.pt "$srv/model_weights/" 2>/dev/null || true
    else
      mkdir -p "$srv/model_weights/policy"
      for f in "$model"/*; do case $f in *_checkpoint.pt) ln -s "$f" "$srv/model_weights/";;
                                       *) ln -s "$f" "$srv/model_weights/policy/";; esac; done
    fi
    # ★ hf_cache(148KB)は kit 同梱が正。payload(15GB)が無くても動くようにする
    HFC=$ROOT/payload/weights/soup/hf_cache
    [ -d "$HFC" ] || HFC=$KIT/finals_sub/model_weights/hf_cache
    ln -s "$HFC" "$srv/model_weights/hf_cache"
    envsim
    "$PY" "$srv/policy_server.py" --port 8200 > "$P/srv_$name.log" 2>&1 &
    local SRV=$!
    wait_http http://127.0.0.1:8200/ "$P/srv_$name.log" 240 || { kill $SRV; return 1; }
    # ★ PARC_FIN 必須: eval_t3_policy は compe.t3(接触ガード)を本選リポから import する。
    #   未指定だとMacのパスを探して ModuleNotFoundError で空振りする(box実測)。
    # tail は「★ 成功 n/N」を含む要約全体が入る12行(3行だと成功行が切れて誤読を誘発した)
    PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout" \
      --server-url http://127.0.0.1:8200 --limit 50 --episodes 2 \
      --out "$RES/t3_${name}_holdout.json" 2>&1 | tail -12
    # ★ holdout_v2 = タスクは同一で**指示だけ**公式スタイル(空間参照つき)にしたもの。
    #   学習データの指示と揃うのでこちらが本命。旧セットとの差が「指示の効き」になる。
    [ -d "$KIT/work/t3_holdout_v2" ] && \
      PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" --bddl-dir "$KIT/work/t3_holdout_v2" \
        --server-url http://127.0.0.1:8200 --limit 50 --episodes 2 \
        --out "$RES/t3_${name}_holdout_v2.json" 2>&1 | tail -12
    # ★★ 公式4タスクは **公式の .pruned_init を注入して**測る。省くと BDDL から
    #   サンプルした初期状態になり、alphabet_soup は方策と無関係に必ず0になる
    #   (EEが1m以上近づいていないのに obj_moved が別モデルでも同値 0.8387 ＝落下。
    #   red_mug も obj_lift_max が8ロールアウトで一致＝マグがプレートから滑落)。
    #   **4タスク中2つで初期状態が壊れていた**。init は各50件あるので episodes も上げる
    #   (4ep=16本では分解能0.0625。真の成功率3%なら0成功になる確率が半分以上)。
    #   ★holdout 側は**触らない**。物差しを変えると過去の全T3測定と比較できなくなる。
    PARC_FIN="$FIN" "$PY" "$KIT/work/eval_t3_policy.py" \
      --bddl-dir "$FIN/compe/t3/assets/bddl_files/libero_t3" \
      --init-dir "$FIN/compe/t3/assets/init_files/libero_t3" \
      --server-url http://127.0.0.1:8200 --limit 0 --episodes "${T3_OFFICIAL_EPS:-25}" \
      --out "$RES/t3_${name}_official.json" 2>&1 | tail -12
    kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
    # ★ 評価が空振りしても止まらずスタンプしてしまう穴があった(実測: 2分で完走扱い)。
    #   成果物2つの実在を条件にする。失敗時はサーバログ末尾を出して次回再実行。
    if [ -s "$RES/t3_${name}_holdout.json" ] && [ -s "$RES/t3_${name}_official.json" ]; then
      stamp "s60_t3_$name"
    else
      echo "★ s60 t3_$name: 結果jsonが無い。スタンプせず次回再実行"
      tail -15 "$P/srv_$name.log" 2>/dev/null || true
    fi
    persist; gpu_hours
  fi
}
# ★ EVAL_EPS でタスクあたりのエピソード数を上げられる(既定4)。80本では2エピソード差が
#   2.4ptに化けて判定不能になる(x52 vs f5 のt1がp=0.18)。決着させたい比較だけ 20 にする。
#   ★再測時は対象ディレクトリを空にすること(既存npzは「既にあり」でスキップされる)。
t12_shard() {  # t12_shard <port> <taskfile> <印>: t12_eval の中から呼ぶ(EOUT・model・name は呼び出し側の local)
  # ★ 09/30: PARC_TASKS_LENIENT=1 = 物差しに解決できないタスク(bddl / init が無い)があっても評価器ごと止めず、そのタスクだけ抜く
  #   (t2b の物体配置の移動型 1 タスクで評価器が止まり、補助の物差しが 1 本も測れなかった。欠けは下の本数の ★ で分かる)
  # ★ 09/30: PARC_T1_TASKS_CSV は収集器ごとに別のファイル(並列で既定の CSV を書き合うと、別の収集器のタスクで登録される)
  env PARC_POLICY_URL="http://127.0.0.1:$1" PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
    PARC_TC="${T12_TC:-$KIT/work/evalcfg/tc.json}" PARC_TASKS="$2" \
    PARC_OUT="$EOUT" PARC_MODEL_PATH="$model" PARC_T1_TASKS_CSV="$ROOT/t1csv_${name}_$3.csv" ${T12_COLLECT_ENV:-} \
    "$PY" "$KIT/work/collect_dpo.py" "${T12_EPS:-${EVAL_EPS:-4}}" "$(grep -c . "$2")" >> "$P/eval_$name.log.$3" 2>&1
}
# ★ 10/02 プローブ(ユーザーの指示): 焼いたモデルの内部表現(行動の位置の平均、最終層と中間層)から
#   指示された物の位置が線形に読めるか。データは学習から外した 10 変種で作った pool_lang_probe(マニフェストの任意プール)。
#   先行指標として数分で見る。判定は lsw / lpos / t2 の実際の行動で(内部の指標だけ動いて行動が動かない前例がある: 予選の DPO)
probe_eval() {  # probe_eval <モデルdir> <名前>
  local model=$1 name=$2 pd
  pd=${R2_DATA:-$P/pools_r2_$(r2_mid 2>/dev/null)}/pool_lang_probe
  if need "s60_probe_$name" "$RES/probe_$name.txt"; then
    [ -d "$pd" ] || { echo "★ $pd が無い → $name のプローブは飛ばす(マニフェストに pool_lang_probe があるか)"; return 0; }
    say "s60 プローブ: $name"
    if PYTHONPATH="$KIT/oft:$KIT/work" "$PY" "$KIT/work/lang_swap/probe.py" --model "$model" --vendor "$VENDOR" --pool "$pd" \
         --out "$RES/probe_$name.npz" --batch 8 > "$RES/probe_$name.txt" 2>&1; then
      stamp "s60_probe_$name"
    else
      echo "★ $name のプローブ失敗"; tail -5 "$RES/probe_$name.txt"
    fi
    grep -E "^A\)|^   (orig|lswap|posX|posY)|^C\)" "$RES/probe_$name.txt" | head -12
    persist
  fi
}
t12_eval() {  # t12_eval <モデルdir> <名前> <taskfile> <ntasks> [ABenv...]
  local model=$1 name=$2 tf=$3 nt=$4; shift 4
  # ★ 10/02 言葉と物のテスト: 物差しのファイル名で収集器の環境を決める(seed は Mac の R1 の結果と同じ 1210)
  local T12_COLLECT_ENV=""
  case $tf in
    lang_swap_tasks.txt) T12_COLLECT_ENV="PARC_SEED0=1210 PARC_INSTR_MAP=$KIT/work/evalcfg/lang_instr_map.json";;
    lang_pos_tasks.txt)  T12_COLLECT_ENV="PARC_SEED0=1210 PARC_POS_SWAP=$KIT/work/evalcfg/lang_pos_map.json";;
  esac
  if need "s60_t12_$name" "$RES/eval_$name/DONE"; then
    say "s60 T1/T2 対応評価: $name ($tf)"
    envsim
    local tfp="$KIT/work/evalcfg/$tf"
    # ★ 09/30(点検 4 回目): ImageMagick を入れられなかったインスタンスでは動きぶれのタスクを抜いて測る(上の s03c)
    if [ "${NO_MOTION_BLUR:-0}" = 1 ] && grep -qE '_noise_([1-9]|10)$' "$tfp"; then
      mkdir -p "$ROOT/evalcfg_nomb"; grep -vE '_noise_([1-9]|10)$' "$tfp" > "$ROOT/evalcfg_nomb/$tf"
      echo "★ $name: 動きぶれのタスク $(grep -cE '_noise_([1-9]|10)$' "$tfp") 個を抜いて測る(ImageMagick が無い)"
      tfp=$ROOT/evalcfg_nomb/$tf; nt=$(grep -c . "$tfp")
    fi
    # ★ 09/30(点検): ポート 8100 に既にサーバがいると(別レーンの評価・Ctrl-C で残ったサーバ)、新しいサーバが bind に失敗しても
    #   curl は通り、別のモデルを測って $name の印を付けていた。使われていたら測らない(印を付けないので次の起動で測る)
    # ★ 09/30(ユーザーの指示): 物差しを par 本に分けて並列に測る。サーバは状態(チャンク)を
    #   持つので収集器 1 本にサーバ 1 本(ポート 8100+k、1 本 約 15GB)。seed と初期状態はタスクごとに決まる(seed = 200 + ep、
    #   init[ep])ので、分け方によらず対応は崩れない。本数は、学習が走っている・学習レーンが印($ROOT/.train_pending)を置いている間は
    #   EVAL_PAR(既定 2)、学習が無い間(起動し直しのデータ取得中・最初の組の学習の後)は EVAL_PAR_IDLE(既定 4)。どちらも GPU の
    #   空きで頭打ち。途中で学習レーンが印を置いたら EVAL_PAR を超える分を止めて GPU を空け、止めた分は最後の見直し(1 本)で測る。
    local par=${EVAL_PAR:-2} k fr fit
    [ ! -e "$ROOT/.train_pending" ] && ! pgrep -f "oft/train_oft_sft.py" >/dev/null && par=${EVAL_PAR_IDLE:-4}
    fr=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    if [ -n "$fr" ]; then
      fit=$(( (fr - ${EVAL_GPU_KEEP_MIB:-9000}) / ${EVAL_SERVER_MIB:-16500} )); [ "$fit" -lt 1 ] && fit=1; [ "$par" -gt "$fit" ] && par=$fit
    fi
    [ "$par" -gt "$nt" ] && par=$nt; [ "$par" -lt 1 ] && par=1
    # ★ 09/30(点検): ポートに既にサーバがいると(別レーンの評価・Ctrl-C で残ったサーバ)、新しいサーバが bind に失敗しても
    #   curl は通り、別のモデルを測って $name の印を付けていた。使われていたら測らない(印を付けないので次の起動で測る)
    for k in $(seq 0 $((par - 1))); do
      if curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$((8100 + k))/"; then
        echo "★ port $((8100 + k)) に別のサーバがいる(もう 1 本の eval レーンか前回の残り: $(pgrep -af oft_server_ab | head -2 | tr '\n' ' '))→ $name は測らない"
        return 1
      fi
    done
    # ★ 09/30: 途中結果は ~/data に書く(box は起動から 12 時間で必ず止まる。/work だと途中の物差しを失っていた。
    #   deadline_guard.sh が止まる前に push し、次の起動では collect_dpo がタスク単位で「既にあり」を飛ばして続きから測る)
    local EOUT=$P/evalpart/eval_$name SH=$ROOT/evalshard; mkdir -p "$P/evalpart" "$SH"
    rm -f "$SH/${name}_"*.txt "$P/eval_$name.log."*
    awk -v n="$par" -v d="$SH/${name}_" 'NF { print > (d (c++ % n) ".txt") }' "$tfp"
    echo "  $name: $nt タスクを $par 本に分けて測る(GPU の空き ${fr:-?} MiB)"
    local SRVS=() CPIDS=() cut=() rc12=0 r
    for k in $(seq 0 $((par - 1))); do
      env "$@" PARC_OFT_MODEL="$model" PYTHONPATH="$VENDOR:$KIT/oft" \
        "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port "$((8100 + k))" > "$P/srv12_${name}_$k.log" 2>&1 &
      SRVS[$k]=$!
    done
    for k in $(seq 0 $((par - 1))); do
      wait_http "http://127.0.0.1:$((8100 + k))/" "$P/srv12_${name}_$k.log" 240 "${SRVS[$k]}" || { kill "${SRVS[@]}" 2>/dev/null; return 1; }
    done
    for k in $(seq 0 $((par - 1))); do t12_shard "$((8100 + k))" "$SH/${name}_$k.txt" "$k" & CPIDS[$k]=$!; done
    local allow=${EVAL_PAR:-2} alive
    while :; do
      alive=0; for k in "${!CPIDS[@]}"; do kill -0 "${CPIDS[$k]}" 2>/dev/null && alive=1; done
      [ "$alive" = 0 ] && break
      if [ "$par" -gt "$allow" ] && [ -e "$ROOT/.train_pending" ]; then
        echo "  学習を始めるので $name の並列を $par → $allow 本に減らす(止めた分は最後の見直しで測る)"
        for k in $(seq "$allow" $((par - 1))); do pkill -P "${CPIDS[$k]}" 2>/dev/null; kill "${SRVS[$k]}" 2>/dev/null; cut[$k]=1; done
        par=$allow
      fi
      sleep 10
    done
    for k in "${!CPIDS[@]}"; do wait "${CPIDS[$k]}"; r=$?; [ -z "${cut[$k]:-}" ] && [ "$r" -ne 0 ] && rc12=$r; done
    kill "${SRVS[@]}" 2>/dev/null; wait "${SRVS[@]}" 2>/dev/null
    for k in "${!CPIDS[@]}"; do tail -2 "$P/eval_$name.log.$k" 2>/dev/null | sed "s/^/  [$k] /"; done
    # 止めた分・落ちた分・欠けたタスク(LIBERO の配置の乱数の失敗 RandomizationError などその場限りのもの)があれば、1 本で全タスクを
    #   1 回だけなめて埋める(済みのタスクは「既にあり」で飛ばす。解けないタスクが残る物差しでは毎回 2〜3 分かかるだけ)
    local n_npz; n_npz=$(ls "$EOUT"/*.npz 2>/dev/null | wc -l | tr -d ' ')
    if [ "${#cut[@]}" -gt 0 ] || [ "$rc12" -ne 0 ] || [ "$n_npz" -lt "$nt" ]; then
      echo "  $name: 見直し(1 本で全タスク、済みは飛ばす)"
      env "$@" PARC_OFT_MODEL="$model" PYTHONPATH="$VENDOR:$KIT/oft" \
        "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port 8100 > "$P/srv12_${name}_sweep.log" 2>&1 &
      local SRV=$!
      if wait_http http://127.0.0.1:8100/ "$P/srv12_${name}_sweep.log" 240 "$SRV"; then
        t12_shard 8100 "$tfp" sweep; rc12=$?; tail -2 "$P/eval_$name.log.sweep" | sed "s/^/  [見直し] /"
      else rc12=1; fi
      kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
    fi
    cat "$P/eval_$name.log."* >> "$P/eval_$name.log" 2>/dev/null; rm -f "$P/eval_$name.log."*
    # ★ t3_eval と同じ穴: 収集が空振りしてもDONEを作ってスタンプしていた。
    #   rc=0 かつ npz が1つ以上あるときだけ完了扱い。
    if [ "$rc12" -eq 0 ] && ls "$EOUT"/*.npz >/dev/null 2>&1; then
      # ★ 09/30(点検): 一部のタスクだけ失敗(環境失敗・未登録・指示文なし)しても rc=0 で印が付く。欠けは数えて目立たせる
      local n_ep; n_ep=$("$PY" -c "import sys,json,glob,numpy as np; print(sum(len(json.loads(str(np.load(f,allow_pickle=True)['meta'])).get('episodes',[])) for f in glob.glob(sys.argv[1]+'/*.npz')))" "$EOUT" 2>/dev/null || echo "?")
      local n_want=$(( nt * ${T12_EPS:-${EVAL_EPS:-4}} ))
      [ "$n_ep" = "$n_want" ] || echo "★ s60 t12_$name: エピソード $n_ep / 期待 $n_want(欠けたタスクは $P/eval_$name.log の「環境失敗/未登録/除外」を見る)"
      touch "$EOUT/DONE"
      cp -r "$EOUT" "$RES/" 2>/dev/null || true
      stamp "s60_t12_$name"
    else
      echo "★ s60 t12_$name: 空振り(rc=$rc12)。スタンプせず次回再実行"
      tail -8 "$P/eval_$name.log" "$P/srv12_${name}_0.log" 2>/dev/null || true
    fi
    persist; gpu_hours
  fi
}

# ===== s65: 途中 ckpt の軽量評価(09/25 ユーザーの指示) =====
#   eval レーンがレッグの完成を待つ間に、HF に上がった途中 ckpt を落として base に焼き、物差しを測る(zip/公式なし、t2 で ≈1h+マージ)。
#   対象は CKPT_EVAL_LEGS、step は CKPT_EVAL_EVERY(既定 9000、10/01 まで 18000)の倍数。36000 は本評価されるので除外。
#   物差しはレッグごとに CKPT_EVAL_RULERS_<leg>(t2 / t1r / l90b、空白区切り。既定 t2)。
#   ★ 09/30 r2main の途中 ckpt は l90b で測る(ユーザーの指示): LIBERO-90 を約 18k サンプル見た 18k と
#     約 36k サンプルの 36k の差で、l90b の伸びが量で頭打ちか・まだ伸びているかを見る(学習を足さずに曲線の点が 1 つ増える)
# ★ 10/01(ユーザーの指示): 最初の組の全レッグの途中 ckpt(9k ごと)を
#   t2・t1r・l90b で測る。学習量に対する曲線(どこで伸び・どこで T1 が崩れるか)が本命の長さと配合の材料になる
# ★ 10/05: r2t1c/r2t2c/r2dpo を足す(10/04 は一覧に無く、評価レーンが「s20 待ち」のまま途中 ckpt を測らなかった)
CKPT_EVAL_LEGS=${CKPT_EVAL_LEGS:-r2lang r2laux r2lcon r2longb r2main r2no90 r2nohr r2no90nohr r2ris r2fromr1 r2r1mix r2pionly r2uni r2t2 r2t1 r2mode r2eb r2t1eb r2t2eb r2t1c r2t2c r2dpo r2tsft}
CKPT_EVAL_RULERS_DEFAULT=${CKPT_EVAL_RULERS_DEFAULT:-t2 t1r l90b}
CKPT_EVAL_RULERS_r2main=${CKPT_EVAL_RULERS_r2main:-l90b t1r t2}
CKPT_EVAL_RULERS_r2t1eb=${CKPT_EVAL_RULERS_r2t1eb:-t1r}   # ★ 09/30 特化の本命は自分のトラックの物差しで曲線を追う
CKPT_EVAL_RULERS_r2t2eb=${CKPT_EVAL_RULERS_r2t2eb:-t2}
# ★ 10/02 言葉と物の手本のレッグは、指示の差し替え(lsw)と置き場所の入れ替え(lpos)のテストを先に(短い)、それから t2
CKPT_EVAL_RULERS_r2lang=${CKPT_EVAL_RULERS_r2lang:-probe lsw lpos t2}
CKPT_EVAL_RULERS_r2laux=${CKPT_EVAL_RULERS_r2laux:-probe lsw lpos t2}
CKPT_EVAL_RULERS_r2lcon=${CKPT_EVAL_RULERS_r2lcon:-probe lsw lpos t2}
# ★ 10/04 トラック別の濃い配合は自分のトラックの物差しで曲線を追う。DPO は R1 から短いので両方
CKPT_EVAL_RULERS_r2t1c=${CKPT_EVAL_RULERS_r2t1c:-t1r}
CKPT_EVAL_RULERS_r2t2c=${CKPT_EVAL_RULERS_r2t2c:-t2}
CKPT_EVAL_RULERS_r2dpo=${CKPT_EVAL_RULERS_r2dpo:-t2 t1r}
CKPT_EVAL_RULERS_r2tsft=${CKPT_EVAL_RULERS_r2tsft:-t2 t1r}
l90b_ready() { [ -s "$KIT/work/evalcfg/l90b_tasks.txt" ] && [ -d "$LP/libero/libero/bddl_files/libero_90x" ]; }
# ★ 10/01 レッグごとの出発点(ユーザーの指示)。r2fromr1 = R1 の T1/T2 提出
#   (公開ベース + f5rep ckpt_27000 を焼き込んだ重み)の上に新しい LoRA。学習・途中 ckpt の焼き・soup の全部でこの出発点を使う
# ★ 10/07 r2tsel(10/06 手で起動)・r2tsel2・r2tmargin も R1 から(評価キューの ckpt:r2tsel:<step> を R1 の上に焼くため r2tsel も)
# ★ 10/20 r3t3(R3 の T3)は R2 の T3 最終(R1 → r2t3f 63k → r2t3ft 9k の 2 段焼き = $ROOT/model_t3r2、t3r2base_prepare)の上に新しい LoRA
leg_base() { case $1 in r3t3|r3t3g) echo "$ROOT/model_t3r2";; r2fromr1|r2lang|r2laux|r2lcon|r2dpo|r2tsft|r2tsel|r2tsel2|r2tmargin|r2t3f|r2t1sel) echo "$ROOT/model_r1base";; *) echo "$ROOT/oft_model";; esac; }
# ★ 10/02 R1 から始めるレッグ(r2fromr1 + 言葉と物の手本の r2lang / r2laux)
from_r1() { case $1 in r2fromr1|r2lang|r2laux|r2lcon|r2dpo|r2tsft|r2tsel|r2tsel2|r2tmargin|r2t3f|r2t1sel) return 0;; *) return 1;; esac; }
r1base_prepare() {  # $ROOT/model_r1base を作る(既にあれば何もしない)。両レーンから呼ばれるので錠で直列
  # ★ 10/06 済みの判定は config.json でなく焼き終わりの印 .complete(config.json は焼きの途中で先に書かれる。
  #   評価レーンが学習レーンの焼きの最中に「済み」と読んでサーバが processor 無しで落ち、R1 の t2 が .failed に回った)
  [ -f "$ROOT/model_r1base/.complete" ] && return 0
  (
    command -v flock >/dev/null && { flock -w 3600 7 || exit 1; }
    [ -f "$ROOT/model_r1base/.complete" ] && exit 0
    say "R1 の重みを焼く(公開ベース + f5rep ckpt_27000)→ $ROOT/model_r1base"
    D=$ROOT/r1_adapter; rm -rf "$D" "$ROOT/model_r1base"; mkdir -p "$D"
    HF_TOKEN="${HF_TOKEN:-}" "${PYBOOT:-python3}" - "$D" <<'PYR' || { echo "★ f5rep ckpt_27000 の取得失敗"; exit 1; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download('katsukiono/parc2026-box', repo_type='dataset', token=os.environ.get('HF_TOKEN') or None,
                  allow_patterns=['runs/f5rep/ckpt_27000/*'], local_dir=sys.argv[1])
PYR
    # HF の runs/ では頭部のファイル名の "--" が "__" に置き換わっている(soup_from_adapters は "--" を探す。10/01 box で落ちた)
    for _f in "$D"/runs/f5rep/ckpt_27000/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
    guard_disk; wait_ram 20
    "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" --a "$D/runs/f5rep/ckpt_27000" --b "$D/runs/f5rep/ckpt_27000" \
      --vendor "$VENDOR" --out "$ROOT/model_r1base" || { rm -rf "$ROOT/model_r1base"; echo "★ R1 の重みの焼きに失敗"; exit 1; }
    rm -rf "$D"; touch "$ROOT/model_r1base/.complete"; echo "  R1 の重み: $ROOT/model_r1base"
  ) 7>"$ROOT/.r1base.lock"
}
t3r2base_prepare() {  # ★ 10/20 $ROOT/model_t3r2 = R2 の T3 最終(提出 1054 と同じ作り方: R1 + r2t3f 63k を焼き、その上に r2t3ft 9k を焼く。焼きはビット再現しない)
  #   アダプタは katsukiono/parc2026-box の adapters/r2t3f_s0/ckpt_63000・adapters/r2t3ft_s0/ckpt_9000(AdamW の optimizer.pt は取らない)。錠で直列
  [ -f "$ROOT/model_t3r2/.complete" ] && return 0
  r1base_prepare || return 1
  (
    command -v flock >/dev/null && { flock -w 7200 8 || exit 1; }
    [ -f "$ROOT/model_t3r2/.complete" ] && exit 0
    say "R2 の T3 最終を焼く(R1 + r2t3f 63k → + r2t3ft 9k)→ $ROOT/model_t3r2"
    D=$ROOT/t3r2_adapters; rm -rf "$D" "$ROOT/model_t3_63k" "$ROOT/model_t3r2"; mkdir -p "$D"
    HF_TOKEN="${HF_TOKEN:-}" "${PYBOOT:-python3}" - "$D" <<'PYR' || { echo "★ r2t3f 63k / r2t3ft 9k のアダプタの取得失敗"; exit 1; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download('katsukiono/parc2026-box', repo_type='dataset', token=os.environ.get('HF_TOKEN') or None,
                  allow_patterns=['adapters/r2t3f_s0/ckpt_63000/*', 'adapters/r2t3ft_s0/ckpt_9000/*'], ignore_patterns=['*optimizer.pt'], local_dir=sys.argv[1])
PYR
    A1=$D/adapters/r2t3f_s0/ckpt_63000; A2=$D/adapters/r2t3ft_s0/ckpt_9000
    for _f in "$A1"/*__*_checkpoint.pt "$A2"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
    { [ -s "$A1/adapter_model.safetensors" ] && [ -s "$A2/adapter_model.safetensors" ]; } || { echo "★ r2t3f 63k / r2t3ft 9k のアダプタが欠けている"; exit 1; }
    guard_disk; wait_ram 20
    "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/model_r1base" --a "$A1" --b "$A1" --vendor "$VENDOR" --out "$ROOT/model_t3_63k" \
      || { rm -rf "$ROOT/model_t3_63k"; echo "★ 1 段目(R1 + r2t3f 63k)の焼きに失敗"; exit 1; }
    guard_disk; wait_ram 20
    "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/model_t3_63k" --a "$A2" --b "$A2" --vendor "$VENDOR" --out "$ROOT/model_t3r2" \
      || { rm -rf "$ROOT/model_t3_63k" "$ROOT/model_t3r2"; echo "★ 2 段目(+ r2t3ft 9k)の焼きに失敗"; exit 1; }
    rm -rf "$D" "$ROOT/model_t3_63k"; touch "$ROOT/model_t3r2/.complete"; echo "  R2 の T3 最終: $ROOT/model_t3r2"
  ) 8>"$ROOT/.t3r2base.lock"
}
# ★ 10/20 レッグの出発点を用意する(R1 から = model_r1base、r3t3 = model_t3r2)。焼きの前に呼ぶ所は全部これ(以前は from_r1 && r1base_prepare)
leg_base_prepare() {
  from_r1 "$1" && { r1base_prepare || return 1; }
  case $1 in r3t3|r3t3g) t3r2base_prepare || return 1;; esac
  return 0
}
# 同じ学習の 2 つの ckpt の重み平均を焼く: bake_swa <leg> <seed> <step1> <step2> <出力dir>
bake_swa() {
  local leg=$1 s=$2 a1=$3 a2=$4 out=$5 CKD=$ROOT/ckpt_tmp_$1_swa
  leg_base_prepare "$leg" || return 1
  rm -rf "$CKD" "$out"; mkdir -p "$CKD"
  "${PYBOOT:-python3}" - "$leg" "$s" "$a1" "$a2" "$CKD" <<'PYD' || { echo "★ ${leg} の ckpt の取得失敗"; rm -rf "$CKD"; return 1; }
import os, sys
from huggingface_hub import snapshot_download
leg, s, a1, a2, dst = sys.argv[1:6]
# ★ 10/02 最終 step は ckpt_<step> でなくルートにある(r2r1mix の 27000、r2fromr1 の 18000 で「HF に無い」と落ちていた)
#   → ルートのアダプタも取り、trainer_state.json の step が一致すれば ckpt_<step> として置く
root = [f"adapters/{leg}_s{s}/{f}" for f in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json",
        "action_head--150000_checkpoint.pt", "proprio_projector--150000_checkpoint.pt")]
snapshot_download(os.environ['HF_MODELS'], repo_type='dataset', token=os.environ['HF_MODELS_TOKEN'],
                  allow_patterns=[f"adapters/{leg}_s{s}/ckpt_{a1}/*", f"adapters/{leg}_s{s}/ckpt_{a2}/*"] + root, local_dir=dst)
import json, shutil
d = os.path.join(dst, "adapters", f"{leg}_s{s}")
ts = os.path.join(d, "trainer_state.json")
fin = json.load(open(ts)).get("step") if os.path.exists(ts) else None
for a in (a1, a2):
    ck = os.path.join(d, f"ckpt_{a}")
    if not os.path.exists(os.path.join(ck, "adapter_model.safetensors")) and fin is not None and int(a) == int(fin):
        os.makedirs(ck, exist_ok=True)
        for f in root:
            src = os.path.join(dst, f)
            if os.path.exists(src) and not f.endswith("trainer_state.json"):
                shutil.copy2(src, os.path.join(ck, os.path.basename(f)))
        print(f"  ckpt_{a} = 最終(ルートのアダプタ、trainer_state の step {fin})")
PYD
  local A1=$CKD/adapters/${leg}_s${s}/ckpt_${a1} A2=$CKD/adapters/${leg}_s${s}/ckpt_${a2}
  [ -f "$A1/adapter_model.safetensors" ] && [ -f "$A2/adapter_model.safetensors" ] || { echo "★ ${leg} の ckpt_${a1}/${a2} が HF に無い"; rm -rf "$CKD"; return 1; }
  guard_disk; wait_ram 20
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$(leg_base "$leg")" --a "$A1" --b "$A2" --vendor "$VENDOR" --out "$out" \
    || { rm -rf "$CKD" "$out"; echo "★ ${leg} の重み平均の焼きに失敗"; return 1; }
  rm -rf "$CKD"
}
# 途中 ckpt を HF から取って出発点に焼く: bake_ckpt <leg> <seed> <step> <出力dir>
bake_ckpt() {
  local leg=$1 s=$2 step=$3 out=$4 CKD=$ROOT/ckpt_tmp_$1_c$3
  leg_base_prepare "$leg" || return 1
  rm -rf "$CKD" "$out"; mkdir -p "$CKD"
  "${PYBOOT:-python3}" - "$leg" "$s" "$step" "$CKD" <<'PYD' || { echo "★ ${leg}_c$step の取得失敗"; rm -rf "$CKD"; return 1; }
import os, sys
from huggingface_hub import snapshot_download
leg, s, step, dst = sys.argv[1:5]
snapshot_download(os.environ['HF_MODELS'], repo_type='dataset', token=os.environ['HF_MODELS_TOKEN'],
                  allow_patterns=[f"adapters/{leg}_s{s}/ckpt_{step}/*"], local_dir=dst)
PYD
  local AD=$CKD/adapters/${leg}_s${s}/ckpt_${step}
  [ -f "$AD/adapter_model.safetensors" ] || { echo "★ ${leg}_c$step が HF に無い"; rm -rf "$CKD"; return 1; }
  guard_disk; wait_ram 20
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$(leg_base "$leg")" --a "$AD" --b "$AD" --vendor "$VENDOR" --out "$out" \
    || { rm -rf "$CKD" "$out"; echo "★ ${leg}_c$step の焼きに失敗"; return 1; }
  rm -rf "$CKD"
}
# ★ 10/01(ユーザーの指示: 公開ベースそのものを t1r で): 手で足す評価の列 $P/eval_queue.txt。1 行「名前 モデル 物差し タスク数」
#   (モデルは dir か base = $ROOT/oft_model)。待ち時間に途中 ckpt より先に 1 行ずつ測る。行は測る前に消し、印が付かなければ .failed に残す
queue_eval_one() {
  local q=$P/eval_queue.txt n m tf nt
  [ "$LANE" = eval ] && [ -s "$q" ] || return 1
  read -r n m tf nt < "$q"; tail -n +2 "$q" > "$q.tmp" && mv "$q.tmp" "$q"
  [ -n "${nt:-}" ] || return 0
  [ "$m" = base ] && m=$ROOT/oft_model
  # ★ 10/02「r1」= R1 の T1/T2 提出(公開ベース + f5rep ckpt_27000 を焼いたもの)。言葉と物のテストの box 上の基準
  if [ "$m" = r1 ]; then r1base_prepare || { echo "$n $m $tf $nt" >> "$q.failed"; return 0; }; m=$ROOT/model_r1base; fi
  # ★ 10/01 途中 ckpt「ckpt:<leg>:<step>」= HF から取って出発点に焼く(同じ ckpt が続く行は焼き直さない)
  case $m in swa:*:*:*)
    # ★ 10/01 ckpt の重み平均「swa:<leg>:<step1>:<step2>」(ckpt ごとの揺れを均す。soup_from_adapters の 2 本 α/2 ずつ)
    local sl s1 s2; sl=$(echo "$m" | cut -d: -f2); s1=$(echo "$m" | cut -d: -f3); s2=$(echo "$m" | cut -d: -f4)
    if [ "$(cat "$ROOT/model_qcache/.which" 2>/dev/null)" != "$m" ]; then
      hf_models_token || { echo "$n $m $tf $nt" >> "$q.failed"; return 0; }
      bake_swa "$sl" 0 "$s1" "$s2" "$ROOT/model_qcache" || { echo "$n $m $tf $nt" >> "$q.failed"; return 0; }
      echo "$m" > "$ROOT/model_qcache/.which"
    fi
    m=$ROOT/model_qcache;;
  esac
  case $m in ckpt:*:*)
    local ql qs; ql=$(echo "$m" | cut -d: -f2); qs=$(echo "$m" | cut -d: -f3)
    if [ "$(cat "$ROOT/model_qcache/.which" 2>/dev/null)" != "$m" ]; then
      hf_models_token || { echo "★ HF_MODELS トークン無し → $n は測らない"; echo "$n $m $tf $nt" >> "$q.failed"; return 0; }
      bake_ckpt "$ql" 0 "$qs" "$ROOT/model_qcache" || { echo "$n $m $tf $nt" >> "$q.failed"; return 0; }
      echo "$m" > "$ROOT/model_qcache/.which"
    fi
    m=$ROOT/model_qcache;;
  esac
  say "手で足した評価: ${n}(${m}、${tf})"
  # l90b は LIBERO-90 の変種の一覧(tc_l90.json)と 2 本/タスクで測る(l90b_eval)
  if [ "$tf" = probe ]; then   # ★ 10/02 プローブ(1 行「名前 モデル probe 0」)
    probe_eval "$m" "$n"; [ -f "$ST/s60_probe_$n" ] || echo "$n $m $tf $nt" >> "$q.failed"; return 0
  fi
  if [ "$tf" = l90b_tasks.txt ]; then l90b_eval "$m" "$n"; else t12_eval "$m" "$n" "$tf" "$nt"; fi
  [ -f "$ST/s60_t12_$n" ] || echo "$n $m $tf $nt" >> "$q.failed"
  return 0
}
ckpt_eval_any() {  # ckpt_eval_any: LEGS の順に未評価の途中 ckpt を探して 1 本だけ評価して 0。何も無ければ 1
  local l; for l in $LEGS; do ckpt_eval_pending "$l" 0 && return 0; done; return 1
}
ckpt_eval_pending() {  # ckpt_eval_pending <leg> <seed>: 未評価の途中 ckpt を 1 本だけ評価して 0。何もしなければ 1
  local leg=$1 s=$2
  case " $CKPT_EVAL_LEGS " in *" $leg "*) ;; *) return 1;; esac
  local rv="CKPT_EVAL_RULERS_${leg}"; local rulers=${!rv:-$CKPT_EVAL_RULERS_DEFAULT} r todo
  hf_models_token || return 1
  local steps; steps=$("${PYBOOT:-python3}" - "$leg" "$s" <<'PYL' 2>/dev/null
import os, sys
from huggingface_hub import HfApi
leg, s = sys.argv[1:3]
fs = HfApi(token=os.environ['HF_MODELS_TOKEN']).list_repo_files(os.environ['HF_MODELS'], repo_type='dataset')
pre = f"adapters/{leg}_s{s}/ckpt_"
st = sorted({int(f[len(pre):].split('/')[0]) for f in fs if f.startswith(pre) and f[len(pre):].split('/')[0].isdigit()})
print(" ".join(map(str, st)))
PYL
)
  local every=${CKPT_EVAL_EVERY:-9000} step
  # ★ 10/01(ユーザーと決定): 評価が走る間は学習が約 25% 遅い(遅れは測る量に比例)。学習中(学習レーンの印か学習のプロセス)は
  #   18k ごとだけ(全レッグで 18k と 36k の 2 点)、学習が無い間(起動し直し・最初の組の後)は 9k ごとに全部
  if [ -e "$ROOT/.train_pending" ] || pgrep -f "oft/train_oft_sft.py" >/dev/null; then every=${CKPT_EVAL_EVERY_TRAINING:-18000}; fi
  for step in $steps; do
    [ $((step % every)) -eq 0 ] || continue
    [ "$step" -eq "${R2_STEPS:-36000}" ] && continue
    local name=${leg}_c${step}
    todo=""
    for r in $rulers; do
      [ -f "$ST/s60_t12_${name}_$r" ] && continue
      [ "$r" = l90b ] && ! l90b_ready && continue
      todo="$todo $r"
    done
    [ -n "$todo" ] || continue
    # 取得できた ckpt は 1 回だけ試す(評価が空振りしてスタンプが付かないと、待ちのループが取得と焼きを繰り返していた)
    [ -f "$ROOT/.ckpt_tried_$name" ] && continue
    # ★ 09/30(点検 4 回目): ポート 8100 が使用中(もう 1 本の評価レーン)なら今回は見送る。以前は取得・焼きの後で t12_eval が断り、
    #   その前に付けた「1 回だけ試す」の印で、このインスタンスでは二度と測らなかった
    if curl -s -o /dev/null --max-time 5 http://127.0.0.1:8100/; then echo "(port 8100 が使用中 → $name は次の待ちで)"; return 1; fi
    say "s65 途中 ckpt 評価: $name ($todo )"
    local CKD=$ROOT/ckpt_tmp_$name SOUPC=$ROOT/model_$name
    rm -rf "$CKD" "$SOUPC"; mkdir -p "$CKD"
    "${PYBOOT:-python3}" - "$leg" "$s" "$step" "$CKD" <<'PYD' || { echo "★ $name の取得失敗"; rm -rf "$CKD"; return 1; }
import os, sys
from huggingface_hub import snapshot_download
leg, s, step, dst = sys.argv[1:5]
snapshot_download(os.environ['HF_MODELS'], repo_type='dataset', token=os.environ['HF_MODELS_TOKEN'],
                  allow_patterns=[f"adapters/{leg}_s{s}/ckpt_{step}/*"], local_dir=dst)
PYD
    local AD=$CKD/adapters/${leg}_s${s}/ckpt_${step}
    guard_disk; wait_ram 20
    leg_base_prepare "$leg" || return 1
    if "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$(leg_base "$leg")" --a "$AD" --b "$AD" --vendor "$VENDOR" --out "$SOUPC"; then
      for r in $todo; do
        case $r in
          t2)   t12_eval "$SOUPC" ${name}_t2 t2_tasks.txt 40 ;;
          t1r)  t12_eval "$SOUPC" ${name}_t1r t1_ruler_tasks.txt 90 ;;
          l90b) l90b_eval "$SOUPC" ${name}_l90b ;;
          lsw)  t12_eval "$SOUPC" ${name}_lsw lang_swap_tasks.txt 10 ;;
          probe) probe_eval "$SOUPC" ${name} ;;
          lpos) t12_eval "$SOUPC" ${name}_lpos lang_pos_tasks.txt 13 ;;
        esac
      done
    else echo "★ $name の soup 失敗"; fi
    # ★ 09/30(点検 4 回目): 印は試し終えてから付ける(取得の失敗は次の待ちで取り直す)。以前は取得の直後に付けていて、評価の途中で
    #   レーンを止める・落ちると、このインスタンスでは二度と測らなかった(r2main の 18k の点が消えると l90b の「量不足」を判定できない)
    touch "$ROOT/.ckpt_tried_$name"
    rm -rf "$CKD" "$SOUPC"
    return 0
  done
  return 1
}

# ★ 09/30 LIBERO-90 のベンチ l90b(Light/背景/カメラ/RIS/ノイズ/物体配置、2 本ずつ)。r2main と r2no90 の比べ方の基準
l90b_eval() {  # l90b_eval <モデルdir> <名前>
  local tf="$KIT/work/evalcfg/l90b_tasks.txt"; [ -s "$tf" ] && [ -d "$LP/libero/libero/bddl_files/libero_90x" ] || { echo "(l90b: 一覧か LIBERO-90 の変種が無いので飛ばす)"; return 0; }
  T12_TC="$KIT/work/evalcfg/tc_l90.json" T12_EPS=2 t12_eval "$1" "$2" l90b_tasks.txt "$(grep -c "" "$tf")"
}

# ===== baseline(既存 soup)の評価 =====
if [ ! -d "$ROOT/payload/weights/soup/policy" ]; then
  echo "(baseline soup 不在 → baseline の zip/評価と oftsoup の T3評価はスキップ)"
  SKIP_BASE=1
fi
# ★ 09/30 学習レーンは baseline を評価しない(eval レーンが測る)。以前は baseline のスタンプが全部済んでいたので素通りしていたが、
#   新しい soup_l90b(≈2h)が学習の前に走り、eval レーンの同じ評価と port 8100 で衝突するところだった
[ "$LANE" = train ] && SKIP_BASE=1
if [ -z "${SKIP_BASE:-}" ] && need s40_base "$ZIPS/sub_baseline.zip"; then
  say "s40 zip: baseline(提出 soup そのもの)"
  bash "$KIT/oft_gpu/make_sub_zip.sh" TEMPLATE "$ZIPS/sub_baseline.zip" && stamp s40_base \
    || { echo "★ baseline zip 生成失敗"; exit 1; }
fi
if [ -z "${SKIP_BASE:-}" ]; then
tier1 sub_baseline track1; tier1 sub_baseline track2; tier1 sub_baseline track3
t12_eval "$ROOT/model_baseline" soup_t2 t2_tasks.txt 40
t12_eval "$ROOT/model_baseline" soup_t1 t1_tasks.txt 20
l90b_eval "$ROOT/model_baseline" soup_l90b
fi
if [ -z "${SKIP_BASE:-}" ] && { has t3 || has t3m; }; then
  t3_eval TEMPLATE oftsoup          # F29: 既存 soup の T3 現在地
  t3_eval "$ROOT/oft_model" rawbase # F29: 素ベース(提出不可・測定のみ)
fi

# ===== レッグ逐次処理: 学習×2 → soup → zip → 評価 → soup削除 =====
for leg in $LEGS; do
  # F37(8/29ユーザー決定): *b レッグ=公式規模学習(実効バッチ64×10k step≒
  # 公式8GPUレシピの1/10)。追加学習でT1/T2が伸びた事例はゼロ=「2000stepが最適」は
  # 小規模レジーム内の結論に過ぎず、大規模は未踏。T3はTrack別モデル可で劣化制約も無い。
  # 約6.2h/runのため1seedのみ(soupは同一Δ2本焼き=単純マージ相当)。
  LEG_STEPS=$STEPS; LEG_ACCUM=$ACCUM; LEG_SEEDS=$SEEDS; LEG_SAVE=500; LEG_LR=1e-4
  # ★ 反転デモは開ループ再生の全step記録で、任意のtで(観測,行動)が整合する。
  #   OFT側だけ STRIDE=8 のままで**教師フレームの7/8を捨てていた**(π側は既に1、
  #   コメントにも全フレーム整合と明記されている)。独立監査で発覚(2026-08-31)。
  case $leg in
    t3)  STRIDE=1;  META="$ROOT/task_meta_t3.json";  BOOST="";  DATA_LEG=$ROOT/data_t3 ;;
    t3m) STRIDE=1;  META="$ROOT/task_meta_t3m.json"; BOOST="";  DATA_LEG=$ROOT/data_t3m ;;
    t3f) STRIDE=1;  META="$ROOT/task_meta_t3f.json"; BOOST="";  DATA_LEG=$ROOT/data_t3f ;;
    t3fb) STRIDE=1; META="$ROOT/task_meta_t3f.json"; BOOST="";  DATA_LEG=$ROOT/data_t3f
         LEG_STEPS=${TB_STEPS:-36000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-36000} / 4 )) ;;
    t3b) STRIDE=1;  META="$ROOT/task_meta_t3m.json"; BOOST="";  DATA_LEG=$ROOT/data_t3m
         LEG_STEPS=${TB_STEPS:-10000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-10000} / 4 )) ;;
    t1)  STRIDE=10; META="$ROOT/task_meta_t1.json"; DATA_LEG=$ROOT/data_t1
         BOOST="Light Conditions:2,Background Textures:2" ;;
    t1b) STRIDE=10; META="$ROOT/task_meta_t1.json"; DATA_LEG=$ROOT/data_t1
         BOOST="Light Conditions:2,Background Textures:2"
         LEG_STEPS=${TB_STEPS:-10000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-10000} / 4 )) ;;
    t2)  STRIDE=10; META="$ROOT/task_meta_t2.json"; DATA_LEG=$ROOT/data_t2
         BOOST="Robot Initial States:1,Camera Viewpoints:2,Sensor Noise:2,Objects Layout:2" ;;
    t2b) STRIDE=10; META="$ROOT/task_meta_t2.json"; DATA_LEG=$ROOT/data_t2
         BOOST="Robot Initial States:1,Camera Viewpoints:2,Sensor Noise:2,Objects Layout:2"
         LEG_STEPS=${TB_STEPS:-10000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-10000} / 4 )) ;;
    f5)  STRIDE=10; META="$ROOT/task_meta_f5.json"; BOOST="";  DATA_LEG=$ROOT/data_f5 ;;
    f5b) STRIDE=10; META="$ROOT/task_meta_f5.json"; BOOST="";  DATA_LEG=$ROOT/data_f5
         LEG_STEPS=${TB_STEPS:-10000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-10000} / 4 )) ;;
    d18) STRIDE=10; META=""; BOOST=""; DATA_LEG=$ROOT/data_d18 ;;
    # bal: stride は data_bal/GROUPS.json で群別(π産10/OFT産8/人手10)。ここの STRIDE は
    #   ログ表示用で、GROUPS.json がある時 train_oft_sft は PARC_CHUNK_STRIDE を無視する。
    #   配合(均等・複製重み)は SELECT.json で確定済みなので BOOST は空。
    bal) STRIDE=10; META="$ROOT/task_meta_bal.json"; BOOST=""; DATA_LEG=$ROOT/data_bal ;;
    # R2(2026-09-18): 配合は data_<leg>/GROUPS.json(stride 群)。本命/特化は 36k、RIS の 2×2 は 18k。1 seed。
    r2rpi|r2roft|r2opi|r2ooft) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2_STEPS_SMALL:-18000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=$(( ${R2_STEPS_SMALL:-18000} / 2 )) ;;
    r2longb) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg   # r2rb の配合で R2_EPOCHS(既定 1.5 = T3 で効いた露出)エポック(09/26)。step 数は学習側がサンプル数から決める(≈150k、22h)。R2_EPOCHS=0 なら R2_STEPS_LONG
         LEG_STEPS=${R2_STEPS_LONG:-72000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2_SAVE:-9000} ;;   # 9k 刻みで 8 本(永続側 ~8GB)
    # ★ 09/30 本命 1 エポック(ユーザーの指示): 診断の勝ち筋(R2_EPOCH_FROM、既定 r2main)の最終 ckpt(36k、
    #   AdamW と抽出の乱数つき)の続きを、同じ配合で R2_EPOCHS_MAIN(既定 1)エポックまで。LR 一定・抽出は seed 固定なので、最初から回したのと
    #   同じ学習になる(Mac の玩具 LoRA で通しとビット一致)。名前が *b なので run は永続側、途中 ckpt は s65 で t2 を追う
    r2eb|r2t1eb|r2t2eb) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
          LEG_STEPS=${R2_STEPS:-36000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2_SAVE:-9000} ;;
    # ★ 10/01 今夜の追加 2 本(ユーザーの指示): 9k(R2X_STEPS)・4.5k ごとに保存
    # ★ 10/02 r2lang / r2laux(ユーザーの指示): R1 から、R1 自身の成功例 + 籠の 4 種類の手本。18k まで 4.5k ごと
    r2lang|r2laux|r2lcon) STRIDE=8; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2L_STEPS:-18000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2L_SAVE:-4500} ;;
    # ★ 10/04 r2dpo(R1 から、R1 自身の成功例 + 接触の DPO 対、R1 の近くに留まるよう短く)/ r2t1c・r2t2c(ベースから、濃い配合を 1 周強)
    # ★ 10/05 r2tsft(R1 から、R1 自身の成功例 + 先生 v1 の成功例。GROUPS.json で stride を群ごとに)
    r2tsft|r2tsel2|r2tmargin) STRIDE=8; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg   # ★ 10/07 ラストランの 2 本も同じ(R2T_STEPS/R2T_SAVE で長さ)
         LEG_STEPS=${R2T_STEPS:-18000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2T_SAVE:-3000}; LEG_LR=${R2T_LR:-5e-5} ;;   # 12k だと先生のデータを 0.2 周しか見ない
    # ★ 10/08 r2t3f(T3 のラストラン、R1 から): 配合は r2_legs.sh(GROUPS.json)。lr 1e-4・4.5k ごと。Runpod で同じ配合のまま続ける前提
    r2t3f) STRIDE=1; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2T3F_STEPS:-18000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2T3F_SAVE:-4500}; LEG_LR=${R2T3F_LR:-1e-4} ;;
    # ★ 10/20 r3t3(R3 の T3、R2 の T3 最終の上に新しい LoRA): 配合は r2_legs.sh(GROUPS.json、新しい手本の群 t3new)。lr 5e-5(r2t3ft と同じ)・4.5k ごと。
    #   既定 36k step。配合は R3T3_PLAN(既定 72k)で決めるので、伸びていれば同じ配合のまま続けられる。R2 のプールの切れた指示文は学習コマンドの PARC_INSTR_FIX で直す
    r3t3|r3t3g) STRIDE=1; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R3T3_STEPS:-36000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R3T3_SAVE:-4500}; LEG_LR=${R3T3_LR:-5e-5}
         [ -s "$KIT/work/evalcfg/r3_instr_fix.json" ] || { echo "★ kit に work/evalcfg/r3_instr_fix.json が無い → $leg を飛ばす"; continue; } ;;
    r2dpo) STRIDE=8; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2D_STEPS:-9000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2D_SAVE:-1500}; LEG_LR=${R2D_LR:-5e-5} ;;   # ★ 10/05 R1 の近くに留める(Codex: 1e-4・重み 1 は強い)、早い ckpt も測る
    r2t1c|r2t2c) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2C_STEPS:-31500}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2C_SAVE:-4500} ;;
    r2ris|r2fromr1|r2r1mix|r2pionly|r2uni) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2X_STEPS:-9000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=${R2X_SAVE:-4500} ;;
    r2*) STRIDE=10; META="$ROOT/task_meta_$leg.json"; BOOST=""; DATA_LEG=$ROOT/data_$leg
         LEG_STEPS=${R2_STEPS:-36000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"; LEG_SAVE=$(( ${R2_STEPS:-36000} / 4 )) ;;
    balb) STRIDE=10; META="$ROOT/task_meta_bal.json"; BOOST=""; DATA_LEG=$ROOT/data_bal
         LEG_STEPS=${TB_STEPS:-10000}; LEG_ACCUM=${TB_ACCUM:-16}; LEG_SEEDS="0"
         LEG_SAVE=$(( ${TB_STEPS:-10000} / 4 )) ;;
    x52) # F39: 学習なしの交差soup(f5 と t2 の勝ちアダプタを混ぜる)。soup段は
         #   adapters/${leg}_s0,_s1 を見るだけなので、symlinkを置けば以降は共通処理に乗る。
         #   「2系統は相補的」「重み平均が単独を上回る」の適用。土台は $ROOT/data_f5 の存在確認だけ。
         STRIDE=10; META=""; BOOST=""; DATA_LEG=$ROOT/data_f5; LEG_SEEDS=""
         mkdir -p "$P/adapters"
         for _p in f5_s0 t2_s0; do
           [ -d "$P/adapters/$_p" ] || { echo "(アダプタ $_p が無い → x52 スキップ)"; continue 2; }
         done
         ln -sfn "$P/adapters/f5_s0" "$P/adapters/x52_s0"
         ln -sfn "$P/adapters/t2_s0" "$P/adapters/x52_s1" ;;  # metaは空文字(★/dev/nullはexists()を通過しjson.loadで落ちる)  # DAgger形式は自動判別・境界抽出済み
  esac
  if [ "$leg" = d18 ]; then
    [ -d "$DATA/pool_dagger" ] || { echo "(pool_dagger 無し → d18 スキップ)"; continue; }
    [ -e "$ROOT/data_d18" ] || ln -s "$DATA/pool_dagger" "$ROOT/data_d18"
  fi
  # ★ 09/30(点検): eval レーンは配合を使わない(アダプタを待つだけ)。学習レーンが配合を作る前に始めると全レッグを飛ばしていた
  [ "$LANE" = eval ] || [ -d "$DATA_LEG" ] || { echo "(データ $DATA_LEG 無し → $leg スキップ)"; continue; }
  # ★ 長時間レッグ(*b, 6h級)は中間ckptを**永続側**に置く。/work は揮発なので、12h枠切れで
  #   中断すると /work/runs ごと消えて6時間が完全に無駄になる(1本700MB×4なら~/dataで足りる)。
  case $leg in *b) RUNS=$P/runs ;; *) RUNS=$ROOT/runs ;; esac
  mkdir -p "$RUNS"
  for s in $LEG_SEEDS; do
    AD_P=$P/adapters/${leg}_s${s}
    if [ "$LANE" = eval ]; then   # 学習レーンの完成を待つ。待つ間に途中 ckpt(CKPT_EVAL_LEGS)を t2 で測る
      _t=0
      while ! { [ -f "$ST/s20_${leg}_${s}" ] && [ -e "$AD_P/adapter_model.safetensors" ]; }; do
        # ★ 10/01: 待っているレッグに無ければ、ほかのレッグ(通り過ぎた分も)の未評価の途中 ckpt を 1 本
        { queue_eval_one || ckpt_eval_pending "$leg" "$s" || ckpt_eval_any; } && continue
        [ $_t -ge $(( ${EVAL_WAIT_H:-40} * 3600 )) ] && { echo "★ $leg のアダプタが来ない → スキップ"; continue 3; }
        [ $((_t % 3600)) -eq 0 ] && say "eval レーン: s20_${leg}_${s} 待ち($((_t/3600))h)"
        sleep 300; _t=$((_t+300))
      done
      ckpt_eval_pending "$leg" "$s" || true   # 完成後に残っていた途中 ckpt があれば 1 本(残りは次回の待ち時間に)
    fi
    if need "s20_${leg}_${s}" "$AD_P/adapter_model.safetensors"; then
      say "s20 学習 $leg seed=$s (stride=$STRIDE steps=$LEG_STEPS accum=$LEG_ACCUM)"
      # 前回が枠切れで死んだ場合、永続側に中間ckptが残る。捨てずに知らせる
      LAST=$(ls -d "$RUNS/${leg}_s${s}"/ckpt_* 2>/dev/null | sort -t_ -k2 -n | tail -1)
      [ -n "$LAST" ] && echo "★ 中間ckptが残っている: $LAST (前回中断の可能性)"
      # ★ 09/30 続きから学習する(ユーザーの指示): r2* は最終 ckpt に AdamW と抽出の乱数も残し(--save-opt)、
      #   途中の再開点を $P/resume/<leg>_s<seed> に R2_RESUME_EVERY step ごと上書きで持つ。前回が枠切れ・中断で再開点が残っていれば続きから
      #   (配合・batch・accum・seed・lr が違えば学習側が止める = 別物を黙って学習しない)。r2eb は勝ち筋の最終 ckpt の続き
      RES_D=$P/resume/${leg}_s${s}; TRAIN_EXTRA=""; RES_ENV=""
      is_eb "$leg" && RES_D=$P/resume/${leg}_$(eb_src "$leg")_s${s}   # 元のレッグを切り替えたら別の再開点(別物の続きを拾わない)
      case $leg in
        r2*|r3*) TRAIN_EXTRA="--save-opt"; RES_ENV=$RES_D
             if [ -s "$RES_D/trainer_state.json" ] || [ -s "$RES_D.new/trainer_state.json" ]; then
               TRAIN_EXTRA="$TRAIN_EXTRA --resume $RES_D"; say "  前回の再開点から続ける: $RES_D"
             elif is_eb "$leg"; then
               _src=$(eb_src "$leg"); _from=$P/adapters/${_src}_s${s}
               [ -s "$_from/trainer_state.json" ] || { echo "★ $leg: $_from に続きの状態(trainer_state.json)が無い → スキップ"; continue; }
               # ★ 09/30: 本命の zip の前に最初の組の optimizer.pt を消す(HF に有るものだけ)。後から別の本命を回すときは HF から戻す
               if [ ! -s "$_from/optimizer.pt" ]; then
                 say "  $_from/optimizer.pt が無い(zip の前に消した)→ HF($HF_MODELS)の adapters/${_src}_s${s}/optimizer.pt から戻す"
                 hf_models_token && "${PYBOOT:-python3}" - "$_src" "$s" "$_from" <<'PYO' || { echo "★ $leg: optimizer.pt を HF から戻せない → スキップ"; continue; }
import os, sys, shutil, tempfile
from huggingface_hub import hf_hub_download
src, s, dst = sys.argv[1:4]
t = tempfile.mkdtemp(dir=dst)
p = hf_hub_download(os.environ['HF_MODELS'], f"adapters/{src}_s{s}/optimizer.pt", repo_type='dataset', token=os.environ['HF_MODELS_TOKEN'], local_dir=t)
shutil.move(p, os.path.join(dst, "optimizer.pt")); shutil.rmtree(t, ignore_errors=True)
print("optimizer.pt を HF から戻した", flush=True)
PYO
               fi
               TRAIN_EXTRA="$TRAIN_EXTRA --resume $_from"; say "  ${_src} の最終 ckpt の続きから ${R2_EPOCHS_MAIN:-1} エポックまで"
             else
               echo "  (再開点なし($RES_D)→ step 0 から)"   # ★ 09/30(点検): 以前は何も言わずに最初から回していた
             fi;;
      esac
      is_eb "$leg" && TRAIN_EXTRA="$TRAIN_EXTRA --epochs ${R2_EPOCHS_MAIN:-1}"
      # ★ 10/02 r2laux: 物の位置の補助課題(指示の物・行き先・避ける物の位置、「〇〇はどこ？」の質問)。本番の行動の出し方は変えない
      [ "$leg" = r2laux ] && TRAIN_EXTRA="$TRAIN_EXTRA --aux-weight ${R2_AUX_W:-0.1} --aux-query-frac ${R2_AUX_Q:-0.3}"
      # ★ 10/02 r2lcon = r2laux + ②「このまま進むと当たる」(R1 の接触の失敗フレームを補助課題だけで。PARC_AUX_FAIL=1、注釈 pool_mac_t12[_rb]_objpos が要る)
      [ "$leg" = r2lcon ] && TRAIN_EXTRA="$TRAIN_EXTRA --aux-weight ${R2_AUX_W:-0.1} --aux-query-frac ${R2_AUX_Q:-0.3} --aux-contact ${R2_AUX_C:-0.1}"
      # ★ 10/04 r2dpo: 接触の DPO(work/dpo_pairs/contact_pairs.json、参照は $R2_DATA のプール)。r2t1c / r2t2c: 物の位置の補助課題(言葉の教育を
      #   データを増やさずに。ユーザーの指示)、「〇〇はどこ？」の書き換えは行動の学習を薄めるので 0
      # ★ 10/05 r2dpo の対は先生の組(R1 の失敗した状態で 先生 ≻ R1、work/teacher/build_teacher_pairs.py)。良い側の行動は kit の work/pool_teacher_dpo を
      #   $R2_DATA に繋いで読む(負け側の観測は $R2_DATA の R1 の記録)。最近傍の対 contact_pairs.json は 82% が同じ行動で使わない
      if [ "$leg" = r2dpo ]; then
        [ -d "$KIT/work/pool_teacher_dpo" ] && ln -sfn "$KIT/work/pool_teacher_dpo" "$R2_DATA/pool_teacher_dpo"
        [ -d "$KIT/work/pool_teacher_path" ] && ln -sfn "$KIT/work/pool_teacher_path" "$R2_DATA/pool_teacher_path"   # ★ 10/05 先生の経路の途中の場面(teacher_path_obs.py)
        [ -d "$KIT/work/pool_teacher_sft" ] && ln -sfn "$KIT/work/pool_teacher_sft" "$R2_DATA/pool_teacher_sft"   # ★ 10/05 先生 v1(teacher_pairs_v1.json の組が読む)
        # ★ 10/05: 負け側は参照(R1)がその観測で出す 8 step(記録は 581/667 がチャンクの途中から)、元エピソードの 15% を検証に外す
        #   組は teacher_pairs_path.json(元の 667 + 先生の経路の 8/16/24 step 先 2,001。「先生 K step → R1」で K=8 16/40 → K=32 27/40)
        TRAIN_EXTRA="$TRAIN_EXTRA --dpo-pairs ${R2_DPO_PAIRS:-$KIT/work/dpo_pairs/teacher_pairs_v1.json} --dpo-root $R2_DATA --dpo-weight ${R2_DPO_W:-0.3} --dpo-beta ${R2_DPO_B:-20} --dpo-batch ${R2_DPO_BATCH:-2} --dpo-loser ${R2_DPO_LOSER:-ref} --dpo-holdout ${R2_DPO_HOLD:-0.15}"
      fi
      case $leg in r2t1c|r2t2c) TRAIN_EXTRA="$TRAIN_EXTRA --aux-weight ${R2C_AUX_W:-0.1} --aux-query-frac 0"; r2c_link_annot "$leg";; esac
      leg_base_prepare "$leg" || { echo "★ $leg の出発点の重みが無い → $leg を飛ばす"; continue; }
      # ★ 10/20 R3 のレッグは切れた指示文の差し替え表を必ず付ける(work/dpo_data_loader.py の load_episodes。データは書き換えない)
      INSTR_FIX=${PARC_INSTR_FIX:-}; case $leg in r3*) INSTR_FIX=$KIT/work/evalcfg/r3_instr_fix.json;; esac
      guard_disk; gpu_for_train
      hf_models_token || true   # 途中 ckpt は保存ごとに HF へ(ckpt_push.sh)。r2longb は ckpt_36000 をローカルにも残す(r2rb 用)
      PARC_CHUNK_STRIDE=$STRIDE PARC_BOOST_CAT="$BOOST" PYTHONPATH="$KIT/oft" PARC_AUX_FAIL="$( [ "$leg" = r2lcon ] && echo 1 || echo 0 )" \
        PARC_CKPT_HOOK="$KIT/oft_gpu/ckpt_push.sh" PARC_P="$P" PYBOOT="$PYBOOT" HF_MODELS="$HF_MODELS" HF_MODELS_TOKEN="${HF_MODELS_TOKEN:-}" \
        PARC_CKPT_KEEP="$( [ "$leg" = r2longb ] && echo "${R2_STEPS:-36000}" )" \
        PARC_RESUME_DIR="$RES_ENV" PARC_RESUME_EVERY="${R2_RESUME_EVERY:-4608}" \
        PARC_RESUME_HOOK="$( [ -n "$RES_ENV" ] && echo "$KIT/oft_gpu/resume_push.sh" )" ROOT="$ROOT" PARC_INSTR_FIX="$INSTR_FIX" \
        "$PY" "$KIT/oft/train_oft_sft.py" $( [ "$leg" = r2longb ] && echo "--epochs ${R2_EPOCHS:-1.5}" ) $TRAIN_EXTRA \
        --model "$(leg_base "$leg")" --vendor "$VENDOR" \
        --data "$DATA_LEG" --loader "$KIT/work" --meta "$META" \
        --out "$RUNS/${leg}_s${s}" --steps "$LEG_STEPS" --save-every "$LEG_SAVE" \
        --batch "$BATCH" --accum "$LEG_ACCUM" --lr "$LEG_LR" --seed "$s" \
        2>&1 | tee -a "$P/train_${leg}_s${s}.log" | train_progress   # ★ 09/30: -a(続きから回したときに前の走行のログを消さない)
      [ -s "$RUNS/${leg}_s${s}/STEPS.txt" ] && LEG_STEPS=$(cat "$RUNS/${leg}_s${s}/STEPS.txt")   # --epochs のときは学習側が step 数を決める
      CK=$RUNS/${leg}_s${s}/ckpt_$LEG_STEPS
      [ -d "$CK" ] || { echo "★ ckpt_$LEG_STEPS が無い"; exit 1; }
      mkdir -p "$P/adapters"; rm -rf "$AD_P"
      # ★ 09/30(点検): 写しの失敗(~/data の容量切れ)を見ていなかった。欠けた写しのまま run を消し・印を付け・HF へ上げ、
      #   5 時間の学習を失うところだった。写しが元と同じ大きさになったのを確かめてから先へ(失敗なら run と再開点は残して止める)
      #   (比べるのはファイルの大きさの合計だけ。du はディレクトリ自体の大きさも数え、/ と ~/data でファイルシステムが違うと一致しない)
      cp -r "$CK" "$AD_P"; _rc=$?
      _b1=$(tree_bytes "$CK"); _b2=$(tree_bytes "$AD_P")
      if [ "$_rc" = 0 ] && [ "$_b1" -gt 0 ] 2>/dev/null && [ "$_b1" = "$_b2" ]; then :   # 確かめられないときも止める側に倒す
      else
        echo "★ $CK → $AD_P の写しに失敗(cp rc=${_rc}、$_b1 → $_b2 バイト、~/data の空き $(free_mb "$P")MB)。run と再開点は消さずに止める"; exit 1
      fi
      if [ "$leg" = r2longb ] && [ -d "$RUNS/${leg}_s${s}/ckpt_${R2_STEPS:-36000}" ] && [ ! -f "$P/adapters/r2rb_s${s}/adapter_model.safetensors" ]; then
        # ★ 72k 走行の ckpt_36000 は r2rb 36k と同一(LR 定数・データ順固定)なので r2rb のアダプタとして書き出し、r2rb の学習を飛ばす
        cp -r "$RUNS/${leg}_s${s}/ckpt_${R2_STEPS:-36000}" "$P/adapters/r2rb_s${s}"; stamp "s20_r2rb_${s}"
        hf_up "$P/adapters/r2rb_s${s}" "adapters/r2rb_s${s}"; say "r2longb の ckpt_${R2_STEPS:-36000} → adapters/r2rb_s${s}(r2rb の学習は省略)"
      fi
      # ★ 揮発側($ROOT)のrunだけ消す。*bレッグのrunは**永続側**で、中間ckptは
      #   「規模の曲線」を測る唯一の材料なので消してはいけない(8/30に自分で消した)。
      case "$RUNS" in
        "$ROOT"/*)
          # ★ 09/30(点検): 途中 ckpt は ckpt_push が HF へ上げて消す。上げられなかったもの(トークン無し・3 回失敗)は残るが、
          #   ここで run ごと消していた(r2main の ckpt_18000 なら l90b の量の点が黙って消える)。~/data に移して残す
          for _c in "$RUNS/${leg}_s${s}"/ckpt_*; do
            [ -d "$_c" ] && [ "$_c" != "$CK" ] || continue
            mkdir -p "$P/runs_unpushed/${leg}_s${s}" && mv "$_c" "$P/runs_unpushed/${leg}_s${s}/" \
              && echo "★ HF に上がっていない途中 ckpt を残す: $P/runs_unpushed/${leg}_s${s}/$(basename "$_c")"
          done
          rm -rf "$RUNS/${leg}_s${s}" ;;
        *) rm -rf "$RUNS/${leg}_s${s}/ckpt_$LEG_STEPS"   # 最終ckptだけ重複なので削除
           echo "中間ckptを保持: $(ls -d "$RUNS/${leg}_s${s}"/ckpt_* 2>/dev/null | tr '\n' ' ')" ;;
      esac
      stamp "s20_${leg}_${s}"
      rm -rf "$RES_D" "$RES_D.new"   # 途中の再開点(学習の状態。データではない)は完走したら不要(★ 09/30: push の前に消す = 3GB を S3 へ送らない)
      s3_rm "resume/$(basename "$RES_D")" r; s3_rm "resume/$(basename "$RES_D").new" r   # ★ 09/30: 途中で push した再開点が S3 に残る
      persist; gpu_hours
      # ★ 09/30 続きからの学習の試験(最初の r2 レッグの後に 1 回): 最終 ckpt の LoRA・頭部・AdamW が読めるかだけ(データは読まない、1〜2 分)
      if ! is_eb "$leg" && [ -s "$AD_P/trainer_state.json" ] && [ ! -f "$ST/s21_resume_check" ]; then
        if PYTHONPATH="$KIT/oft" "$PY" "$KIT/oft/train_oft_sft.py" --model "$(leg_base "$leg")" --vendor "$VENDOR" --data "$DATA_LEG" --loader "$KIT/work" \
             --meta "$META" --out "$ROOT/runs/resume_check" --batch "$BATCH" --accum "$LEG_ACCUM" --lr "$LEG_LR" --seed "$s" \
             --resume "$AD_P" --resume-check > "$P/resume_check.log" 2>&1; then
          stamp s21_resume_check; say "s21 続きからの学習: 読み込み OK($(grep -m1 'resume-check OK' "$P/resume_check.log"))"
        else say "★ s21 続きからの学習の読み込みに失敗($P/resume_check.log)→ 本命 1 エポックは最初から回すことになる"; tail -5 "$P/resume_check.log"; fi
        rm -rf "$ROOT/runs/resume_check"
      fi
      hf_up "$AD_P" "adapters/${leg}_s${s}"; drop_opt "$leg" "$s"
    fi
    # ★ 09/30(点検 4 回目): アダプタの HF 退避は学習直後の 1 回だけで、その途中でインスタンスが落ちる・一時的に失敗すると、次の起動では
    #   s20 の印で学習の段ごと飛ぶので二度と上げなかった(偽の box で再現)。学習レーンは印が無ければ上げ直す(済みなら hf_up は何もしない)
    [ "$LANE" = train ] && [ -f "$ST/s20_${leg}_${s}" ] && [ -s "$AD_P/adapter_model.safetensors" ] && { hf_up "$AD_P" "adapters/${leg}_s${s}"; drop_opt "$leg" "$s"; }
  done
  [ "$LANE" = train ] && continue   # 学習レーンは評価しない(eval レーンが拾う)
  SOUP=$ROOT/model_${leg}
  # ★ 09/30(点検): 診断だけのレッグ(R2_TIER1_SKIP、既定は最初の組の 4 本)は zip を作らず soup を直接測る(s65 の途中 ckpt と同じ)。
  #   ~/data(98GiB)はプール 62GiB + アダプタ(AdamW 込み 3.1GiB)× 4 + 再開点 3〜6GiB で埋まり、zip 14.7GiB が入らない
  #   (入らないと「zip 失敗」でそのレッグの評価を丸ごと飛ばしていた)。zip を作って即展開するのは提出ビットを測るためで、
  #   診断の比較には要らない(soup のファイルは zip の中身と同じ)。公式 tier1 と zip は本命(r2eb)で行う。評価が全部済んだレッグは soup も作らない
  NOZIP=0
  case $leg in r3*) NOZIP=1;; r2*) case " ${R2_TIER1_SKIP-r2main r2no90 r2nohr r2no90nohr r2ris r2fromr1 r2r1mix r2pionly r2uni r2lang r2laux r2lcon r2mode r2t1 r2t2} " in *" $leg "*) NOZIP=1;; esac;; esac   # ★ 10/20 r3*(T3)は zip を作らない
  if [ "$NOZIP" = 1 ]; then
    todo=""
    # ★ 10/07 最終の物差しを R2_FINAL_RULERS で選べるように(ラストランは t2 と t2colB = t2col と同じ 9 基タスクの別 id、T2 だけの提出候補)
    for r in ${R2_FINAL_RULERS:-t2 t1r l90b}; do
      if [ "$r" = l90b ]; then case " ${R2_L90B_SKIP-} " in *" $leg "*) continue;; esac; fi
      # ★ 09/30 l90b は全レッグで測る(ユーザーの指示: トラックの物差し = LIBERO-plus の物差し + l90b のそのカテゴリ)。
      #   トラック別の特化は自分のトラックの LIBERO-plus の物差しだけ(T1 特化 = t1r、T2 特化 = t2)+ l90b
      case "$leg:$r" in r2t1:t2|r2t2:t1r) continue;; esac
      need "s60_t12_${leg}_$r" "$RES/eval_${leg}_$r/DONE" && todo="$todo $r"   # t12_eval と同じ「印 + 成果物」で済みを見る
    done
    if [ -n "$todo" ]; then
      say "s30 soup $leg(zip なし・soup を直接測る:$todo)"
      guard_disk; [ "$LANE" = eval ] && wait_ram 20
      rm -rf "$SOUP"
      leg_base_prepare "$leg"
      if "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$(leg_base "$leg")" \
           --a "$P/adapters/${leg}_s0" --b "$P/adapters/${leg}_s0" --vendor "$VENDOR" --out "$SOUP"; then
        for r in $todo; do
          case $r in
            t2)   t12_eval "$SOUP" ${leg}_t2 t2_tasks.txt 40 ;;
            t1r)  t12_eval "$SOUP" ${leg}_t1r t1_ruler_tasks.txt 90 ;;
            l90b) l90b_eval "$SOUP" ${leg}_l90b ;;
            t2colB) t12_eval "$SOUP" ${leg}_t2colB t2colB_tasks.txt 70 ;;
            lsw)  t12_eval "$SOUP" ${leg}_lsw lang_swap_tasks.txt 10 ;;
            probe) probe_eval "$SOUP" ${leg} ;;
            lpos) t12_eval "$SOUP" ${leg}_lpos lang_pos_tasks.txt 13 ;;
          esac
        done
      else echo "★ soup 失敗 → $leg の評価を飛ばす(次の起動で再試行)"; fi
      rm -rf "$SOUP"
    else echo "($leg の評価は済み)"; fi
    continue
  fi
  if need "s30_${leg}_soup" "$ZIPS/sub_${leg}.zip"; then
    say "s30 soup $leg (アダプタ直焼き) + s40 zip"
    guard_disk; [ "$LANE" = eval ] && wait_ram 20
    # ★ 09/30(点検): 本命(r2eb)の zip の前に ~/data を空ける。r2eb の学習が済んだ後は、最初の組のアダプタの AdamW の状態
    #   (optimizer.pt 2.1GiB × 4、続きから学習する元)は手元に要らない。HF に上げ済み(hfup の印)なら手元の optimizer.pt だけ消す
    #   (モデルは消してよい・台帳に 1 行。アダプタ本体は残すので、印と成果物で判断する need() が学習をやり直すことはない)
    if is_eb "$leg" && [ "$(free_mb "$ZIPS")" -lt 20000 ]; then
      for _l in r2main r2no90 r2nohr r2no90nohr r2mode r2t1 r2t2; do   # ★ 09/30 特化の 2 本も(続きを回すときは HF から戻す)
        _f=$P/adapters/${_l}_s0/optimizer.pt
        [ -f "$_f" ] || continue
        # ★ 09/30(点検 4 回目): 学習直後の HF 退避は 1 回だけで、失敗すると印が無く消せない → zip が入らない(空き 13GiB < 要 16GB)。
        #   ここで上げ直す(済みなら hf_up は何もしない)
        [ -f "$ST/hfup_adapters_${_l}_s0" ] || hf_up "$P/adapters/${_l}_s0" "adapters/${_l}_s0"
        [ -f "$ST/hfup_adapters_${_l}_s0" ] || { echo "★ ${_l} のアダプタが HF に無いので optimizer.pt を消さない(zip が入らないかもしれない)"; continue; }
        _sz=$(du -sh "$_f" | cut -f1); rm -f "$_f" && s3_rm "adapters/${_l}_s0/optimizer.pt" \
          && echo "$(date '+%F %T') rm $_f ($_sz) 理由: $leg の zip の前に ~/data を空ける(HF $HF_MODELS の adapters/${_l}_s0 に有り。続きを回すときは戻す)" >> "$P/deletion_ledger.txt" \
          && echo "  ~/data を空けた: ${_f}(${_sz}、HF に有り)"
      done
    fi
    # 1seedレッグ(*b)は s1 が無い→同一Δを両方に渡す(base+Δ/2+Δ/2=単純マージ)
    B_AD=$P/adapters/${leg}_s1; [ -d "$B_AD" ] || B_AD=$P/adapters/${leg}_s0
    leg_base_prepare "$leg"
    if ! "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$(leg_base "$leg")" \
      --a "$P/adapters/${leg}_s0" --b "$B_AD" \
      --vendor "$VENDOR" --out "$SOUP"; then
      echo "★ soup 失敗 → $leg をスキップして次のレッグへ"; rm -rf "$SOUP"; continue
    fi
    # ★ 09/30(点検 4 回目): 印が無いのに zip があるのは前回の途中(枠切れ・中断)。make_sub_zip はその場に書くので、残りが空きを食って
    #   「空き 16GB 未満」で毎回見送りになる → 先に消す(評価していない途中のファイル。モデルは消してよい・台帳に 1 行)
    if [ -e "$ZIPS/sub_${leg}.zip" ]; then
      _sz=$(du -sh "$ZIPS/sub_${leg}.zip" | cut -f1); rm -f "$ZIPS/sub_${leg}.zip" "$ZIPS/sub_${leg}.zip.sha256" && s3_rm "zips/sub_${leg}.zip" && s3_rm "zips/sub_${leg}.zip.sha256" \
        && echo "$(date '+%F %T') rm $ZIPS/sub_${leg}.zip ($_sz) 理由: 印の無い zip(前回の途中)。作り直す" >> "$P/deletion_ledger.txt" \
        && echo "  前回の途中の zip を消した: $ZIPS/sub_${leg}.zip($_sz)"
    fi
    # ★ 1レッグの失敗でチェーン全体を殺さない(夜間の自律運転で全部止まる)
    if ! bash "$KIT/oft_gpu/make_sub_zip.sh" "$SOUP" "$ZIPS/sub_${leg}.zip"; then
      echo "★ zip 失敗 → $leg をスキップして次のレッグへ"; rm -rf "$SOUP"; continue
    fi
    stamp "s30_${leg}_soup"; persist
  fi
  # ★ zipができたらsoupは即捨てる。tier1のevaluate.shは提出zipを /tmp(=/) に15GB展開する
  #   ため、soupを持ったままだと 定常40G+soup15G+/tmp15G=70G>65G で / が溢れる(実測3敗目)。
  #   tier2評価は後段の soup_from_zip が zip から展開する=提出ビットそのものを測る。
  rm -rf "$SOUP"
  case $leg in
    t3)  tier1 "sub_t3" track3;  soup_from_zip t3;  t3_eval "$SOUP" t3soup ;;
    t3m) tier1 "sub_t3m" track3; soup_from_zip t3m; t3_eval "$SOUP" t3msoup ;;
    x52) tier1 "sub_x52" track1; tier1 "sub_x52" track2
         soup_from_zip x52
         t12_eval "$SOUP" x52_t2 t2_tasks.txt 40
         t12_eval "$SOUP" x52_t1 t1_tasks.txt 20 ;;
    t1)  tier1 "sub_t1" track1;  soup_from_zip t1;  t12_eval "$SOUP" t1soup_t1 t1_tasks.txt 20 ;;
    t1b) tier1 "sub_t1b" track1; soup_from_zip t1b; t12_eval "$SOUP" t1bsoup_t1 t1_tasks.txt 20 ;;
    t2)  tier1 "sub_t2" track2;  soup_from_zip t2;  t12_eval "$SOUP" t2soup_t2 t2_tasks.txt 40 ;;
    f5)  tier1 "sub_f5" track1; tier1 "sub_f5" track2
         soup_from_zip f5
         t12_eval "$SOUP" f5_t2 t2_tasks.txt 40
         t12_eval "$SOUP" f5_t1 t1_tasks.txt 20 ;;
    d18) tier1 "sub_d18" track1; tier1 "sub_d18" track2
         soup_from_zip d18
         t12_eval "$SOUP" d18_t2 t2_tasks.txt 40
         t12_eval "$SOUP" d18_t1 t1_tasks.txt 20 ;;
    t3b) tier1 "sub_t3b" track3; soup_from_zip t3b; t3_eval "$SOUP" t3bsoup ;;
    t3f) tier1 "sub_t3f" track3; soup_from_zip t3f; t3_eval "$SOUP" t3fsoup ;;
    t3fb) tier1 "sub_t3fb" track3; soup_from_zip t3fb; t3_eval "$SOUP" t3fbsoup ;;
    t2b) tier1 "sub_t2b" track2; soup_from_zip t2b; t12_eval "$SOUP" t2bsoup_t2 t2_tasks.txt 40 ;;
    f5b) tier1 "sub_f5b" track1; tier1 "sub_f5b" track2
         soup_from_zip f5b
         t12_eval "$SOUP" f5b_t2 t2_tasks.txt 40
         t12_eval "$SOUP" f5b_t1 t1_tasks.txt 20 ;;
    # R2(09/20): 物差しは t2 40×4 / t1_ruler 90×4(seed 200〜、Mac/Pod と一致)。T1 特化は t1r だけ、T2 特化は t2 だけ
    r2t1|r2t1eb) tier1 "sub_$leg" track1; soup_from_zip "$leg"; t12_eval "$SOUP" ${leg}_t1r t1_ruler_tasks.txt 90; l90b_eval "$SOUP" ${leg}_l90b
          r2_zip_policy "$leg" "" ${leg}_t1r ;;
    r2t2|r2t2eb) tier1 "sub_$leg" track2; soup_from_zip "$leg"; t12_eval "$SOUP" ${leg}_t2 t2_tasks.txt 40; l90b_eval "$SOUP" ${leg}_l90b
          r2_zip_policy "$leg" ${leg}_t2 "" ;;
    # ★ 09/30 最初の組(本命 1 エポックの配合を決める 4 本)は評価レーンが律速(1 本 ≈ 6.6h > 学習 5.3h)。判定に使わない評価を飛ばす:
    #   公式 tier1 は診断だけのレッグ(R2_TIER1_SKIP)で飛ばす(zip は方針どおり残すので後から測れる)、l90b は LIBERO-90 の判定に使わない
    #   レッグ(R2_L90B_SKIP)で飛ばす。空にすれば従来どおり全部(例 R2_TIER1_SKIP= )
    r2*)  case " ${R2_TIER1_SKIP-r2main r2no90 r2nohr r2no90nohr r2ris r2fromr1 r2r1mix r2pionly r2uni r2lang r2laux r2lcon r2mode r2t1 r2t2} " in
            *" $leg "*) echo "(tier1 は飛ばす: $leg は診断だけ。zip は方針で残す)";;
            *) tier1 "sub_$leg" track1; tier1 "sub_$leg" track2;;
          esac
          soup_from_zip "$leg"
          t12_eval "$SOUP" ${leg}_t2 t2_tasks.txt 40
          t12_eval "$SOUP" ${leg}_t1r t1_ruler_tasks.txt 90
          case " ${R2_L90B_SKIP-} " in
            *" $leg "*) echo "(l90b は飛ばす: $leg の判定に使わない)";;
            *) l90b_eval "$SOUP" ${leg}_l90b;;   # ★ 09/30 LIBERO-90 を入れるか(r2main vs r2no90)を決める物差し
          esac
          r2_zip_policy "$leg" ${leg}_t2 ${leg}_t1r ;;
  esac
  rm -rf "$ROOT/model_${leg}" "$ROOT/tmp_unzip_$leg"   # zip がビットの正本。/ を空ける
done
if [ "$LANE" = train ]; then
  # ★ 09/30(点検 4 回目): r2eb の zip・公式 tier1・物差しは評価レーンだけが作る(学習レーンは作らない)
  _ebs=""; for _e in r2eb r2t1eb r2t2eb; do has $_e && _ebs="$_ebs $_e"; done
  [ -n "$_ebs" ] && say "★ 本命(${_ebs# })の zip・公式 tier1・物差しは評価レーン(LANE=eval LEGS=\"${_ebs# }\")が作る。最初の組の評価レーンが終わってから起動する(port 8100 は 1 本だけ)"
  rm -f "$ROOT/.train_pending"   # 評価レーンが並列を増やせるように(t12_eval の EVAL_PAR_IDLE)
  say "学習レーン完了(評価・集計は eval レーン)"; gpu_hours; exit 0
fi

# ===== s70: 推論ノブ A/B (F6/F7。soup 基準・T2 セット・paired) =====
if [ "${RUN_AB:-1}" = 1 ] && [ -z "${SKIP_BASE:-}" ]; then   # ★ 09/30: baseline が無ければ飛ばす(以前は無いモデルでサーバを 3 回起こして失敗を並べていた)
  t12_eval "$ROOT/model_baseline" soup_t2_sm2 t2_tasks.txt 40 PARC_SMOOTH_K=2
  t12_eval "$ROOT/model_baseline" soup_t2_sm4 t2_tasks.txt 40 PARC_SMOOTH_K=4
  t12_eval "$ROOT/model_baseline" soup_t2_slow t2_tasks.txt 40 PARC_SLOWNEAR=0.98:0.6
fi

# ★ 10/01: 待ち時間に測りきれなかった途中 ckpt を集計の前に全部測る(評価レーンを空けない)
#   学習レーンの後片付け(印が消える)を最大 30 分待ってから(印が残る間は 18k ごとだけになる。本命の学習が始まっていれば 18k ごとのまま)
if [ "$LANE" = eval ]; then
  _w=0; while [ -e "$ROOT/.train_pending" ] && [ $_w -lt 180 ]; do sleep 10; _w=$((_w+1)); done
  _n=0; while [ $_n -lt 60 ] && { queue_eval_one || ckpt_eval_any; }; do _n=$((_n+1)); done
fi
# ===== s80: 集計 + 退避 =====
# ===== s75: 候補レッグを補助物差し(全基タスク)で測る(09/21) =====
# t2b = 50 基タスク×1 task(T2 の 4 カテゴリ輪番)、t1b = 37 基タスク×1 task(Background/Light)。物差し id・プールと重複なし。
# 主物差し(t2/t1r)は基タスク 28/18 種しか無いので、基タスクの穴で弱くないかを候補だけ確かめる(1 レッグ 200+148 本 ≈ 3h)。
if [ -s "$RES/zip_policy.txt" ] && [ "${RUN_B_RULER:-1}" = 1 ]; then
  for leg in $(awk '$4=="keep=1"{print $1}' "$RES/zip_policy.txt" | sort -u); do
    [ -s "$ZIPS/sub_${leg}.zip" ] || continue
    say "s75 補助物差し: $leg"
    soup_from_zip "$leg"
    case $leg in
      r2t1|r2t1eb) t12_eval "$SOUP" ${leg}_t1b t1b_tasks.txt 40 ;;
      r2t2|r2t2eb) t12_eval "$SOUP" ${leg}_t2b t2b_tasks.txt 40 ;;
      *)    t12_eval "$SOUP" ${leg}_t2b t2b_tasks.txt 40; t12_eval "$SOUP" ${leg}_t1b t1b_tasks.txt 40 ;;
    esac
    rm -rf "$ROOT/model_${leg}" "$ROOT/tmp_unzip_$leg"
  done
fi

say "s80 集計"
"$PY" "$KIT/oft_gpu/report.py" --res "$RES" --out "$RES/summary.md" || true
rm -f "$ST/hfup_results"; hf_up "$RES" "results"   # 小さいので毎回上書き
cat "$RES/summary.md" 2>/dev/null || true
persist
say "チェーン完了。結果: ~/data/parc/results / zip: ~/data/parc/zips (data-push 済み)"
gpu_hours