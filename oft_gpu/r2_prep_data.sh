#!/bin/bash
# R2 の学習データを学習の前に用意する(2026-09-30、ユーザーの指示)。
#
# kit の work/evalcfg/r2_manifest.json(Mac の work/make_r2_manifest.py が作る)に固定した HF の版を
# $P/pools_r2_<id>/ に取り直し、ファイル名とサイズを照合する(中身は oft_gpu/r2_prep_data.py)。
# 照合が通ると $P/pools_r2_<id>/READY に id を書く。box_chain.sh の R2 レッグは READY が今のマニフェストと
# 一致するときだけ配合・学習に進む。以前の $P/pools は分離前の版や 8 月の payload tar の版が混ざるので R2 では使わない。
#
# 使い方(Jupyter のセル。セル 1 で kit を取った後、チェーンの前に 1 回):
#   !bash /work/kit/oft_gpu/r2_prep_data.sh                       # 古いデータを消してから取得・照合
#   !R2_PREP_DELETE_OLD=0 bash /work/kit/oft_gpu/r2_prep_data.sh  # 消さずに調べるだけ(容量が足りなければ止まる)
# ★ 09/30 ユーザーの指示→ 既定で消す。消すのは取り直せる写しだけ:
#   $P/pools の R2 と同名のプール(+ .stale.*)、未選別の pool_lp / pool_lp_lang(lerobot から再生成できる)、
#   s01 が payload の tar から置いた旧プール(dpo_data pool_dagger pool_t3_f41 pool_t3_rev。payload の tar は HF から消えたが、
#   dpo_data は HF_DATA2_USER と Drive、pool_dagger / pool_t3_f41 / pool_t3_rev は HF_DATA_USER に写しがある)、
#   ★ 09/30(点検): pool_t3_scripted は写しがどこにも無い(payload の tar も HF も Drive の退避も)ので消さない(表示だけ)。
#   前のマニフェストの置き場 pools_r2_<別 id>(変わっていないプールは移してから)。
#   それ以外の $P/pools の中身は box で作った取り直せないデータかもしれないので消さずに表示だけする。
#   消したものは $P/deletion_ledger.txt に 1 行ずつ残す。data-pull は S3 から古いプールを戻すので、消した後は data-push する。
# 終了コード: 0 用意できた / 1 取得・照合の失敗(再実行で続き) / 2 容量不足 / 3 学習済みの R2 レッグの印がある
set -uo pipefail
P=${P:-$HOME/data/parc}; ST=$P/stamps; KIT=${KIT:-/work/kit}; ROOT=${ROOT:-/work}
MAN=${R2_MANIFEST:-$KIT/work/evalcfg/r2_manifest.json}
PYB=${PYBOOT:-$(command -v python3)}
HERE=$(cd "$(dirname "$0")" && pwd)
say() { echo "$(date '+%m/%d %H:%M') [r2_prep] $*"; }
free_gb() { df -Pk "$P" | awk 'NR==2 {print int($4 / 1048576)}'; }
[ -f "$MAN" ] || { say "★ マニフェストが無い: $MAN(kit を取り直すこと)"; exit 1; }
# 新しいインスタンスでは ~/data が空(トークンもここ)。box_chain と同じマーカーで初回だけ復元する
# ★ 09/30(点検 4 回目): pull が失敗しても印を付けて進んでいた(再開点・アダプタが欠けたまま学習し、次の push で S3 の再開点を上書きしうる)。
#   失敗したら印を付けずに止める。box_chain の両レーンと同時に来ても pull は 1 回(同じ錠)
mkdir -p "$ROOT"
if [ ! -f "$ROOT/.parc_pulled" ] && command -v parc-home-sync >/dev/null; then
  exec 6>"$ROOT/.pull.lock"; command -v flock >/dev/null && flock 6
  if [ ! -f "$ROOT/.parc_pulled" ]; then
    say "初回 data-pull で ~/data を復元"
    # ★ 09/30: 途中 ckpt(runs/)と zip は戻さない(S3 は溜まる一方。box_chain と同じ)
    # ★ 10/01: 出力(1 ファイル 1 行・約 2 万行)はセルに流さずログへ。セルに流すと表示が固まりカーネルが [*] のまま抜けなくなった
    say "  data-pull の出力は $HOME/data_pull.log へ"
    parc-home-sync data-pull --exclude "parc/runs/*" --exclude "parc/zips/*" >> "$HOME/data_pull.log" 2>&1; _rc=$?
    tail -2 "$HOME/data_pull.log" | cut -c1-200
    [ "$_rc" = 0 ] || { say "★ data-pull 失敗(rc=$_rc)。~/data が欠けたまま進まないよう止める(再実行で取り直す)"; exit 1; }
    touch "$ROOT/.parc_pulled"
  fi
  command -v flock >/dev/null && flock -u 6
fi
[ -f "$ROOT/.parc_pulled" ] || touch "$ROOT/.parc_pulled"   # parc-home-sync が無い環境(Mac の試験)
for t in .hf_token_data .hf_token_data2; do [ -s "$P/$t" ] || { say "★ トークンが無い: $P/$t"; exit 1; }; done
# ★ 09/30(点検): モデル用(HF_MODELS_USER)のトークンが無いと、アダプタ・途中 ckpt の HF 退避と途中 ckpt の評価(l90b の量の点)が黙って止まる
[ -s "$P/.hf_token_models" ] || say "★ 注意: $P/.hf_token_models が無い(アダプタ・途中 ckpt を HF へ上げられず、途中 ckpt の評価もしない)"
MID=$("$PYB" -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$MAN")
D=$P/pools_r2_$MID
mkdir -p "$D" "$ST"
if [ "$(cat "$D/READY" 2>/dev/null)" = "$MID" ]; then say "用意済み: $D(マニフェスト $MID)"; exit 0; fi

# ---- 学習済みの R2 レッグの印(s20_r2*)があれば止める: 古いデータで学習したアダプタを新しい配合の結果として扱わないように
old_train=$(ls "$ST" 2>/dev/null | grep -E "^s20_r2" || true)
if [ -n "$old_train" ] && [ "${R2_PREP_KEEP_TRAIN:-0}" != 1 ]; then
  say "★ R2 レッグの学習済みの印がある(前のデータで学習した可能性):"; echo "$old_train" | sed 's/^/    /'
  say "  学習し直すなら印を消す: rm -f $(echo "$old_train" | sed "s|^|$ST/|" | xargs)"
  say "  このまま残すなら R2_PREP_KEEP_TRAIN=1 を付けて再実行"
  exit 3
fi

# ---- 古い R2 用プールの写しと容量
names=$("$PYB" -c "import json,sys; m=json.load(open(sys.argv[1])); print(' '.join(n for r in m['repos'].values() for n in r['pools']))" "$MAN")
old=()
DEL=${R2_PREP_DELETE_OLD:-1}
for n in $names pool_lp pool_lp_lang dpo_data pool_dagger pool_t3_f41 pool_t3_rev; do
  for d in "$P/pools/$n" "$P/pools/$n".stale.*; do [ -e "$d" ] && old+=("$d"); done
done
[ -d "$P/pools/_dl" ] && old+=("$P/pools/_dl")   # 旧 r2_fetch_dir の取得途中の残り
# 上に当てはまらない $P/pools の中身(消さない。取り直せないデータかもしれない)
other=()
for d in "$P"/pools/*; do
  [ -e "$d" ] || continue
  hit=0; for o in ${old[@]+"${old[@]}"}; do [ "$d" = "$o" ] && hit=1; done
  case ${d##*/} in lp_src|lp_labels.csv|lp_episode_labels.csv|lp_lang_labels.csv|lp_jerk_cache.json) hit=1; old+=("$d");; esac   # pool_lp の再生成用の中間物
  [ $hit = 1 ] || other+=("$d")
done
[ ${#other[@]} -gt 0 ] && { say "消さずに残す $P/pools の中身(R2 では使わない。要らなければ手で消す):"; du -sh "${other[@]}" 2>/dev/null | sed 's/^/    /'; }
# (別のマニフェストの置き場 pools_r2_<別 id> は、変わっていないプールを移して使い回すので取得の後で片付ける)
need_gb=$("$PYB" "$HERE/r2_prep_data.py" need "$MAN" "$D") || { say "★ 照合の計算に失敗"; exit 1; }
say "マニフェスト $MID: 取得が要るのは ${need_gb} GB / ~/data の空き $(free_gb) GB"
if [ ${#old[@]} -gt 0 ]; then
  say "消す対象(取り直せる古いプールの写し、R2 では使わない):"
  du -sh "${old[@]}" 2>/dev/null | sed 's/^/    /'
  if [ "$DEL" = 1 ]; then
    for d in "${old[@]}"; do
      sz=$(du -sh "$d" 2>/dev/null | cut -f1)
      rm -rf "$d" && echo "$(date '+%F %T') r2_prep_data 削除 $d ($sz) 理由: 取り直せる古いプールの写し(正本は HF か payload、R2 はマニフェスト $MID で取り直す)" >> "$P/deletion_ledger.txt"
    done
    say "消した後の空き $(free_gb) GB(台帳 $P/deletion_ledger.txt)"
  fi
fi
if [ "$("$PYB" -c "import sys; print(int(float(sys.argv[1]) + 10 > int(sys.argv[2])))" "$need_gb" "$(free_gb)")" = 1 ]; then
  say "★ 容量が足りない(要 ${need_gb} GB + 余裕 10 GB > 空き $(free_gb) GB)"
  [ ${#old[@]} -gt 0 ] && [ "$DEL" != 1 ] && say "  上の古い写しを消すなら R2_PREP_DELETE_OLD=0 を外して再実行"
  say "  ~/data の大きいもの: $(du -sh "$P"/* "$P"/pools/* 2>/dev/null | sort -h | tail -6 | tr '\n' ' ')"
  exit 2
fi

# ---- 取得と照合(版はマニフェストに固定。途中で止まっても再実行すれば照合済みのプールは飛ばす)
T0=$(date +%s)
"$PYB" "$HERE/r2_prep_data.py" fetch "$MAN" "$D" "$P" || { say "★ 取得か照合に失敗(再実行で続きから)"; exit 1; }
# 別のマニフェストの置き場の残り(今のマニフェストと合わず移さなかったプール)
for d in "$P"/pools_r2_*; do
  [ -d "$d" ] && [ "$d" != "$D" ] || continue
  if [ "$DEL" = 1 ]; then
    sz=$(du -sh "$d" 2>/dev/null | cut -f1)
    rm -rf "$d" && echo "$(date '+%F %T') r2_prep_data 削除 $d ($sz) 理由: 前のマニフェストの置き場の残り(正本は HF、$MID に要るものは移し済み)" >> "$P/deletion_ledger.txt"
    say "前の置き場の残りを消した: $d ($sz)"
  else
    say "前の置き場の残り(使わない): $d ($(du -sh "$d" 2>/dev/null | cut -f1))。消すなら R2_PREP_DELETE_OLD=0 を外して再実行"
  fi
done
if [ -z "${R2_PREP_ONLY:-}" ]; then
  cp "$MAN" "$D/MANIFEST.json"; echo "$MID" > "$D/READY"
  say "R2_DATA_READY $MID: $D($(du -sh "$D" | cut -f1)、$(( ($(date +%s) - T0) / 60 )) 分)"
  # ★ 09/30(点検): 学習中に ~/data に増えるもの = アダプタ(AdamW 込み 3.1GiB)× レッグ数 + 再開点 3〜6GiB + 結果 1〜2GiB
  #   + 本命の zip 14.7GiB。最初の組(4 本)で約 22GiB、本命の zip まで入れて約 30GiB。足りなければ始める前に空ける
  fr=$(free_gb)
  if [ "$fr" -lt "${R2_PREP_MIN_FREE_GB:-30}" ]; then
    say "★ 取得後の ~/data の空きが ${fr} GB(学習中に約 22GB、本命の zip まで約 30GB 増える)。始める前に空けること"
    say "  ~/data の大きいもの: $(du -sh "$P"/* 2>/dev/null | sort -h | tail -8 | tr '\n' ' ')"
  else
    say "取得後の ~/data の空き ${fr} GB(学習中に約 22GB、本命の zip まで約 30GB 増える)"
  fi
  command -v parc-home-sync >/dev/null && say "永続化するなら: parc-home-sync data-push" || true
else
  say "試走(R2_PREP_ONLY=$R2_PREP_ONLY)なので READY は書かない"
fi
