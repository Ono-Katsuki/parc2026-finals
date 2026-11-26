#!/bin/bash
# R2 レッグ(2026-09-18 計画 records/2026-09-18/r2_plan.md)。box_chain.sh から source される。
#   データはサブアカウントの HF_DATA_USER/parc2026-data(ディレクトリ形式)。HF_DATA / HF_DATA_TOKEN(~/data/parc/.hf_token_data)で読む。
#   kit/重みは従来通り HF_PAYLOAD(メインアカウント)。
#   レッグ名(LEGS に列挙): r2rpi r2roft r2opi r2ooft r2main r2no90 r2t1 r2t2 r2ns r2longb r2rb
#   (09/30 r2no90 = r2main から LIBERO-90 を抜いた対照。r2main との対応比較で LIBERO-90 を入れるかを決める。R2_L90_SHARE で取り分)
#   (09/30 r2mode = r2main + 接近の向きの多数派だけ残す選抜(make_mix --mode-major)。r2main との対応比較。LEGS に r2mode があるときは
#    r2main / r2no90 / r2mode の 3 本で均等配合の上限を揃える(r2_pair_cap)= 違いは選抜だけ)
#   (09/30 最初の組の 4 本(r2main / r2no90 / r2nohr / r2mode)は rb プール(pool_mac_t12_rb / _pi_rb、物差しと同じ基タスクの Mac 収集)も入れる
#    (ユーザーの指示: 本命 1 エポックを勝ち筋の 36k の続きから rb 入りで回すため。物差しの絶対値は楽観側、4 本の比較は公平)
#   (09/30 r2t1 / r2t2 = r2main と同じデータを T1(背景・照明・初期姿勢)/ T2(初期姿勢・カメラ・ノイズ・物体配置)のカテゴリだけに絞った特化。
#    最初の組に足して 6 本(ユーザー)。自分のトラックの物差し(t1r / t2)で r2main と対応比較し、有意に上ならそのトラックは特化を出す)
#   (09/30 r2nohr = r2main から LIBERO-plus の人手再生(pool_hrep_lp / pool_hrep_ris / pool_hrep_ol / pool_shift_lp)を抜く。R2 当初の配合に近い。
#    本命 1 エポックに人手再生を入れるかを決める(ユーザーの指示)。上限は揃えない = 本数の差も込みで比べる)
#   (09/25 ユーザーの指示: 2×2 診断(各 18k、2.7h)を先に回し、π 源 vs OFT 源の結果で後続の配合を直せるようにする。r2longb は 15h なので最後、r2rb はその直後)
#   r2longb = r2rb と同じ配合を 72k step(LR 定数・データ順固定なので ckpt_36000 ≡ r2rb 36k。box_chain が ckpt_36000 を adapters/r2rb_s0 に書き出す)
#   配合は make_mix.py --leg bal(ソース別 stride 群)。cap を大きく max-dup 1 にすると「あるだけ全部、複製なし」。
export HF_DATA=${HF_DATA:-HF_DATA_USER/parc2026-data}
R2_STEPS=${R2_STEPS:-36000}; R2_STEPS_SMALL=${R2_STEPS_SMALL:-18000}
R2_ALLCATS="Background Textures,Light Conditions,Objects Layout,Robot Initial States,Sensor Noise,Camera Viewpoints,Language Instructions"
R2_T1CATS="Background Textures,Light Conditions,Robot Initial States"
R2_T2CATS="Robot Initial States,Camera Viewpoints,Sensor Noise,Objects Layout"
# ★ 09/30 摂動の組み合わせ(Composite、T3 向けの候補)は既定では入れない(ユーザーの指示)。
#   R2_USE_COMBO=1 で全カテゴリ・T2 に足す(その場合は make_r2_manifest.py の OPTIONAL にも組み合わせのプールを戻して上げ直す)
if [ "${R2_USE_COMBO:-0}" = 1 ]; then R2_ALLCATS="$R2_ALLCATS,Composite"; R2_T2CATS="$R2_T2CATS,Composite"; fi

# ★ 09/30 本命(1 エポックの続き): r2eb = 診断の勝ち筋(R2_EPOCH_FROM、box_chain が $P/r2eb_from.txt に固定)の続き、
#   r2t1eb / r2t2eb = トラック別の特化 r2t1 / r2t2 の続き(ユーザーの指示)。名前が *b なので run は永続側
is_eb() { case $1 in r2eb|r2t1eb|r2t2eb) return 0;; *) return 1;; esac; }
eb_src() { case $1 in r2eb) echo "${R2_EPOCH_FROM:-}";; r2t1eb) echo r2t1;; r2t2eb) echo r2t2;; esac; }
r2_token() { [ -n "${HF_DATA_TOKEN:-}" ] || { [ -s "$P/.hf_token_data" ] && export HF_DATA_TOKEN=$(cat "$P/.hf_token_data"); }; }
# ★ 09/29: Mac 収集プール(pool_mac_t12 / _pi / _rb / _pi_rb)は 2 つ目のデータアカウント HF_DATA2_USER/parc2026-data2 にある
#   (HF_DATA_USER は 98.6/100GB で 09/24 以降ここに切替。HF_DATA_USER の pool_mac_t12 は 22 ファイルの古い残骸)。トークンは $P/.hf_token_data2
export HF_DATA2=${HF_DATA2:-HF_DATA2_USER/parc2026-data2}
r2_token2() { [ -n "${HF_DATA2_TOKEN:-}" ] || { [ -s "$P/.hf_token_data2" ] && export HF_DATA2_TOKEN=$(cat "$P/.hf_token_data2"); }; }
# ★ 09/30: R2 の学習データはマニフェスト(kit の work/evalcfg/r2_manifest.json、Mac の work/make_r2_manifest.py が作る)で
#   HF の版とファイル名・サイズを固定し、oft_gpu/r2_prep_data.sh が $P/pools_r2_<id>/ に用意して照合したものだけを使う
#   (ユーザーの指示)。以前の r2_fetch_dir は「手元に下限本数以上あれば取り直さない」
#   判定で、分離(_unused)前の版や、s01 が payload の 8 月の tar から置いた pool_pi05 をそのまま使えてしまっていた。
#   別のマニフェストで作った配合・本数の控え(paircap)・jerk の控えも使わない(控えは R2_DATA の中に作り直す)。
r2_manifest() { echo "${R2_MANIFEST:-$KIT/work/evalcfg/r2_manifest.json}"; }
R2_OPTIONAL="pool_l90_ris pool_hrep_ris pool_shift_l90 pool_shift_lp pool_hrep_ol"; [ "${R2_USE_COMBO:-0}" = 1 ] && R2_OPTIONAL="$R2_OPTIONAL pool_combo_l90 pool_combo_lp"   # マニフェストにあれば使う(r2_srcs)。make_r2_manifest.py の OPTIONAL と揃える
r2_mid() { "$PYBOOT" -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$(r2_manifest)"; }
# ★ 09/29: pool_lp(人手 8,810〜14,347 本)と pool_lp_lang はどの HF リポにも無い(09/07 のクォータ整理で消えた)。
#   Runpod の u03 と同じく Sylvest/libero_plus_lerobot(LeRobot v2.1)から box 上で再生成する(変換 30〜60 分)。
#   元データは box 配布の ~/dataset(v2.1 形式の LIBERO-plus)にあればそれを、無ければ公開 HF から取る(15GB)。
r2_make_lp() {
  local LPSRC="" d
  # 本選 1 の残り(~/data/parc/pools/pool_lp)があれば再生成しない(8,000 npz 以上なら全量版とみなす)
  if [ ! -f "$DATA/pool_lp/LP_DONE" ] && [ "$(ls "$DATA/pool_lp"/*.npz 2>/dev/null | wc -l)" -ge 8000 ]; then
    echo "  pool_lp は既にある($(ls "$DATA/pool_lp"/*.npz | wc -l) npz)→ 再生成しない"; touch "$DATA/pool_lp/LP_DONE"
  fi
  if [ ! -f "$DATA/pool_lp_lang/LANG_DONE" ] && [ "$(ls "$DATA/pool_lp_lang"/*.npz 2>/dev/null | wc -l)" -ge 1000 ]; then
    touch "$DATA/pool_lp_lang/LANG_DONE"
  fi
  if [ ! -f "$DATA/pool_lp/LP_DONE" ]; then
    echo "  pool_lp を再生成(lp_to_npz)"
    "$PY" -c "import av, pyarrow, PIL" 2>/dev/null || { echo "  av/pyarrow を venv に入れる"; "$VENV/bin/pip" install -q av pyarrow || return 1; }
    for d in "$HOME"/dataset/v2.1/*libero_plus* "$HOME"/dataset/v2.1/*/libero_plus* "$HOME"/dataset/Sylvest/* "$HOME"/dataset/Sylvest "$DATA/lp_src"; do
      [ -f "$d/meta/info.json" ] && [ -d "$d/videos" ] && [ -d "$d/data" ] && { LPSRC=$d; break; }
    done
    if [ -z "$LPSRC" ]; then
      LPSRC=$DATA/lp_src; echo "  配布データに v2.1 形式が見当たらない → 公開 HF Sylvest/libero_plus_lerobot を $LPSRC へ(15GB)"
      "$PYBOOT" - "$LPSRC" <<'PY' || { echo "★ libero_plus_lerobot の取得失敗"; return 1; }
import sys
from huggingface_hub import snapshot_download
snapshot_download("Sylvest/libero_plus_lerobot", repo_type="dataset", local_dir=sys.argv[1])
PY
    fi
    echo "  lp_src: $LPSRC ($(du -sh "$LPSRC" 2>/dev/null | cut -f1))"
    rm -f "$KIT/work/libero_plus_lerobot"; ln -s "$LPSRC" "$KIT/work/libero_plus_lerobot"
    mkdir -p "$DATA/pool_lp"
    "$PY" "$KIT/work/lp_to_npz.py" --out "$DATA/pool_lp" --labels "$DATA/lp_labels.csv" --ep-labels "$DATA/lp_episode_labels.csv" \
      --workers "${LP_WORKERS:-12}" --min-free-gb 15 --max-out-gb 40 2>&1 | tee "$P/lp_to_npz.log" | grep -E "グループ|完了|★" | tail -5
    "$PY" - "$DATA/lp_episode_labels.csv" "$DATA/pool_lp" <<'PY' && touch "$DATA/pool_lp/LP_DONE"
import csv, sys, glob, os
rows = list(csv.DictReader(open(sys.argv[1]))); groups = {(r["stem"], r["category"]) for r in rows}
n = len(glob.glob(os.path.join(sys.argv[2], "*.npz"))); print(f"  pool_lp: {n} npz / 期待 {len(groups)} グループ / エピソード {len(rows)}")
if n < len(groups): raise SystemExit(f"★ 未変換 {len(groups)-n} グループ(lp_to_npz は既存を飛ばすので再実行で続き)")
PY
    [ -f "$DATA/pool_lp/LP_DONE" ] || return 1
  fi
  if [ ! -f "$DATA/pool_lp_lang/LANG_DONE" ]; then
    echo "  pool_lp_lang を生成(clean × 言い換え bddl)"
    PARC_LIBERO_PLUS="$LP" "$PY" "$KIT/work/make_lang_pool.py" --src "$DATA/pool_lp" --out "$DATA/pool_lp_lang" \
      --labels "$DATA/lp_lang_labels.csv" --per-task 40 --workers 8 2>&1 | tee "$P/make_lang_pool.log" | tail -3
    local n; n=$(ls "$DATA/pool_lp_lang"/*.npz 2>/dev/null | wc -l)
    [ "$n" -ge 1000 ] && touch "$DATA/pool_lp_lang/LANG_DONE" || { echo "★ pool_lp_lang が $n 本(< 1000)"; return 1; }
  fi
  echo "  pool_lp: $(ls "$DATA/pool_lp"/*.npz | wc -l) npz / pool_lp_lang: $(ls "$DATA/pool_lp_lang"/*.npz | wc -l) npz"
}
r2_fetch_all() {  # R2 のデータ(マニフェストで固定・照合済み)を決めて R2_DATA に。未用意なら r2_prep_data.sh を流す
  local man mid l; man=$(r2_manifest)
  [ -f "$man" ] || { echo "★ マニフェストが無い: $man"; return 1; }
  mid=$(r2_mid) || return 1
  export R2_DATA="$P/pools_r2_$mid"
  if [ "$(cat "$R2_DATA/READY" 2>/dev/null)" != "$mid" ]; then
    echo "  R2 のデータが未用意(マニフェスト $mid)→ r2_prep_data.sh(本来はチェーンの前にセルで流しておく)"
    P="$P" ROOT="$ROOT" KIT="$KIT" PYBOOT="$PYBOOT" R2_MANIFEST="$man" bash "$KIT/oft_gpu/r2_prep_data.sh" || return 1
  fi
  [ "$(cat "$R2_DATA/READY" 2>/dev/null)" = "$mid" ] || { echo "★ $R2_DATA が照合済みになっていない"; return 1; }
  # ★ 09/30(点検): READY は一度書くと以後は信じていた。data-pull が途中で切れた等でファイルが欠けても、make_mix は黙って小さい配合を作る
  #   (続きからの学習は n_main の違いで止まる)。毎回ファイル名とサイズを照合し直す(1.9 万ファイルの stat、数秒)。合わなければ取り直す
  #   (照合はプールごとの一致で見る。need の GB 表示は数ファイルの欠けを 0.0 に丸める)
  local chk; chk=$("$PYBOOT" "$KIT/oft_gpu/r2_prep_data.py" check "$man" "$R2_DATA" 2>&1)
  if [ "$(echo "$chk" | tail -1)" != "OK" ]; then
    echo "★ $R2_DATA が READY なのにマニフェストと合わない → r2_prep_data.sh で取り直す"; echo "$chk" | tail -6
    rm -f "$R2_DATA/READY"
    P="$P" ROOT="$ROOT" KIT="$KIT" PYBOOT="$PYBOOT" R2_MANIFEST="$man" bash "$KIT/oft_gpu/r2_prep_data.sh" || return 1
    [ "$(cat "$R2_DATA/READY" 2>/dev/null)" = "$mid" ] || { echo "★ $R2_DATA が照合済みになっていない"; return 1; }
  fi
  echo "  R2 のデータ: $R2_DATA(マニフェスト ${mid}、照合済み)"
  # 別のマニフェストで作った配合・本数の控えは作り直させる(stamp は永続側、/work は同じインスタンスなら残る)
  if [ "$(cat "$ROOT/.r2_manifest" 2>/dev/null)" != "$mid" ]; then
    for l in r2main r2no90 r2mode r2nohr r2no90nohr r2ris r2fromr1 r2r1mix r2pionly r2uni r2lang r2laux r2lcon r2eb r2t1eb r2t2eb r2rb r2longb r2ns r2t1 r2t2 r2t1c r2t2c r2dpo r2tsft r2tsel2 r2tmargin r2t3f r3t3 r3t3g r2rpi r2roft r2opi r2ooft r2servo; do
      rm -f "$ST/s10_$l"; rm -rf "$ROOT/data_$l" "$ROOT/task_meta_$l.json" "$ROOT/_dry_$l" "$ROOT/_dry_$l.json"
    done
    rm -f "$ROOT"/paircap_*.txt
    echo "$mid" > "$ROOT/.r2_manifest"
  fi
  # ★ 09/29: 未選別の pool_lp は配合から外した(make_mix)。R2_USE_LP=1 のときだけ box で再生成する($DATA 側、マニフェスト外)
  if [ "${R2_USE_LP:-0}" = 1 ]; then r2_make_lp || echo "(★ pool_lp/pool_lp_lang の再生成失敗)"; fi
  return 0
}
r2_srcs() {  # レッグ → --sources(R2_DATA の照合済みプール。無いものは r2_check_srcs が止める)
  local leg=$1 list=""
  case $leg in
    # ★ 09/30 r2t1 / r2t2(トラック別の特化、ユーザーの指示)は r2main と同じ取り込み元を
    #   トラックのカテゴリだけに絞る(r2_mix の --cats。上限は揃えない = そのカテゴリにあるだけ)。09/18 の一覧は rb・rp 3 プール・t2boost が抜けていた
    r2main|r2mode|r2t1|r2t2|r2ris|r2r1mix|r2uni) list="pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;
    # ★ 09/30 r2nohr: LIBERO-plus の人手再生を抜く(任意プールの pool_hrep_ris / pool_hrep_ol / pool_shift_lp も下で抜く)
    r2nohr) list="pool_pi05 pool_oft pool_t2boost pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;
    # ★ 09/30 r2no90: r2main から LIBERO-90 を抜いた対照(ユーザーの指示)。配合も --l90-share 0
    r2no90) list="pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;
    # ★ 10/01 r2no90nohr: LIBERO-90 も LIBERO-plus の人手再生も抜く(R1 の配合に最も近い)。ユーザーの指示。
    #   r2no90 と比べて人手再生の効き、R1 と比べて残りの追加データ・配合比の効きを見る。上限は揃えない(r2nohr と同じ)
    r2no90nohr) list="pool_pi05 pool_oft pool_t2boost pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;
    r2rb|r2longb) list="pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_fast_struct pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_mac_t12_rb pool_mac_t12_pi_rb pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;   # r2main + rb(物差しと基タスクを共有するので物差しの数値は楽観側。r2main との差 = 被覆の効き)
    # ★ servo 短縮版(pool_servo_*)は学習から外す(09/24: 公式 jerk 5 倍・並進飽和 30%・回転 10σ超、ユーザー判断)
    r2ns)   list="pool_pi05 pool_oft pool_t2boost pool_hrep_lp pool_l90_replay pool_l90_replay_ol pool_mac_t12 pool_mac_t12_pi pool_fast_t12 pool_self_oft pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_ris pool_kick_background pool_rp_oft_objects pool_rp_pi_objects pool_rp_oft_camera pool_rp_oft_noise pool_rp_pi_noise";;
    # ★ 10/02 r2pionly(ユーザーの指示): π 産のプールだけ(r2rpi/r2opi の π 源 + rp の π 2 つ)を
    #   r2main と同じ均等配合で。r2r1mix で RIS が戻らなかった(比率では説明できない)ので、R1 の強さが「π 産のデータ」由来かを切り分ける
    r2pionly) list="pool_pi05 pool_mac_t12_pi pool_mac_t12_pi_rb pool_kick_ris pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_background pool_rp_pi_objects pool_rp_pi_noise";;
    # ★ 10/04 r2t1c / r2t2c(ユーザーの指示):
    #   R1 と同じく少なく濃く(総数 7,000 本・27k step で 1 周強)。土台は「進みながら戻す」RIS(π 教師・π 自身・R1 自身・キック)、
    #   人手の RIS 再生(寄せ+再生、4 割が標準姿勢へ戻る)と LIBERO-90 は入れない。人手再生は無害なので見え方の幅として残す
    #   ★ 10/04 追記(ユーザーの指示): LIBERO-90 の人手再生を上乗せ(総数 8,000・
    #   LIBERO-90 は視覚系と配置で約 2 割 → LIBERO-plus は約 7,000 のまま)。LIBERO-90 の RIS 再生(寄せ+再生)は LIBERO-10 と同じ部屋で
    #   RIS の戻り方が食い違うので入れない。言葉の手本(籠の lorig + lswap、posX/posY は無し)は r2_mix で lang グループとして上乗せ
    r2t1c)  list="pool_pi05 pool_mac_t12 pool_mac_t12_rb pool_mac_t12_pi pool_mac_t12_pi_rb pool_kick_ris pool_kick_background pool_hrep_lp pool_l90_replay";;
    r2t2c)  list="pool_pi05 pool_mac_t12 pool_mac_t12_rb pool_mac_t12_pi pool_mac_t12_pi_rb pool_kick_ris pool_kick_camera pool_kick_noise pool_kick_objects pool_rp_pi_objects pool_rp_pi_noise pool_hrep_lp pool_hrep_ol pool_shift_lp pool_l90_replay pool_l90_replay_ol";;
    r2rpi)  list="pool_pi05 pool_mac_t12_pi pool_mac_t12_pi_rb pool_kick_ris";;
    r2roft) list="pool_mac_t12 pool_mac_t12_rb pool_self_oft pool_oft";;
    r2opi)  list="pool_pi05 pool_mac_t12_pi pool_mac_t12_pi_rb pool_kick_camera pool_kick_noise pool_kick_objects pool_kick_background pool_rp_pi_objects";;
    r2ooft) list="pool_mac_t12 pool_mac_t12_rb pool_oft pool_rp_oft_objects";;
    r2test) list="pool_t2boost pool_fast_t12";;   # 配線の試験用(Mac で r2_prep_data の試走と組で使う)
  esac
  [ "${R2_USE_LP:-0}" = 1 ] && case $leg in r2main|r2rb|r2longb|r2ns|r2t1) list="$list pool_lp";; esac
  [ "${R2_LIST_ONLY:-0}" = 1 ] && { echo "$list"; return 0; }
  # ★ 09/30: 任意のプール(RIS の寄せ+再生)。マニフェストに入っていれば RIS を含むレッグに足す(無くても止めない)
  case $leg in r2main|r2mode|r2rb|r2longb|r2ns|r2t1|r2t2|r2ris|r2r1mix|r2uni) list="$list $R2_OPTIONAL";;
               r2nohr) list="$list $(echo $R2_OPTIONAL | tr ' ' '\n' | grep -v -E '^(pool_hrep_ris|pool_hrep_ol|pool_shift_lp)$' | xargs)";;
               r2no90) list="$list $(echo $R2_OPTIONAL | tr ' ' '\n' | grep -v _l90 | xargs)";;
               r2no90nohr) list="$list $(echo $R2_OPTIONAL | tr ' ' '\n' | grep -v _l90 | grep -v -E '^(pool_hrep_ris|pool_hrep_ol|pool_shift_lp)$' | xargs)";; esac
  local out="" p; for p in $list; do
    if [ "$p" = pool_lp ]; then [ -d "$DATA/$p" ] && out="$out,$DATA/$p"; else [ -d "$R2_DATA/$p" ] && out="$out,$R2_DATA/$p"; fi
  done; echo "${out#,}"
}
r2_check_srcs() {  # r2_check_srcs <leg>: 取り込み元が全部揃っているか(以前は無いプールを黙って飛ばして学習していた)
  local leg=$1 p miss=""
  for p in $(R2_LIST_ONLY=1 r2_srcs "$leg"); do
    if [ "$p" = pool_lp ]; then [ -d "$DATA/$p" ] || miss="$miss $p"; else [ -d "$R2_DATA/$p" ] || miss="$miss $p"; fi
  done
  [ -z "$miss" ] || { echo "★ $leg の取り込み元が無い:$miss(R2_DATA=$R2_DATA)"; return 1; }
}
r2_pair_cap() {  # r2_pair_cap <legA> <legB> <cats> <cap> → 2×2 診断の対で本数を揃える: 両レッグの「均等配合の cap」の小さい方(09/25 ユーザーの指示)
  local A=$1 B=$2 cats=$3 cap=$4 l c
  local f="$ROOT/paircap_${A}_${B}.txt" m=$cap   # (同じ local 文の中では前の変数を参照できない)
  [ -s "$f" ] && { cat "$f"; return 0; }
  for l in $A $B; do
    c=$("$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "$cap" --max-dup 1 --task-cap "${R2_TASK_CAP:-0}" --cats "$cats" --cap-min-excl "Language Instructions|Composite" $( [ "$l" = r2mode ] && echo --mode-major ) \
        --sources "$(r2_srcs $l)" --jerk-cache "$R2_DATA/lp_jerk_cache.json" --l90-share "${R2_L90_SHARE:-0.25}" --tc "$KIT/work/evalcfg/tc.json" \
        --out "$ROOT/_dry_$l" --meta-out "$ROOT/_dry_$l.json" --dry 2>&1 | grep -o "→ cap=[0-9]*" | grep -o "[0-9]*$")
    [ -n "$c" ] && [ "$c" -lt "$m" ] && m=$c
    echo "(pair-cap $l: $c)" >&2
  done
  echo "$m" | tee "$f"
}
# ★ 10/04 r2t1c / r2t2c: 物の位置の答え(補助課題、annotate_replay の <pool>_objpos)を配合の各 npz の隣に同じ名前で並べる。
#   答えは Mac で付けた分だけ(R1 自身・π 自身。ユーザーの指示)。そのレッグの学習の直前に box_chain から呼ぶ
r2c_link_annot() {  # r2c_link_annot <leg>
  local leg=$1 g_ f_ b_ pl_ nm_ sc_ n_all=0 n_sc=0
  for g_ in "$ROOT/data_$leg"/*/; do
    for f_ in "$g_"*.npz; do
      [ -e "$f_" ] || continue
      case $f_ in *.objpos.npz) continue;; esac
      b_=$(basename "$f_" .npz); pl_=${b_%%__*}; nm_=${b_#*__}; n_all=$((n_all + 1))
      sc_="$R2_DATA/${pl_}_objpos/${nm_}.objpos.npz"
      [ -s "$sc_" ] && { ln -sfn "$sc_" "${g_}${b_}.objpos.npz"; n_sc=$((n_sc + 1)); }
    done
  done
  echo "  物の位置の答え($leg): $n_sc / $n_all ファイル($(ls -d "$R2_DATA"/*_objpos 2>/dev/null | xargs -n1 basename | tr '\n' ' '))"
}
r2_mix() {  # r2_mix <leg> → $ROOT/data_<leg>, task_meta_<leg>.json
  local leg=$1 cats cap=${R2_CAP:-100000} extra=""
  if [ "$leg" = r2longb ]; then   # 72k 版は r2rb と配合を共有(ckpt_36000 が r2rb 36k と同一になるように symlink)
    [ -d "$ROOT/data_r2rb" ] || { r2_mix r2rb || return 1; }; stamp "s10_r2rb"   # r2rb 側の s10 も済にして二重 mix を防ぐ
    ln -sfn "$ROOT/data_r2rb" "$ROOT/data_r2longb"; ln -sfn "$ROOT/task_meta_r2rb.json" "$ROOT/task_meta_r2longb.json"; return 0
  fi
  if is_eb "$leg"; then   # ★ 09/30 本命 1 エポック: 元のレッグ(eb_src)の配合そのもの(続きから学習するので n_main が違えば学習側が止める)
    local from; from=$(eb_src "$leg")
    [ -n "$from" ] || { echo "★ $leg の元のレッグが決まっていない(r2eb は R2_EPOCH_FROM)"; return 1; }
    [ -d "$ROOT/data_$from" ] || { r2_mix "$from" || return 1; stamp "s10_$from"; }
    ln -sfn "$ROOT/data_$from" "$ROOT/data_$leg"; ln -sfn "$ROOT/task_meta_$from.json" "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg = $from の配合(symlink)"; return 0
  fi
  # ★ 10/01 r2fromr1(ユーザーの指示): 配合は r2main そのもの(symlink)、出発点だけ R1(box_chain の leg_base)
  if [ "$leg" = r2fromr1 ]; then
    [ -d "$ROOT/data_r2main" ] || { r2_mix r2main || return 1; stamp "s10_r2main"; }
    ln -sfn "$ROOT/data_r2main" "$ROOT/data_$leg"; ln -sfn "$ROOT/task_meta_r2main.json" "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg = r2main の配合(symlink)、出発点は R1(公開ベース + f5rep ckpt_27000)"; return 0
  fi
  # ★ 10/02 r2lang / r2laux(ユーザーの指示):
  #   出発点は R1(box_chain の leg_base)。データ = R1 自身の成功例(pool_mac_t12 + _rb、OFT 産 stride 8)+ 籠の 4 種類の手本
  #   (pool_lang_swap = 元のまま / 指示の差し替え / 置き場所の入れ替え 2、人手デモの再生 stride 10、R2_LANG_DUP 倍)。均等配合はしない。
  #   r2laux は同じデータ(symlink)に物の位置の補助課題(box_chain の TRAIN_EXTRA --aux-weight)
  if [ "$leg" = r2laux ] || [ "$leg" = r2lcon ]; then   # r2lcon は同じデータ + ② 接触の予測(失敗フレームは学習側が注釈の別ファイルから足す)
    [ -d "$ROOT/data_r2lang" ] || { r2_mix r2lang || return 1; stamp "s10_r2lang"; }
    # ★ 10/02 カバー率(ユーザーの指示): LIBERO-90 の注釈付き再生(pool_l90_annot、補助課題だけ)を群 l90a で足す。
    #   R1 自身のデータは 40 基タスクの場面だけで、LIBERO-90/10 の物 4 種(白いボウル・木のトレイ・黄色の本・新しいサラダドレッシング)と約 20 場面が無い
    local dl=$ROOT/data_$leg
    rm -rf "$dl"; mkdir -p "$dl"
    ln -s "$ROOT/data_r2lang/own" "$dl/own"; ln -s "$ROOT/data_r2lang/lang" "$dl/lang"
    if [ -d "$R2_DATA/pool_l90_annot" ]; then
      ln -s "$R2_DATA/pool_l90_annot" "$dl/l90a"; echo '{"own": 8, "lang": 10, "l90a": 10}' > "$dl/GROUPS.json"
      echo "  配合 $leg = r2lang + LIBERO-90 の注釈(補助課題だけ、$(ls "$R2_DATA/pool_l90_annot" | grep -c '\.npz$') ファイル)+ 補助課題"
    else
      cp "$ROOT/data_r2lang/GROUPS.json" "$dl/GROUPS.json"; echo "  配合 $leg = r2lang と同じ(pool_l90_annot が無い)+ 補助課題"
    fi
    return 0
  fi
  # ★ 10/04 r2dpo(ユーザーの指示→ R1 から DPO): 行動の学習は R1 自身の成功例(own、stride 8)、DPO の対は
  #   work/dpo_pairs/contact_pairs.json(pool_mac_t12[_rb] の [プール, ファイル, エピソード, 時刻]、box_chain が --dpo-root $R2_DATA で渡す)
  if [ "$leg" = r2dpo ]; then
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    local dd=$ROOT/data_$leg p_ f_ n_own=0
    rm -rf "$dd"; mkdir -p "$dd/own"
    for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
      [ -d "$R2_DATA/$p_" ] || { [ "$p_" = pool_mac_t12_deep ] && continue; echo "★ $leg: $p_ が無い"; return 1; }
      for f_ in "$R2_DATA/$p_"/*.npz; do
        case $f_ in *.objpos.npz) continue;; esac
        ln -s "$f_" "$dd/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1))
      done
    done
    echo '{"own": 8}' > "$dd/GROUPS.json"
    echo "{}" > "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg: R1 自身の成功例 $n_own ファイル(stride 8)+ 先生の DPO 対(学習側、teacher_pairs.json)、出発点は R1"
    return 0
  fi
  # ★ 10/05 r2tsft(ユーザーの指示): R1 から、R1 自身の成功例(own、stride 8)+
  #   先生 v1 の成功例(teacher、kit の work/pool_teacher_sft、引き継いだ時点以降だけ、stride ${R2T_TSTRIDE:-2})。task_meta は空 = 間引き・倍率なし
  if [ "$leg" = r2tsft ]; then
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    [ -d "$KIT/work/pool_teacher_sft" ] || { echo "★ $leg: kit に work/pool_teacher_sft が無い"; return 1; }
    local dd=$ROOT/data_$leg p_ f_ n_own=0 n_t=0
    rm -rf "$dd"; mkdir -p "$dd/own" "$dd/teacher"
    for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
      [ -d "$R2_DATA/$p_" ] || { [ "$p_" = pool_mac_t12_deep ] && continue; echo "★ $leg: $p_ が無い"; return 1; }
      for f_ in "$R2_DATA/$p_"/*.npz; do
        case $f_ in *.objpos.npz) continue;; esac
        ln -s "$f_" "$dd/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1))
      done
    done
    for f_ in "$KIT/work/pool_teacher_sft"/*.npz; do
      ln -s "$f_" "$dd/teacher/$(basename "$f_")"; n_t=$((n_t + 1))
    done
    # ★ 10/05 ユーザーの指示: R2 の学習は毎回 T1(t1r 322 → 307 前後、p≈0.008)と
    #   籠の初期姿勢(RIS 27 → 20〜24)を落とす = R1 の元の学習データ(π の先生: RIS 3,428・照明 2,543 本が芯)の部分。
    #   R1 の元データ pool_pi05 を R2T_R1EVERY(既定 3)ファイルに 1 つ、stride 10(π のチャンク)で軽く復習させる(全体の 1 割前後)
    local n_r1=0 i_=0 grp="{\"own\": 8, \"teacher\": ${R2T_TSTRIDE:-2}}"
    if [ "${R2T_R1DATA:-1}" = 1 ] && [ -d "$R2_DATA/pool_pi05" ]; then
      mkdir -p "$dd/r1data"
      for f_ in "$R2_DATA/pool_pi05"/*.npz; do
        i_=$((i_ + 1)); [ $((i_ % ${R2T_R1EVERY:-3})) = 0 ] || continue
        ln -s "$f_" "$dd/r1data/$(basename "$f_")"; n_r1=$((n_r1 + 1))
      done
      grp="{\"own\": 8, \"teacher\": ${R2T_TSTRIDE:-2}, \"r1data\": 10}"
    fi
    echo "$grp" > "$dd/GROUPS.json"
    echo "{}" > "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg: R1 自身の成功例 $n_own ファイル(stride 8)+ 先生の成功例 $n_t 本(stride ${R2T_TSTRIDE:-2})+ R1 の元データ $n_r1 ファイル(stride 10)、出発点は R1"
    return 0
  fi
  # ★ 10/07 ラストラン(ユーザーの指示): r2tsft と同じ組み立て(own stride 8 + 先生 + R1 の元データ stride 10)で
  #   先生の手本だけを選ぶ。r2tsel2 = もとの R1 の失敗が大づかみ型の手本(r2tsel の 2,114 本)から、隙間の狭い 4 基タスク(cookie box 横・ramekin 横・
  #   plate と ramekin の間・SCENE6 マグ)の手本を外した一覧(kit の work/evalcfg/r2tsel2_files.txt)。r2tmargin = r2tsel2 + 余裕を残す先生の手本
  #   (kit の work/pool_teacher_margin、同じ 4 基タスク)。先生の間隔は R2T_TSTRIDE(r2tsel と同じ 2 で起動する)
  if [ "$leg" = r2tsel2 ] || [ "$leg" = r2tmargin ]; then
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    local lst=$KIT/work/evalcfg/r2tsel2_files.txt
    { [ -s "$lst" ] && [ -d "$KIT/work/pool_teacher_sft" ]; } || { echo "★ $leg: kit に $lst か work/pool_teacher_sft が無い"; return 1; }
    [ "$leg" = r2tsel2 ] || [ -d "$KIT/work/pool_teacher_margin" ] || { echo "★ $leg: kit に work/pool_teacher_margin が無い"; return 1; }
    local dd=$ROOT/data_$leg p_ f_ n_own=0 n_t=0 n_m=0 n_miss=0
    rm -rf "$dd"; mkdir -p "$dd/own" "$dd/teacher"
    for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
      [ -d "$R2_DATA/$p_" ] || { [ "$p_" = pool_mac_t12_deep ] && continue; echo "★ $leg: $p_ が無い"; return 1; }
      for f_ in "$R2_DATA/$p_"/*.npz; do
        case $f_ in *.objpos.npz) continue;; esac
        ln -s "$f_" "$dd/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1))
      done
    done
    while read -r f_; do
      [ -n "$f_" ] || continue
      if [ -f "$KIT/work/pool_teacher_sft/$f_" ]; then ln -s "$KIT/work/pool_teacher_sft/$f_" "$dd/teacher/$f_"; n_t=$((n_t + 1)); else n_miss=$((n_miss + 1)); fi
    done < "$lst"
    [ "$n_miss" = 0 ] || { echo "★ $leg: 一覧の $n_miss 本が kit の work/pool_teacher_sft に無い(kit の版違い)"; return 1; }
    if [ "$leg" = r2tmargin ]; then
      for f_ in "$KIT/work/pool_teacher_margin"/*.npz; do
        ln -s "$f_" "$dd/teacher/margin__$(basename "$f_")"; n_m=$((n_m + 1))
      done
      [ "$n_m" -gt 0 ] || { echo "★ $leg: work/pool_teacher_margin が空"; return 1; }
    fi
    local n_r1=0 i_=0 grp="{\"own\": 8, \"teacher\": ${R2T_TSTRIDE:-2}}"
    if [ "${R2T_R1DATA:-1}" = 1 ] && [ -d "$R2_DATA/pool_pi05" ]; then
      mkdir -p "$dd/r1data"
      for f_ in "$R2_DATA/pool_pi05"/*.npz; do
        i_=$((i_ + 1)); [ $((i_ % ${R2T_R1EVERY:-3})) = 0 ] || continue
        ln -s "$f_" "$dd/r1data/$(basename "$f_")"; n_r1=$((n_r1 + 1))
      done
      grp="{\"own\": 8, \"teacher\": ${R2T_TSTRIDE:-2}, \"r1data\": 10}"
    fi
    echo "$grp" > "$dd/GROUPS.json"
    echo "{}" > "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg: R1 自身の成功例 $n_own ファイル(stride 8)+ 先生の手本 $n_t 本(大づかみ型・隙間の狭い 4 基タスク抜き)+ 余裕の先生 $n_m 本(stride ${R2T_TSTRIDE:-2})+ R1 の元データ $n_r1 ファイル(stride 10)、出発点は R1"
    return 0
  fi
  # ★ 10/08 r2t3f = T3 のラストラン(ユーザーの指示)。R1 から、lr 1e-4(R2T3F_LR、R1 の T3 特化 t3oft の 59→72 の設定)。
  #   群と目標の割合(文献・過去の実測の点検 10/08、memory parc2026-t3-r2-literature):
  #     t3dom 50%  公式風の初期状態・見た目の変種の手本(HF_DATA2_USER pool_t3s・t3s2・t3v・t3v2、t3s2 は照明/背景+カメラ+ノイズを毎回全部)
  #     t3base 20% 素の見た目の手本(pool_t3x2・t3b・t3b2)
  #     t3lang 5%  言い換え(pool_t3lang、指示文だけ違う写し)
  #     fwd 25%    同じ場面の順方向の人手再生(R2_DATA の pool_l90_replay から kit の work/evalcfg/r2t3f_fwd_files.txt の 865 本)。
  #                逆向きと対になって指示文を読ませる + 元の能力を保つ(再生 20% 前後が最適という文献と合わせる)
  #   stride は群の成功エピソードの step 合計 ÷ 目標サンプル数。全体は R2T3F_PLAN step(既定 100k、×batch 4)で計算し、box で途中まで・Runpod で
  #   同じ配合のまま続ける(stride が step 数で変わると --resume の照合で止まるため)。真っ黒の手本は work/evalcfg/r2t3f_exclude.txt で除く。
  if [ "$leg" = r2t3f ]; then
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    local fl=$KIT/work/evalcfg/r2t3f_fwd_files.txt ex=$KIT/work/evalcfg/r2t3f_exclude.txt
    { [ -s "$fl" ] && [ -f "$ex" ]; } || { echo "★ r2t3f: kit に $fl か $ex が無い(kit の版違い)"; return 1; }
    [ -d "$R2_DATA/pool_l90_replay" ] || { echo "★ r2t3f: pool_l90_replay が無い"; return 1; }
    [ "${R2T3F_SKIP_FETCH:-0}" = 1 ] || r2_token2 || { echo "★ r2t3f: HF_DATA2_USER のトークン($P/.hf_token_data2)が無い"; return 1; }
    local T3=$ROOT/t3pools dd=$ROOT/data_$leg
    [ "${R2T3F_SKIP_FETCH:-0}" = 1 ] || HF_TOKEN="$HF_DATA2_TOKEN" "$PYBOOT" - "$T3" <<'PYT' || { echo "★ r2t3f: T3 の手本の取得・照合に失敗"; return 1; }
import os, sys
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["HF_TOKEN"]); R = "HF_DATA2_USER/parc2026-data2"
want = ["pool_t3s", "pool_t3s2", "pool_t3v", "pool_t3v2", "pool_t3x2", "pool_t3b", "pool_t3b2", "pool_t3lang"]
top = {f.path for f in api.list_repo_tree(R, repo_type="dataset")}
miss = [p for p in want if p not in top]
if miss:
    print("  ★ HF_DATA2_USER に無い:", miss, flush=True); raise SystemExit(1)
snapshot_download(R, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[p + "/*.npz" for p in want], local_dir=sys.argv[1], max_workers=16)
for p in want:
    hf = sum(1 for f in api.list_repo_tree(R, path_in_repo=p, repo_type="dataset") if f.path.endswith(".npz"))
    loc = len([f for f in os.listdir(f"{sys.argv[1]}/{p}") if f.endswith(".npz")])
    print(f"  {p}: HF {hf} / 取得 {loc} {'OK' if hf == loc else '★ 欠け'}", flush=True)
    if hf != loc: raise SystemExit(1)
PYT
    rm -rf "$dd"; mkdir -p "$dd"/{t3dom,t3base,t3lang,fwd}
    local p_ f_ b_ n_x=0 n_miss=0
    export LC_ALL=C.UTF-8   # ★ 並び(= n_main・配合)を box と Runpod で揃える
    for p_ in pool_t3s pool_t3s2 pool_t3v pool_t3v2 pool_t3x2 pool_t3b pool_t3b2; do
      case $p_ in pool_t3x2|pool_t3b|pool_t3b2) g_=t3base;; *) g_=t3dom;; esac
      for f_ in "$T3/$p_"/*.npz; do
        b_=$(basename "$f_"); grep -qxF "$p_/$b_" "$ex" && { n_x=$((n_x + 1)); continue; }
        ln -s "$f_" "$dd/$g_/${p_}__$b_"
      done
    done
    for f_ in "$T3/pool_t3lang"/*.npz; do   # 名前は <元プール>__<元ファイル>__L<k>.npz。元が除外なら写しも除く
      b_=$(basename "$f_"); o_=$(echo "$b_" | sed -E 's/__L[0-9]+\.npz$/.npz/; s/__/\//')
      grep -qxF "$o_" "$ex" && { n_x=$((n_x + 1)); continue; }
      ln -s "$f_" "$dd/t3lang/$b_"
    done
    while read -r b_; do
      [ -n "$b_" ] || continue
      if [ -f "$R2_DATA/pool_l90_replay/$b_" ]; then ln -s "$R2_DATA/pool_l90_replay/$b_" "$dd/fwd/$b_"; else n_miss=$((n_miss + 1)); fi
    done < "$fl"
    unset LC_ALL
    [ "$n_miss" = 0 ] || { echo "★ r2t3f: 順方向の一覧の $n_miss 本が pool_l90_replay に無い"; return 1; }
    "$PYBOOT" - "$dd" "${R2T3F_PLAN:-100000}" <<'PYG' || { echo "★ r2t3f: GROUPS の計算に失敗"; return 1; }
import json, sys, glob, zipfile, numpy as np
d, plan = sys.argv[1], int(sys.argv[2]); tot = plan * 4   # ★ --steps は micro-batch 数(batch 4)。サンプル = step × 4
frac = {"t3dom": 0.50, "t3base": 0.20, "t3lang": 0.05, "fwd": 0.25}
g = {}
for k, fr in frac.items():
    steps = n = 0
    for f in glob.glob(f"{d}/{k}/*.npz"):
        with zipfile.ZipFile(f) as z:
            m = json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
        steps += sum(int(e.get("steps", 0)) for e in m["episodes"] if e.get("success", True)); n += 1
    if n == 0:
        print(f"  ★ {k} が 0 本", flush=True); raise SystemExit(1)
    g[k] = max(1, round(steps / (fr * tot)))
    print(f"  {k:6s} {n:5d} ファイル・step 計 {steps:9,d} → stride {g[k]:2d} ≈ {steps / g[k] / 1000:6.1f}k サンプル(目標 {fr:.0%} = {fr * tot / 1000:.0f}k)", flush=True)
json.dump(g, open(f"{d}/GROUPS.json", "w"))
PYG
    echo "{}" > "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg: $(for g_ in t3dom t3base t3lang fwd; do printf '%s %s・' $g_ $(ls "$dd/$g_" | wc -l); done)除外 $n_x / GROUPS $(cat "$dd/GROUPS.json")、出発点は R1"
    return 0
  fi
  # ★ 10/20 r3t3 = R3 の T3(ユーザーの指示10/20: 出発点は R2 の T3 最終、新しい手本の群を 2〜3 割)。
  #   出発点 = R1 → r2t3f 63k → r2t3ft 9k の 2 段焼き(box_chain の t3r2base_prepare)の上に新しい LoRA、lr 5e-5(r2t3ft と同じ)。
  #   群(r2t3f の 4 群 + r2t3ft の s3 + 新しい手本):
  #     t3dom  pool_t3s・t3s2・t3s3・t3v・t3v2(公式風の init・見た目の変種)   t3base pool_t3x2・t3b・t3b2   t3lang pool_t3lang(言い換えの写し)
  #     fwd    r2t3f と同じ順方向の人手再生 865 本(R2_DATA の pool_l90_replay、kit の work/evalcfg/r2t3f_fwd_files.txt)
  #     t3new  10/19〜20 の手本 251 本(合成の組み合わせ pool_t3c1019・c1020、学習外 55 の pool_t3u1019・u1020・u1020h・u1020i)
  #   割合: t3new = R3T3_NEW_FRAC(既定 0.3)、残りを r2t3f の比 50:20:5:25 で分ける。stride は群の成功の step 合計 ÷ 目標サンプル数
  #   (R3T3_PLAN step × batch 4、既定 72k = 既定の 36k step で止めても同じ配合のまま 72k まで続けられる)。t3new が stride 1 でも目標の 8 割に
  #   届かなければ SELECT.json で全エピソードを m 倍にする。真っ黒の手本は r2t3f_exclude.txt で除く(s3 と新しいプールは品質点検で 0)。
  #   R2 のプールの切れた指示文(164 本、s3・言い換えを含む)はデータを書き換えず、学習の読み込みで直す(box_chain が r3* に PARC_INSTR_FIX を付ける)
  # ★ 10/30 r3t3g = r3t3 + 10/28〜29 の格子の手本(Mac の r3_gen_grid チェーン、8 プール 1,538 本、真っ黒の 14 本は外して HF_DATA2_USER へ)を t3new 群に。
  #   配合が A 型の 50 マスに 82% 偏っていた(records/2026-10-28/t3_grid_coverage.md)→ 広さ優先で t3new の割合の既定を 0.45 に
  if [ "$leg" = r3t3 ] || [ "$leg" = r3t3g ]; then
    local GRID=""; [ "$leg" = r3t3g ] && GRID="pool_t3g1028_p1a pool_t3g1028_p1b pool_t3g1028_p1d pool_t3g1028_p2a pool_t3g1028_p2b pool_t3g1028_p3a pool_t3g1028_p3b pool_t3art1028"
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    local fl=$KIT/work/evalcfg/r2t3f_fwd_files.txt ex=$KIT/work/evalcfg/r2t3f_exclude.txt
    { [ -s "$fl" ] && [ -f "$ex" ] && [ -s "$KIT/work/evalcfg/r3_instr_fix.json" ]; } || { echo "★ r3t3: kit に ${fl}・${ex}・r3_instr_fix.json のどれかが無い(kit の版違い)"; return 1; }
    [ -d "$R2_DATA/pool_l90_replay" ] || { echo "★ r3t3: pool_l90_replay が無い"; return 1; }
    [ "${R3T3_SKIP_FETCH:-0}" = 1 ] || r2_token2 || { echo "★ r3t3: HF_DATA2_USER のトークン($P/.hf_token_data2)が無い"; return 1; }
    local T3=$ROOT/t3pools dd=$ROOT/data_$leg
    [ "${R3T3_SKIP_FETCH:-0}" = 1 ] || HF_TOKEN="$HF_DATA2_TOKEN" "$PYBOOT" - "$T3" $GRID <<'PYT' || { echo "★ r3t3: T3 の手本の取得・照合に失敗"; return 1; }
import os, sys
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["HF_TOKEN"]); R = "HF_DATA2_USER/parc2026-data2"
want = ["pool_t3s", "pool_t3s2", "pool_t3s3", "pool_t3v", "pool_t3v2", "pool_t3x2", "pool_t3b", "pool_t3b2", "pool_t3lang",
        "pool_t3c1019", "pool_t3c1020", "pool_t3u1019", "pool_t3u1020", "pool_t3u1020h", "pool_t3u1020i"] + sys.argv[2:]   # r3t3g は格子の 8 プール
top = {f.path for f in api.list_repo_tree(R, repo_type="dataset")}
miss = [p for p in want if p not in top]
if miss:
    print("  ★ HF_DATA2_USER に無い:", miss, flush=True); raise SystemExit(1)
snapshot_download(R, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[p + "/*.npz" for p in want], local_dir=sys.argv[1], max_workers=16)
for p in want:
    hf = sum(1 for f in api.list_repo_tree(R, path_in_repo=p, repo_type="dataset") if f.path.endswith(".npz"))
    loc = len([f for f in os.listdir(f"{sys.argv[1]}/{p}") if f.endswith(".npz")])
    print(f"  {p}: HF {hf} / 取得 {loc} {'OK' if hf == loc else '★ 欠け'}", flush=True)
    if hf != loc: raise SystemExit(1)
PYT
    rm -rf "$dd"; mkdir -p "$dd"/{t3dom,t3base,t3lang,fwd,t3new}
    local p_ f_ b_ g_ o_ n_x=0 n_miss=0
    export LC_ALL=C.UTF-8   # ★ 並び(= n_main・配合)を起動し直しても揃える(続きからの学習は配合の一致を見る)
    for p_ in pool_t3s pool_t3s2 pool_t3s3 pool_t3v pool_t3v2 pool_t3x2 pool_t3b pool_t3b2 pool_t3c1019 pool_t3c1020 pool_t3u1019 pool_t3u1020 pool_t3u1020h pool_t3u1020i $GRID; do
      case $p_ in pool_t3x2|pool_t3b|pool_t3b2) g_=t3base;; pool_t3c1*|pool_t3u1*|pool_t3g1028_*|pool_t3art1028) g_=t3new;; *) g_=t3dom;; esac
      for f_ in "$T3/$p_"/*.npz; do
        b_=$(basename "$f_"); grep -qxF "$p_/$b_" "$ex" && { n_x=$((n_x + 1)); continue; }
        ln -s "$f_" "$dd/$g_/${p_}__$b_"
      done
    done
    for f_ in "$T3/pool_t3lang"/*.npz; do   # 名前は <元プール>__<元ファイル>__L<k>.npz。元が除外なら写しも除く
      b_=$(basename "$f_"); o_=$(echo "$b_" | sed -E 's/__L[0-9]+\.npz$/.npz/; s/__/\//')
      grep -qxF "$o_" "$ex" && { n_x=$((n_x + 1)); continue; }
      ln -s "$f_" "$dd/t3lang/$b_"
    done
    while read -r b_; do
      [ -n "$b_" ] || continue
      if [ -f "$R2_DATA/pool_l90_replay/$b_" ]; then ln -s "$R2_DATA/pool_l90_replay/$b_" "$dd/fwd/$b_"; else n_miss=$((n_miss + 1)); fi
    done < "$fl"
    unset LC_ALL
    [ "$n_miss" = 0 ] || { echo "★ r3t3: 順方向の一覧の $n_miss 本が pool_l90_replay に無い"; return 1; }
    local nf_def=0.3; [ "$leg" = r3t3g ] && nf_def=0.45
    "$PYBOOT" - "$dd" "${R3T3_PLAN:-72000}" "${R3T3_NEW_FRAC:-$nf_def}" <<'PYG' || { echo "★ r3t3: GROUPS の計算に失敗"; return 1; }
import json, sys, glob, math, os, zipfile, numpy as np
d, plan, nf = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); tot = plan * 4   # ★ --steps は micro-batch 数(batch 4)。サンプル = step × 4
frac = {k: v * (1 - nf) for k, v in {"t3dom": 0.50, "t3base": 0.20, "t3lang": 0.05, "fwd": 0.25}.items()}; frac["t3new"] = nf
g = {}
for k, fr in frac.items():
    steps = n = 0; sel = {}
    for f in sorted(glob.glob(f"{d}/{k}/*.npz")):
        with zipfile.ZipFile(f) as z:
            m = json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
        ok = [i for i, e in enumerate(m["episodes"]) if e.get("success", True)]
        steps += sum(int(m["episodes"][i].get("steps", 0)) for i in ok); n += 1; sel[os.path.basename(f)] = ok
    if n == 0:
        print(f"  ★ {k} が 0 本", flush=True); raise SystemExit(1)
    g[k] = max(1, round(steps / (fr * tot))); rep = 1
    if k == "t3new" and steps < 0.8 * fr * tot:   # stride 1 でも目標の 8 割に届かない → 全エピソードを rep 倍(SELECT.json、学習側が多重度として読む)
        rep = math.ceil(fr * tot / steps)
        json.dump({b: {str(i): rep for i in ok} for b, ok in sel.items()}, open(f"{d}/{k}/SELECT.json", "w"))
    print(f"  {k:6s} {n:5d} ファイル・step 計 {steps:9,d} → stride {g[k]:2d}{f' × {rep} 倍' if rep > 1 else ''} ≈ {steps * rep / g[k] / 1000:6.1f}k サンプル(目標 {fr:.1%} = {fr * tot / 1000:.0f}k)", flush=True)
json.dump(g, open(f"{d}/GROUPS.json", "w"))
PYG
    echo "{}" > "$ROOT/task_meta_$leg.json"
    echo "  配合 $leg: $(for g_ in t3dom t3base t3lang fwd t3new; do printf '%s %s・' $g_ $(ls "$dd/$g_" | grep -c '\.npz$'); done)除外 $n_x / GROUPS $(cat "$dd/GROUPS.json")、出発点は R2 の T3 最終(model_t3r2)"
    return 0
  fi
  if [ "$leg" = r2lang ]; then
    [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
    local dd=$ROOT/data_$leg p_ f_ n_own=0 n_lang=0
    rm -rf "$dd"; mkdir -p "$dd/own" "$dd/lang"
    local n_ann=0 sc_ n_p
    # ★ 10/02 夜(ユーザーの指示): R1 の深掘り(pool_mac_t12_deep、成否が分かれた 120 タスク × 別の配置 8 本)も R1 自身の例に入れる。
    #   成功は行動の学習に、失敗は r2lcon の ② 接触の予測(PARC_AUX_FAIL)に。マニフェストに無ければ飛ばす(他の 2 つは必須)
    for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
      if [ ! -d "$R2_DATA/$p_" ]; then
        [ "$p_" = pool_mac_t12_deep ] && { echo "  ($leg: pool_mac_t12_deep が無い → 深掘りなしで組む)"; continue; }
        echo "★ $leg: $p_ が無い"; return 1
      fi
      n_p=0
      for f_ in "$R2_DATA/$p_"/*.npz; do
        case $f_ in *.objpos.npz) continue;; esac
        ln -s "$f_" "$dd/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1)); n_p=$((n_p + 1))
        # ★ 10/02 物の位置の注釈(work/annotate_replay.py、pool_<名前>_objpos)があれば同じ名前で並べる(r2laux の補助課題が R1 自身の例にも効く)
        sc_="$R2_DATA/${p_}_objpos/$(basename "${f_%.npz}").objpos.npz"
        [ -s "$sc_" ] && { ln -s "$sc_" "$dd/own/${p_}__$(basename "${f_%.npz}").objpos.npz"; n_ann=$((n_ann + 1)); }
      done
      echo "  R1 自身の例 $p_: $n_p ファイル"
    done
    echo "  R1 自身の例の注釈: $n_ann / $n_own ファイル"
    [ -d "$R2_DATA/pool_lang_swap" ] || { echo "★ $leg: pool_lang_swap が無い(マニフェストに入っているか)"; return 1; }
    for f_ in "$R2_DATA/pool_lang_swap"/*.npz; do ln -s "$f_" "$dd/lang/$(basename "$f_")"; n_lang=$((n_lang + 1)); done
    "$PY" - "$dd/lang" "${R2_LANG_DUP:-3}" <<'PYS' || return 1
import json, sys, numpy as np
from pathlib import Path
d, k = Path(sys.argv[1]), int(sys.argv[2]); sel = {}; n = 0
for f in sorted(d.glob("*.npz")):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    sel[f.name] = {str(i): k for i, e in enumerate(m["episodes"]) if e.get("success")}; n += len(sel[f.name])
(d / "SELECT.json").write_text(json.dumps(sel)); print(f"  籠の手本: {len(sel)} ファイル {n} 本 × {k} 倍", flush=True)
PYS
    echo '{"own": 8, "lang": 10}' > "$dd/GROUPS.json"
    echo "  配合 $leg: R1 自身 $n_own ファイル(stride 8)+ 籠の手本 $n_lang ファイル(stride 10、${R2_LANG_DUP:-3} 倍)、出発点は R1"
    return 0
  fi
  [ -n "${R2_DATA:-}" ] || { echo "★ R2_DATA が未設定(r2_fetch_all が先)"; return 1; }
  r2_check_srcs "$leg" || return 1
  case $leg in r2rpi|r2roft) r2_check_srcs r2rpi && r2_check_srcs r2roft || return 1;;
               r2opi|r2ooft) r2_check_srcs r2opi && r2_check_srcs r2ooft || return 1;; esac   # 本数合わせの相手も
  case $leg in
    r2t1)  cats="$R2_T1CATS";;
    r2t2)  cats="$R2_T2CATS";;
    r2t1c) cats="$R2_T1CATS";;
    r2t2c) cats="$R2_T2CATS";;
    r2rpi|r2roft) cats="Robot Initial States"; cap=${R2_RIS_N:-1500};;
    r2opi|r2ooft) cats="Background Textures,Light Conditions,Objects Layout,Sensor Noise,Camera Viewpoints,Language Instructions"; cap=${R2_OTHER_N:-250};;
    *) cats="$R2_ALLCATS";;
  esac
  # 2×2 診断は π 源 vs OFT 源を「同じ本数」で比べる(量の差で結果が動かないように)
  case $leg in
    r2rpi|r2roft) cap=$(r2_pair_cap r2rpi r2roft "$cats" "$cap");;
    r2opi|r2ooft) cap=$(r2_pair_cap r2opi r2ooft "$cats" "$cap");;
    # ★ 09/30 r2mode と比べるときは r2main / r2no90 も同じ上限(r2mode は選抜で本数が減りうる。違いを選抜だけにする)
    r2main|r2no90|r2mode) has r2mode && { cap=$(r2_pair_cap r2main r2mode "$cats" "$cap") || return 1; };;
  esac
  [ "$leg" = r2mode ] && extra="$extra --mode-major"
  # ★ 10/04 r2t1c / r2t2c: R1 の比率に寄せた割合 × 総数 7,000、ジャークのふるいは無し(R1 にも無い)、RIS の後退する本は除外リストで抜く
  case $leg in r2t1c|r2t2c)
    local exf="$R2_DATA/ris_retreat_excl_$(cat "$ROOT/.r2_manifest" 2>/dev/null || echo none).json"
    if [ ! -s "$exf" ]; then
      "$PY" "$KIT/oft_gpu/ris_retreat_list.py" --data "$R2_DATA" --sources "pool_pi05,pool_mac_t12,pool_mac_t12_rb,pool_mac_t12_pi,pool_mac_t12_pi_rb,pool_kick_ris" \
        --out "$exf" 2>&1 | tee "$P/ris_retreat_$leg.txt"
      [ "${PIPESTATUS[0]}" = 0 ] && [ -s "$exf" ] || { echo "★ RIS の後退リストの作成に失敗($leg)"; return 1; }
    fi
    extra="$extra --jerk-drop 0 --total ${R2C_TOTAL:-7000} --exclude-eps $exf"   # LIBERO-plus の総数。LIBERO-90 は視覚系・配置に 2 割を上乗せ(約 +1,000)
    [ "$leg" = r2t1c ] && extra="$extra --cat-share ${R2C_T1_SHARE:-ris=0.45,light=0.30,bg=0.25}"
    [ "$leg" = r2t2c ] && extra="$extra --cat-share ${R2C_T2_SHARE:-ris=0.40,cam=0.20,noise=0.20,ol=0.20}";;
  esac
  # ★ 10/02 r2uni(ユーザーの指示): r2main と同じ取り込み元・均等配合で、
  #   カテゴリ×基タスクごとに接近のまっすぐさの下位 R2_DETOUR(既定 0.3)を落とし、向きの多数派(r2mode)もそろえる。出どころでは選ばない
  [ "$leg" = r2uni ] && extra="$extra --detour-drop ${R2_DETOUR:-0.3} --mode-major"
  # ★ 10/01 r2ris(ユーザーの指示): r2main と同じ取り込み元・同じ上限で、RIS だけ上限 × R2_RIS_MULT(既定 2)
  [ "$leg" = r2ris ] && extra="$extra --ris-mult ${R2_RIS_MULT:-2}"
  # ★ 10/01 r2r1mix(ユーザーの指示→ R1 の配合比を試す): R1(f5rep)の学習ログの配合表の比率。LIBERO-90 は各カテゴリに 1/3 を足す
  [ "$leg" = r2r1mix ] && extra="$extra --cat-share ${R2_CAT_SHARE:-ris=0.487,light=0.361,cam=0.047,ol=0.032,lang=0.027,bg=0.025,noise=0.022}"
  # ★ 09/30 配合の上限はマニフェスト × レッグごとに残し、作り直すときも同じにする(box の作業領域が消えても同じ配合 = 続きからの学習が合う)
  local capf="$P/mixcap/$(cat "$ROOT/.r2_manifest" 2>/dev/null || echo none)/$leg.txt"
  # ★ 10/01 r2ris は r2main と同じ上限から(違いを RIS の量だけにする)
  [ "$leg" = r2ris ] && [ ! -s "$capf" ] && [ -s "$(dirname "$capf")/r2main.txt" ] && { mkdir -p "$(dirname "$capf")"; cp "$(dirname "$capf")/r2main.txt" "$capf"; }
  [ -s "$capf" ] && { cap=$(cat "$capf"); echo "  上限は前回と同じ $cap($capf)"; }
  # ★ 09/30: pool_lp_lang は未選別の pool_lp(人手デモ、1mm 未確認)に言い換え文を付けた複製。pool_lp と同じく R2_USE_LP=1 のときだけ使う
  #   (以前は無条件で、box に古い pool_lp_lang が残っていると Language カテゴリに未選別データが入る経路だった)
  if [ "${R2_USE_LP:-0}" = 1 ]; then case $leg in r2main|r2mode|r2ns) extra="$extra --lang-pool $DATA/pool_lp_lang";; esac; fi
  # task-cap: 人手再生は 9 基タスクに 3 万本あるので、基タスク上限で構造的家族が配合を占有しないようにする(Mac dry-run: 上限なしだと human 85%)
  # 均等配合(09/25): カテゴリ上限を最少カテゴリ(Language を除く)に揃える。R2_CAP_MODE=all で従来の「あるだけ全部」
  # 基タスク上限は 0=自動(均等割の 2 倍 = max(2*ceil(cap/基タスク数),10))。易しい基タスクが cap を占有しないように(09/25 実測: 400 だと最大 114 本 vs 中央 40 本)
  # ★ 09/30 LIBERO-90 の取り分(既定 0.25。LIBERO-plus は抜いたときと同じ選び方、LIBERO-90 はその 1/3 を足す)。r2no90 は 0
  local l90s="${R2_L90_SHARE:-0.25}"; case $leg in r2no90|r2no90nohr|r2pionly) l90s=0;; r2t1c|r2t2c) l90s="${R2C_L90_SHARE:-0.2}";; esac
  local capmin=""; [ "${R2_CAP_MODE:-min}" = min ] && capmin="--cap-min-excl Language Instructions|Composite"
  "$PY" "$KIT/oft_gpu/make_mix.py" --leg bal --cap "$cap" --max-dup 1 --task-cap "${R2_TASK_CAP:-0}" --cats "$cats" ${capmin:+--cap-min-excl "Language Instructions|Composite"} \
    --sources "$(r2_srcs $leg)" $extra --jerk-cache "$R2_DATA/lp_jerk_cache.json" --l90-share "$l90s" \
    --tc "$KIT/work/evalcfg/tc.json" --out "$ROOT/data_$leg" --meta-out "$ROOT/task_meta_$leg.json" 2>&1 | tee "$P/mix_$leg.txt"
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "★ make_mix 失敗($leg rc=$rc)"; return "$rc"; }
  [ -s "$capf" ] || { mkdir -p "$(dirname "$capf")"; echo "$cap" > "$capf"; }
  # ★ 10/04 r2t1c / r2t2c: 言葉の手本(籠の元のまま lorig + 指示の差し替え lswap、トラックのカテゴリの分、物差しの id は除く)を lang グループ(stride 10)で上乗せ
  case $leg in r2t1c|r2t2c)
    if [ "${R2C_LANG:-0}" = 1 ]; then   # ★ 10/04 既定オフ(ユーザーの指示→ 物の位置の補助課題で)
      [ -d "$R2_DATA/pool_lang_swap" ] || { echo "★ $leg: pool_lang_swap が無い(マニフェストに入っているか)"; return 1; }
      rm -rf "$ROOT/data_$leg/lang"; mkdir -p "$ROOT/data_$leg/lang"
      "$PY" - "$R2_DATA/pool_lang_swap" "$ROOT/data_$leg" "$cats" "$KIT/work/evalcfg" "${R2C_LANG_N:-400}" <<'PYS' || return 1
import json, os, sys
from pathlib import Path
import numpy as np
src, dd, cats, ev, nmax = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3].split(",")), Path(sys.argv[4]), int(sys.argv[5])
RULER_FILES = ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt")   # make_mix と同じ
ruler = {l.strip() for f in RULER_FILES if (ev / f).exists() for l in open(ev / f) if l.strip()}
# ★ 中心のデータを薄めないよう nmax 本(既定 400 ≈ 5%)に抑える: ファイルあたり 1 本、lorig と lswap を交互に
cand = {"lorig": [], "lswap": []}; nr = 0
for f in sorted(src.glob("*.npz")):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    if m.get("lang_pair") not in ("lorig", "lswap") or m.get("category") not in cats:
        continue
    if m.get("scene_task") in ruler or m.get("task_id") in ruler:
        nr += 1; continue
    ok = [i for i, e in enumerate(m.get("episodes", [])) if e.get("success")]
    if ok:
        cand[m["lang_pair"]].append((f, ok[0]))
pick = [x for pair in zip(cand["lorig"], cand["lswap"]) for x in pair][:nmax]
sel, n = {}, 0
for f, i in pick:
    if f.name not in sel:
        os.symlink(f, dd / "lang" / f.name); sel[f.name] = {}
    sel[f.name][str(i)] = 1; n += 1
(dd / "lang" / "SELECT.json").write_text(json.dumps(sel))
g = json.loads((dd / "GROUPS.json").read_text()); g["lang"] = 10; (dd / "GROUPS.json").write_text(json.dumps(g))
print(f"  言葉の手本(lorig {len(cand['lorig'])}・lswap {len(cand['lswap'])} 候補、{len(cats)} カテゴリ): {n} 本を lang グループで上乗せ(上限 {nmax}、物差しの id で除外 {nr})", flush=True)
PYS
    fi;;
  esac
  echo "  配合 $leg: マニフェスト $(cat "$ROOT/.r2_manifest" 2>/dev/null) のデータ($R2_DATA)"
}
