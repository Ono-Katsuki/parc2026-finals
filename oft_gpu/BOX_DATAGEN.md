# box だけで R2 の「効いたデータ」を作る手順(2026-10-11 時点)

対象: 運営 box(RTX PRO 6000 96GB / Jupyter 端末 / 12h で必ず停止 / `/work` は起動ごとに空)だけを持つ人。Mac は無い前提。
効いたデータは 2 系統: **T3 = t3s3 型の手本(r2t3f → r2t3ft)**、**T2 = 賢い先生の手本(r2t1sel = r2tsel2 の RIS/背景/照明だけ)**。
表記: 「Linux 実績」= Runpod(Linux + EGL)で実際に完走したもの。「**未検証(Mac でのみ実行)**」= Linux で一度も回していないもの。

---
## 0) 前提と環境変数(Linux)

置き場(box_chain.sh / box_setup.sh と同じ):
| 物 | 場所 | 取り方 |
|---|---|---|
| kit(リポジトリの写し: oft/ oft_gpu/ finals_sub/ pipeline/ compe/ work/*.py work/evalcfg work/pool_teacher_sft …) | `/work/kit` | HF `katsukiono/parc2026-box` `code/kit.tar.zst` |
| LIBERO-plus コード / アセット(scenes が 263 個) | `/work/LIBERO-plus` | `code/libero_code.tar.zst` + `assets/libero_assets.tar.zst`(9.5GB) |
| 公式ハーネス(compe/t3 の接触の守り・pipeline) | `/work/finrepo` | `code/finrepo.tar.zst` |
| venv(torch cu130・mujoco 3.7.0・robosuite 1.4・hub 0.23.0・tokenizers 0.19) | `$HOME/venv_parc` | `bash /work/kit/oft_gpu/box_setup.sh`(描画ベンチまで通ること) |
| 永続(S3) | `~/data/parc` | `parc-home-sync data-push / data-pull` |

いちばん楽なのは学習レーンを起こすこと(`LANE=train ... bash /work/kit/oft_gpu/box_chain.sh`)。s01〜s03c が kit・LIBERO・finrepo・assets・venv・ImageMagick を全部用意する。データ生成だけなら同じことを手で:
```bash
export ROOT=/work KIT=/work/kit LP=/work/LIBERO-plus PY=$HOME/venv_parc/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
       __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PARC_LIBERO=$LP PARC_FIN=/work/finrepo MPLBACKEND=Agg PYTHONUNBUFFERED=1
# ★ teacher_x.py / make_init_synth.py は ~/dev/PARC2026_final を直書き(PARC_FIN を読まない)→ symlink 必須
mkdir -p ~/dev && ln -sfn /work/finrepo ~/dev/PARC2026_final
# ★ Sensor Noise の動きぶれ(_noise_1〜10)は ImageMagick 必須。box は既定で入っていない
$PY -m pip install -q Wand; sudo -n apt-get update -qq && sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libmagickwand-dev   # box_chain の s03c と同じ(/ 側なのでインスタンスごとに)
ls $LP/libero/libero/assets/scenes | wc -l    # 263 でなければ assets を取り直す(消える前科あり)
```
Mac 前提の置き換え表:
| Mac のスクリプト | Linux での値 |
|---|---|
| `MUJOCO_GL=glfw`(collect_dpo は既定 `cgl`) | `MUJOCO_GL=egl` + 上の EGL 変数。py 側は `setdefault` なので export すれば効く |
| `PYTHONPATH=$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre` | `PYTHONPATH=$LP:<作業ルート>`(作業ルート = work/ と pipeline/ compe/ oft/ を持つディレクトリ) |
| `./venv/bin/python` / `oft/venv/bin/python` | `$HOME/venv_parc/bin/python`(両方これ 1 本。fork transformers は `finals_sub/vendor` を PYTHONPATH で) |
| `MAGICK_HOME=/opt/homebrew` | 不要(apt の libmagickwand + pip の Wand) |
| zsh 構文(`${(s:,:)…}`・`${(j:,:)…}`・`read -rA`・`setopt nullglob`・`df -g`) | bash 版は pod1010/rp_t3data_1010.sh を写す(`IFS=, read -ra`・`df -Pk`) |
| `cat ~/.hf_token_data2` 等(Mac) | box: `~/data/parc/.hf_token`(main)・`~/data/parc/.hf_token_data`(HF_DATA_USER)・`~/data/parc/.hf_token_data2`(HF_DATA2_USER)。値は表示しない |

HF の置き場(読み書きに要るトークン): `katsukiono/parc2026-box`(main: kit・コード tar・アダプタ・結果)/ `HF_DATA2_USER/parc2026-data2`(data2: pool_mac_t12*・*_objpos・pool_l90_replay・pool_t3s/t3s2/t3s3/t3v/t3v2/t3x2/t3b/t3b2/t3lang)/ `HF_DATA_USER/parc2026-data`(data: pool_pi05)/ ベース `Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`(公開)。

sim の並列: 1 本 ≈ 1.5 コア・メモリ ≈ 4.5GB。`N=$(( $(nproc) - 2 ))` を上限に、`free -g` で 4.5GB×N が入るか先に見る(Runpod は N=16 で問題なし)。

---
## 1) T3 データ(t3s3 型) — **Linux 実績あり**(Runpod 10/10、16 並列、`oft_gpu/pod1010/rp_t3data_1010.sh`)

作り方: 運営と同じ作り方の初期状態(順方向の人手デモの終わり + 直立 + yaw 乱数)を `make_init_synth.py` で合成 → `teacher_x.py --vis --vis-force`(照明/背景 × カメラ × ノイズを毎回 3 つ重ね、離すまで)で手本。
入力(全部 `katsukiono/parc2026-box` の `code/t3data_1010.tar` に入っている。中身 = `work/*.py work/teacher/*.py work/teacher/synth_tasks_1008.txt work/teacher/hphase work/teacher/hphase_l90 work/t3x_base work/pool_human_l90 work/t3_train work/evalcfg oft/*.py work/f5rep27000_srv/model_weights/policy/dataset_statistics.json work/teacher/t3s3_run.sh`)。
**pipeline/ と compe/ は入っていない** → kit から symlink(入れ忘れで全課題 ModuleNotFoundError → 0 本、10/10 実際に踏んだ)。

```bash
D=/work/t3d; mkdir -p $D /work/logs
# t3data_1010.tar を hf_hub_download(katsukiono/parc2026-box, code/t3data_1010.tar, token=main)で取って:
tar xf t3data_1010.tar -C $D
for m in pipeline compe; do ln -sfn /work/kit/$m $D/$m; done
cd $D && export PYTHONPATH="$LP:$D" TV1_FF=1 TV1_TNOISE=0.05
# 環境が作れるかを先に 1 回(★ ENV_OK が出なければ先に進まない)
$PY -c "import sys; sys.argv=['x']; sys.path.insert(0,'work/teacher'); import teacher_x as TX; from pathlib import Path; TX.make_env(Path('work/t3_train/A_KITCHEN_SCENE1_put_the_black_bowl_on_the_plate.bddl')); print('ENV_OK')"
```
あとは `rp_t3data_1010.sh` の手順 2〜3 をそのまま(パスだけ `W=/work`・`PY=$HOME/venv_parc/bin/python`・`TOK` 行をトークンファイルに)。核心だけ抜くと:
```bash
N=16; IFS=, read -ra TA <<< "$(tr -d '\n' < work/teacher/synth_tasks_1008.txt)"    # 98 課題
S_INIT=470; S_TEACH=4800; OUT=work/pool_t3s4        # ★ 新しい種にする。t3s2=170〜/t3s3=370〜・3800〜 を使用済み、cond3 の物差しは 951
for i in $(seq 0 $((N-1))); do sub=(); for ((k=i;k<${#TA[@]};k+=N)); do sub+=("${TA[k]}"); done
  nice -n 5 $PY work/make_init_synth.py --bddl-dir work/t3_train --base-dir work/t3x_base --base-fallback work/t3x_base \
    --human work/pool_human_l90 --out work/t3x_init_synth4 --tasks "$(IFS=,; echo "${sub[*]}")" --n 12 --tries 250 \
    --seed $((S_INIT+i)) > /work/logs/init_$i.log 2>&1 & done; wait
NAMES=$(ls work/t3x_init_synth4/*.pruned_init | xargs -n1 basename | sed 's/\.pruned_init$//' | grep -vE 'drawer|microwave|wine_bottle' | paste -sd'|')
for i in $(seq 0 $((N-1))); do
  nice -n 5 $PY work/teacher/teacher_x.py --tasks work/t3_train --only "$NAMES" --mech "A|E" --exclude-bench /nonexistent \
    --inits 12 --vis --vis-force --init-dir work/t3x_init_synth4 --seed $((S_TEACH+i)) --shard $i/$N --out $OUT > /work/logs/tx_$i.log 2>&1 & done; wait
ls $OUT/*.npz | wc -l     # ★ 本数で判定(t3s3 は 301 本)。50 本未満なら完了にしない
```
実測(Runpod 16 並列): init 98 課題 × 12 = 約 1h40m(90 課題成功・✗ 8)、手本 71 課題 = 約 3h20m で **301 本**。drawer/microwave/wine_bottle は不可能族なので除外(memory「T3 の不可能族」)。
仕上げ: `upload_folder` で `HF_DATA2_USER/parc2026-data2` の `pool_t3s4/` へ(data2 トークン)→ 手元とHFの本数一致を確認(t3s3_run.sh 末尾の Python と同じ)。

---
## 2) T2 先生データ(r2tsel2 / r2t1sel) — **全工程 未検証(Mac でのみ実行)**

**まず: 再生成は不要なことが多い。** 学習に使った完成品 `work/pool_teacher_sft`(4,220 本)は kit に入っており、一覧 `work/evalcfg/r2tsel2_files.txt`(1,934)・`r2t1sel_files.txt`(1,343)も kit にある。box で学習するだけなら 5) へ。作り直す・足すときだけ以下。

流れ(Mac で回した順。入力はすべて `work/` 直下の相対パス):
| # | スクリプト | 入力 | 出力 |
|---|---|---|---|
| a | R1 の走行記録(3 の手順) | R1(f5rep ckpt_27000) | `work/pool_mac_t12` / `_rb` / `_deep`(成功も失敗も保存。先生は**失敗**を使う) |
| b | `work/annotate_replay.py --pools work/pool_X --out work/pool_X_objpos --shard k/N --workdir /tmp/annot_wd_k` | a | `pool_X_objpos/*.objpos.npz`(物の位置・接触 step・再生一致 ok)。**無いファイルは先生が黙って候補から外す** |
| c | `work/teacher/tv1_human.py --stems all --n 20` | `work/pool_human_lp40`(40 基タスクの人手デモ) | `work/teacher/hphase/<stem>.npz`(既存 31MB を同梱すれば不要) |
| d | `work/teacher/teacher_v1.py`(下の 5 回) | a+b+c、`work/evalcfg/{tc.json,unsolvable_base.txt,物差し}`、kit の `compe/` `pipeline/`、`work/rh_official*.py`、`oft/convert_data.py` | `work/teacher/v1_*/`(npz + summary_*.json) |
| e | `work/teacher/build_teacher_sft.py --dirs work/teacher/v1_col2,work/teacher/v1_full2,work/teacher/v1_kin,work/teacher/v1_kin2,work/teacher/v1_art --out-pool work/pool_teacher_sft` | d、`hphase`、a(長さの上限)、dataset_statistics.json | `work/pool_teacher_sft/<run>__<pool>__…npz` + `work/dpo_pairs/teacher_pairs_v1.json`。★既定の出力先は**消してから書く**。別プールは必ず `--out-pool` |
| f | `work/teacher/teacher_src_class_mac.py`(引数なし、リポジトリ直下で) | e、a の成功 | `work/teacher/teacher_src_class_mac.json`(大づかみ coarse / 数 mm fine) |
| g | `work/teacher/make_r2tsel2_list.py` | e、f | `work/evalcfg/r2tsel2_files.txt`(coarse から隙間の狭い 4 基タスクを外す)・`tight_bases.txt` |
| h | r2t1sel = g の一覧のうち meta.category が RIS/背景/照明のもの(スクリプト無し。下の 1 行で 1,343 本と完全一致を確認済み) | g | `work/evalcfg/r2t1sel_files.txt` |
| 点検 | `work/teacher/teacher_action_dist.py <v1_dir> …` | d | 引き継ぎ前後の速さ・jerk・|z| を R1 と比較 |

d の 5 回(全部 `--stems all --skip-stems "LIVING_ROOM_SCENE1_"`、出力 = 学習データの内訳):
```
v1_col2 (1,298本): --only-collided --per-base 60 --backs 25,50 --max-cand 20 --seed 1
v1_full2(  979本): --exclude-from work/teacher/v1_col2 --per-base 40 --backs 15,35 --seed 0
v1_kin  (  338本): --only-collided --kin --kin-scan 10,25,50,mid,dev --exclude-from work/teacher/v1_col2 --per-base 40 --max-cand 20 --seed 2
v1_kin2 (1,426本): TV1_ORDER=near TV1_TNOISE=0.05 --only-collided --r1-done --kin --kin-scan 10,25,50,mid,dev --include-from work/teacher/v1_col2 --kin-known work/teacher/v1_col2 --per-base 60 --max-cand 20 --seed 4
v1_art  (  179本): TV1_ORDER=near TV1_TNOISE=0.05 --stems "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet|KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer|KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave" --allow-replay-mismatch --replay-tol 0.02 --kin --kin-scan 10,25,50,mid,dev --backs 15,35 --max-cand 20 --exclude-from (上 4 つ) --per-base 80 --seed 5
共通: TV1_FF=1、各 --shard $i/$N --out work/teacher/<run> --workdir /tmp/tv1_<run>_wd$i(★シャードごとに別 workdir を推奨。Mac は 4 本で同じ workdir だった)
```
r2t1sel の一覧(h):
```bash
$PY -c "import zipfile,json,numpy as np;C={'Robot Initial States','Background Textures','Light Conditions'}
for f in open('work/evalcfg/r2tsel2_files.txt').read().split():
  m=json.loads(str(np.load(zipfile.ZipFile('work/pool_teacher_sft/'+f).open('meta.npy'),allow_pickle=True)))
  m['category'] in C and print(f)" > work/evalcfg/r2t1sel_files.txt
```
Linux 化の注意:
- **teacher_v1 は R1 の行動列を sim で再生して失敗の状態に入る**。Mac で記録した a を Linux で再生すると数値差でずれる可能性がある(未測定)。ずれは 2mm(`--replay-tol`)で検査され、ログに「飛ばす: 再生の誤差」と出る(黙っては落ちない)。最初に 1 シャードを短く回して飛ばし率を見る。高ければ a・b を box で取り直す(3 の手順)。
- プール名は `POOLS = ["pool_mac_t12","pool_mac_t12_rb","pool_mac_t12_deep"]` が teacher_v1.py・build_teacher_sft.py・teacher_src_class_mac.py・teacher_action_dist.py に直書き。新しいプール名を使うなら 4 か所に足す。
- `pool_mac_t12` と `_rb` には**同名で中身の違うファイル**がある → 名前だけで突き合わせない(出力名にはプール名が入る)。
- Mac 所要: 1 試行 ≈ 17 秒/プロセス。col2 は 4 並列 3.5h(1,741 試行)、full2 は 2 並列 5h、kin2 は約 3.5h。Linux 16 並列での実測は無い。
- 合否の突き合わせ: 「選んだ本数 = 試した本数 + ログに理由の出た飛ばし」を各回で確認(10/05 に約 300 本を黙って飛ばしていた)。

---
## 3) R1 自己ロールアウト(先生の入力 a / 追加の自己データ) — **Linux 実績あり**(`oft_gpu/rp_self_collect.sh` 09/08、R1 の評価 `pod1009/rp_eval_1009.sh` の `t12()`)

```bash
# R1 を焼く(rp_r2ext.sh の 4) と同じ。box_chain は from_r1 レッグで $ROOT/model_r1base を自動で作る)
#   アダプタ: katsukiono/parc2026-box runs/f5rep/ckpt_27000/*  ★ 取得後に *__*_checkpoint.pt を *--*_checkpoint.pt へ改名
PYTHONPATH=/work/kit/finals_sub/vendor $PY /work/kit/oft_gpu/soup_from_adapters.py --base /work/oft_model \
  --a <ckpt_27000> --b <ckpt_27000> --vendor /work/kit/finals_sub/vendor --out /work/model_r1base
# 収集(1 サーバ 1 クライアント。サーバは素の JSON → PARC_POLICY_PROTO は付けない)
ROOT=/work KIT=/work/kit LP=/work/LIBERO-plus VENV=$HOME/venv_parc P=/work/state POOL=/work/pools/pool_box_t12 \
SELF_MODEL=/work/model_r1base CATS="Background Textures|Light Conditions|Objects Layout|Robot Initial States|Sensor Noise|Camera Viewpoints|Language Instructions" \
EP=4 TAKE=30 SEED0=1200 MAX_HOURS=6 TRAIN_GUARD=99 bash /work/kit/oft_gpu/rp_self_collect.sh
```
- Mac の `work/mac_collect_t12.sh`(素: `rp_pick_tasks.py` 既定 `--exclude-base 1`)/`mac_collect_t12_rb.sh`(物差しと同じ基タスクも可: `--exclude-base 0 --dedupe <自分> --dedupe <素のプール>`)/`work/lang_swap/deep_r1.sh`(難しい 120 タスク `work/evalcfg/deep_r1_tasks.txt` × 8、`PARC_INIT_OFF=4 PARC_SUFFIX=_d4 PARC_SEED0=1604`)と同じ選び方は、rp_self_collect の pick 行にこの引数を足せば揃う。物差し(t2_tasks・t1_ruler・eval7)の除外は必須(スクリプトが二重に落とす)。
- ★ rp_self_collect.sh は `HF_HOME=/workspace/hf` を直書き(Runpod 用)。box では `/workspace` が無いので `sudo mkdir -p /workspace/hf && sudo chown $USER /workspace/hf` するか写しを直す(**box では未検証**)。
- 速さ: Mac で中央 31 秒/本(難しいタスクは 52〜72 秒/本)。box の並列はサーバ 15GB × 本数(96GB で 4〜5 本)。`collect_dpo.py` は成功も失敗も保存(古いコメントの「成功だけ」は誤り)。
- 続けて 2-b の `annotate_replay.py` を同じ box で(**未検証(Mac でのみ実行)**)。
- ★ 機械が違うと R1 でも t2 160 本中 13 本の成否が入れ替わる。Mac の記録との混在は可だが、比較は同じ機械の R1 と対応で。

---
## 4) 品質ゲート `work/audit/quality_1007.py` — **Linux 実績あり**(rp_t3ft_1010.sh、t3s3 で除外 0)

```bash
cd <work/ を持つルート>    # work/f5rep27000_srv/model_weights/policy/dataset_statistics.json が要る
$PY work/audit/quality_1007.py t3s2                               # 基準(同じ作り方の旧版)。引数 X = work/pool_X/*.npz
Q_BAD_JSON=/work/q_bad.json $PY work/audit/quality_1007.py t3s4   # 引っかかったファイルを JSON に → 配合から外す
$PY work/audit/quality_1007.py tsel2                              # 先生の手本(work/evalcfg/r2tsel2_files.txt × pool_teacher_sft)
```
見るもの: 300 step 超・失敗/衝突の記録・枚数(画像=状態=行動)・グリッパ ±1・|z|>5・並進飽和>30%・真っ黒・正面=手首・動いていない・行動列の重複・指示文なし。例の画像は `/tmp/q1007/<pool>.jpg`。`dtype=object` の画像も読む(学習側は 9321a62 以降で対応。古い kit だと 0 フレーム)。

---
## 5) 配合と学習

| レッグ | 中身 | Linux での実行 |
|---|---|---|
| **r2t3f**(T3、R1 から lr 1e-4) | t3dom 50%(pool_t3s・t3s2・t3v・t3v2)/ t3base 20%(t3x2・t3b・t3b2)/ t3lang 5% / fwd 25%(pool_l90_replay から `work/evalcfg/r2t3f_fwd_files.txt` の 865 本)。除外 `r2t3f_exclude.txt`。stride は `R2T3F_PLAN=100000` で固定 | box 実績(10/09)。`oft_gpu/launch_r2t3f.sh`(`LANE=train LEGS=r2t3f`)。0.64〜0.71 秒/step。63k が頂点(cond3 50/120) |
| **r2t3ft**(T3 提出 = R1→+63k→+ft9k) | 63k を焼いた上に新 LoRA、`data_r2t3f` の 4 群を k 倍に間引き + 新手本 36%(自動計算)、lr 5e-5・9k | Runpod 実績。`oft_gpu/pod1010/rp_t3ft_1010.sh`(cond3 56/120) |
| **r2t1sel**(T2 本命) | own(pool_mac_t12/_rb/_deep、stride 8)+ 先生(一覧、stride 2)+ R1 元データ(pool_pi05 の 3 本に 1 本、stride 10)。R1 から lr 5e-5・batch 4×16・18k | Runpod 実績 `oft_gpu/pod1007/rp_r2ext.sh` の `build`/`train`。box_chain には r2t1sel の配合定義が無い → r2tsel2 レッグ(同じ組み立て)を使うなら kit の `r2tsel2_files.txt` を r2t1sel の一覧に差し替えて `LEGS=r2tsel2 R2T_TSTRIDE=2` |
| r2l90t1(T1 の L90、参考) | `data_r2l90t1`(GROUPS {l90:1, own:2}) | `pod1010/rp_t1l90_1010.sh` |

共通の学習コマンド(rp_* と同じ。`--steps` は micro-batch 数、サンプル = step×4):
```bash
PARC_OFT_MODEL=/work/oft_model PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=<8: 先生系 / 1: T3> PYTHONPATH=/work/kit/oft \
PARC_RESUME_DIR=$HOME/data/parc/resume_<leg> PARC_RESUME_EVERY=1024 \
PARC_CKPT_HOOK=/work/kit/oft_gpu/ckpt_push.sh PARC_CKPT_KEEP=4500 HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=<main> \
$PY /work/kit/oft/train_oft_sft.py --save-opt --model <出発の焼き済み重み> --vendor /work/kit/finals_sub/vendor --data /work/data_<leg> \
  --loader /work/kit/work --meta /work/task_meta_<leg>.json --out /work/runs/<leg>_s0 --steps 18000 --save-every 4500 \
  --batch 4 --accum 16 --lr 5e-5 --seed 0 [--resume <dir>]
```
- データの用意: `bash /work/kit/oft_gpu/r2_prep_data.sh`(マニフェスト `work/evalcfg/r2_manifest.json` に固定した版を `~/data/parc/pools_r2_<id>/` に取得・照合。HF_DATA_USER/HF_DATA2_USER 両方のトークンが要る)。T3 の手本は r2_legs.sh の r2t3f 分岐が HF_DATA2_USER から直接取る。
- 先生系のレッグは make_mix.py を通らない(symlink + `GROUPS.json`)。make_mix は bal 系だけ。**make_mix の白リスト外のソース×カテゴリは黙って 0 本** → 新しいプールを bal 系に入れるときは除外表の「白リスト外」行を必ず見る。
- 12h 対策: 途中 ckpt(4.5k)には AdamW が無い。続けるなら `PARC_RESUME_DIR`(1,024 step ごと)を `~/data` に置き、止まる前に data-push(box_chain は deadline_guard.sh が自動)。
- 並べ方: GPU の学習と CPU の sim(1〜3)は同じ box で並走できる(Runpod で学習 0.7〜0.8 秒/step のまま 16 並列の生成が走った)。

---
## 6) 罠リスト(全部実際に踏んだもの)

1. **pipeline / compe が無いと teacher_x が全課題で ModuleNotFoundError → 0 本なのに完了印**(10/09)。対策: ENV_OK の事前確認と「50 本未満は完了にしない」。
2. **evaluate.sh / 収集は rc=0 で嘘をつく**(タスク 0 件でも成功扱い)。終了コードでなく本数・件数を見る。
3. **画像 dtype=object で学習が黙って 0 フレーム**(9321a62 で修正)。古い kit を使わない。学習ログの「画像が 0 枚」を grep。
4. **make_mix の白リスト外は黙って 0 本**。除外表を見る。
5. **box に ImageMagick が無いと動きぶれ(_noise_1〜10)で収集器が落ちる**。0) の Wand + libmagickwand。
6. **EGL vendor json が無いと描画が 274 倍遅い**。box_setup の描画ベンチ(<100ms/step、実力 9ms)を通す。
7. **LIBERO-plus の assets が消える**。scenes が 263 か毎回確認。
8. `~/dev/PARC2026_final` 直書き(teacher_x・make_init_synth)。`ln -sfn /work/finrepo ~/dev/PARC2026_final`。
9. **build_teacher_sft の既定出力先は消してから書く**。別プールは `--out-pool`。
10. 先生プールの同名ファイル(pool_mac_t12 と _rb)。名前で突き合わせない。
11. アダプタ取得後は `*__*_checkpoint.pt` → `*--*_checkpoint.pt` の改名(しないと頭部が読まれない)。
12. tokenizers 0.19.1 / huggingface_hub 0.23.0 のピンが他パッケージで上がると fork transformers が import で落ちる。`grep -c 'Moo Jin' finals_sub/vendor/transformers/models/llama/modeling_llama.py` ≥1 も確認。
13. `pkill -f <パターン>` は自分のシェルにも一致する。PID で止める。待ちループに pgrep を使わない(負荷時に壊れる)。
14. 同じチェーンの二重起動。起動前後に `ps` で本数を確認。
15. 0 点を見たらまずサーバログの重み読み込み失敗を疑う(ディスク満杯で乱数モデルを評価した前科)。
16. 種の使い回し: cond3 の物差しは init 種 951。生成の種は過去と重ねない。
17. T3 の物差しは学習 4 課題でなく cond3(`work/t3_cond3` + `work/t3_cond3_init`、`eval_t3_policy.py --cond-hard --cond-seed 951`)で。
