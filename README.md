# 家庭用パソコンで作るフィジカル AI — PARC2026 本選のコード

NEDO事業の一環としてAIRoA及び東京大学松尾・岩澤研究室が実施した「Physical AI Robot Challenge 2026（PARC2026）」に個人として参加し、その本選で使ったデモ生成・学習・評価・提出サーバのコードです。対象は LIBERO / LIBERO-plus の操作タスクです。

*Code from my entry, as an individual participant, in the finals of the Physical AI Robot Challenge 2026 (PARC2026), which was run by AIRoA and the Matsuo-Iwasawa Lab at the University of Tokyo as part of a NEDO project. The tasks are LIBERO / LIBERO-plus manipulation. Track 1/2: π₀.₅ fine-tuned on demonstrations generated to match the evaluation conditions for every task. Track 3 (unseen tasks): a small VLM (Qwen3.5-0.8B) adapted only for visual grounding, plus an action head and auxiliary networks trained from scratch; training, inference and simulation all fit on one Mac mini (M4 Pro, 24 GB). Scripts are published as they were used; comments are working notes in Japanese.*

| | 方式 | リーダーボード |
|---|---|---|
| Track 1 | π₀.₅ + 評価条件に一致したデモの網羅 | 0.684 |
| Track 2(摂動つき) | 同上 | 0.723 |
| Track 3(未知のタスク) | 小型 VLM のモジュール分割(位置特定 Qwen3.5-0.8B + 学習した行動ヘッド) | 0.162(最終の 1 つ前の版) |

- 取り組みの全体(記事): https://qiita.com/katsuki_ono/items/067641e761c11da76909
- Track 3 の最終版の重み(Yubisashi-0.8B): https://huggingface.co/katsukiono/Yubisashi-0.8B
- データ(デモとロールアウト): https://huggingface.co/datasets/katsukiono/parc2026-libero-data
- R3 の Track 1・2 の π₀.₅ の重み: https://huggingface.co/katsukiono/PARC2026-pi05-LIBERO-plus
- R1・R2 の OpenVLA-OFT の重み(LoRA と行動ヘッド): https://huggingface.co/katsukiono/PARC2026-OpenVLA-OFT-LoRA
- このリポジトリには重みを含みません。元にした公開モデルは `THIRD_PARTY_NOTICES.md` にあります。

## このリポジトリの形

運営の公開リポジトリ [matsuolab/PARC2026_pre](https://github.com/matsuolab/PARC2026_pre)(コミット `eb8a063`)の作業ツリーに重ねて使う差分です。運営のファイルは含みません。運営のファイルへの変更 3 件は `patches/organizer_base.diff` にあります。

```bash
git clone https://github.com/matsuolab/PARC2026_pre.git parc && cd parc && git checkout eb8a063
rsync -a --exclude .git --exclude README.md --exclude LICENSE --exclude .gitignore /path/to/this-repo/ ./
git apply --unidiff-zero patches/organizer_base.diff
bash setup.sh        # LIBERO・LIBERO-plus を取得する(運営の手順)
```

スクリプトは実験の順に書き足したものをそのまま載せています。パスは作業時のまま(work と oft_gpu の下を互いに参照)で、コメントは日本語の作業メモです。

### 含まないもの

- 重み、データ(npz など)、実行ログ、実験ノート。
- 運営のファイルと、本選の配布物(非公開のタスク定義・評価コード)。本選の配布物の中身に触れるスクリプトも外しています。Track 3 の評価スクリプトの一部は本選の配布物を import するので、単体では動きません。
- `work/evalcfg/tc.json`(LIBERO-plus の `libero/libero/benchmark/task_classification.json` の写し)と、そこから作る `work/evalcfg/task_meta.json`(`work/evalcfg/rebuild_task_meta.py`)。
- ホームのパスやクラウドの識別子は置き換えています。提出サーバは、運営のテンプレートの説明コメントの一部を取り除いたので、提出物のハッシュ(`records/2026-11-20/final_hashes/`)とは一致しません。処理は同じです。

## どこに何があるか

フォルダは役割で分けていません(運営のリポジトリに重ねる形と、スクリプト同士のパスの参照を作業時のまま保つためです)。役割ごとの場所は次の 4 つの表のとおりです。Track 1・2 は π₀.₅、Track 3 は小型 VLM のモジュール分割です。

### データ生成

| Track | 役割 | 場所 |
|---|---|---|
| 1・2 | 方策のロールアウトの収集(成功・衝突・jerk を記録) | `work/collect_dpo.py` |
| 1・2 | 人手デモの再生、ロボット初期状態の変種への再生 | `work/replay_human.py`・`work/shift_replay.py`・`work/ris_approach.py` |
| 1・2 | 行動リプレイ転移(見た目だけ異なる変種へ成功した行動系列を再生) | `oft_gpu/r3_transplant.py`・`oft_gpu/r3_transplant.sh` |
| 1・2 | スクリプト教師(把持・配置位置だけ人手デモから取り直線で運ぶ) | `work/teacher/pp_direct.py`・`work/teacher/moka_direct.py` |
| 1・2 | 縁把持(ラメキンの椀・皿) | `work/ramekin_teacher.py`・`work/bowl_teacher.py`・`work/ramekin_rim_probe.py` |
| 1・2 | デモの平滑化・時間の付け直し | `oft_gpu/r3_smooth.py`・`oft_gpu/r3_retime.py`・`work/t2eval/pte/retime.py` |
| 1・2 | 1 タスク 1 本のデモの選抜、学習データの配合 | `oft_gpu/r3_select_demos.py`・`oft_gpu/make_mix.py` |
| 3 | 自作の逆向きタスクの生成と定義(bddl) | `work/gen_reverse_bddl.py`・`work/gen_t3_balanced.py`(定義は `work/t3_bal/`・`work/t3_gen/`・`work/t3_holdout/`) |
| 3 | 初期状態の生成 | `work/make_init_from_forward.py`・`work/make_init_synth.py` |
| 3 | 位置特定モデルの学習例(画像と正解の点) | `work/t3lite/gt_train.sh`・`work/t3lite/gt_cover.py`・`work/t3lite/gt_pool.py`、可動家具は `work/t3lite/gt_fx.py`・`work/t3lite/fx_gen7.py` |
| 3 | 位置の補正器の学習データ | `work/t3lite/refine_collect.py`・`work/t3lite/pool_near.py`・`work/t3lite/dino_feats.py` |
| 3 | 行動ヘッドの学習データ(特権状態を用いるスクリプト教師のラベル、DAgger) | `work/t3lite/mini4.py`(`teach`)・`work/t3lite/pool_head.py` |
| 3 | 複合摂動つきの学習画像(カメラ推定・位置特定) | `work/t3lite/cam_gen7.py` |

Track 3 のデモを作るスクリプト教師の一部は、本選の配布物の中身に触れるので含みません(「含まないもの」)。

### 学習

| Track | 役割 | 場所 |
|---|---|---|
| 1・2 | π₀.₅ の学習 | `work/train_sft_pi05_fast.py`(起動は `oft_gpu/r3_pi.sh`・`oft_gpu/launch_r3pi.sh`) |
| 1・2 | R1・R2 で使った OpenVLA-OFT の学習・重み平均 | `oft/`(手順は `oft/RECIPE.md`)・`oft_gpu/`(`oft_gpu/README.md`) |
| 3 | 位置特定モデル(Qwen3.5-0.8B の LoRA) | `work/t3lite/vlm_ft.py`・`work/t3lite/vlm_ft5.py` |
| 3 | 位置の補正器(DINOv2-small の特徴) | `work/t3lite/refine_dino.py`・`work/t3lite/near_ref.py` |
| 3 | カメラ推定ネットワーク | `work/t3lite/cam_net.py`(作り直した版は `work/t3lite/cam_net6.py`・`work/t3lite/cam_net7.py`) |
| 3 | 把持タイプ・姿勢のネットワーク | `work/t3lite/kind_net.py`・`work/t3lite/pod7/kh.py`・`work/t3lite/yaw_net.py`・`work/t3lite/fp_net.py`・`work/t3lite/ry_net.py` |
| 3 | 行動ヘッド | `work/t3lite/mini3.py`(`train`)・`work/t3lite/fxtrain.py` |
| 3 | 終了判定ヘッド | `work/t3lite/done_fit5.py` |
| 3 | 把持フラグの分類器(探索。最終版には不採用) | `work/t3lite/hnet/build.py`・`work/t3lite/hnet/train.py` |

### 評価

| Track | 役割 | 場所 |
|---|---|---|
| 1・2 | 方策のロールアウトでの評価(成功・衝突・jerk を記録) | `work/collect_dpo.py` |
| 1・2 | ペア比較(同一タスク・同一初期状態) | `oft_gpu/pair_compare.py`・`oft_gpu/ruler_eval.sh` |
| 1・2・3 | 評価セットの定義 | `work/evalcfg/` |
| 3 | 位置特定の誤差の測定 | `work/t3lite/vlm_ground.py` |
| 3 | 方策サーバでの評価 | `work/eval_t3_policy.py`(本選の配布物が必要) |

### 提出

| Track | 役割 | 場所 |
|---|---|---|
| 1・2 | 提出サーバ | `work/t2eval/pte/srv_sub/policy_server.py`・`finals_pi/requirements.txt`・`finals_pi/vendor/` |
| 1・2 | 提出 zip の組み立て(重みとサーバの差し替え、権利の表記) | `work/t2eval/pte/mk_t1rt_zip.sh`(Track 1)・`work/t2eval/pte/mk_t2_zip.sh`(Track 2)・`work/t2eval/pte/zip_notice.py` |
| 3 | 提出サーバ(最終) | `work/t3sub_kzs15fdcgymfwhrts/policy_server.py` |
| 3 | 提出サーバ(リーダーボード 0.162 の版) | `work/t3sub_kzs15fdcgymfwhrs/policy_server.py` |
| 3 | 提出物の組み立て(LoRA のマージ、サーバと重みの配置) | `work/t3lite/bake_q.py`・`work/t3lite/mk_t3kz.sh` |
| 1・2・3 | 提出 zip のハッシュ | `records/2026-11-20/final_hashes/` |

## ライセンス

自分で書いた部分は MIT License(`LICENSE`)。同梱している第三者のソフトウェアと、元にした公開モデル・データの条件は `THIRD_PARTY_NOTICES.md` にあります。
