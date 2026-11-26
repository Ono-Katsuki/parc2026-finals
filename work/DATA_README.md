# PARC2026 本選 学習データの詳細（2026-09-07、Drive: PARK/データ）

README_data.md の詳細版。各プールの出所・採り方・本数・品質・使い方の注意を書く。

## 0. 共通仕様
- **形式**: npz v15。1 ファイル = 1 タスク（Track3 自己合成は 1 ファイル 1 タスク、複数エピソード内包）。
  - `meta`（JSON 文字列）: `task_id`, `suite`, `category`, `instruction`（bddl の公式文）, `episodes[]`（`ep`, `seed`/`init`, `success`, `collided`, `steps`, `jerk` など）
  - `front_i` / `wrist_i`: エピソード i の正面・手首画像（JPEG bytes の配列、**sim の生の向き = 上下左右反転前**。学習器と policy_server が同じ `[::-1, ::-1]` を掛ける約束）
  - `state_i`: (T, 9) = EE 位置 3 + 四元数 xyzw 4 + グリッパ 2。`action_i`: (T, 7) LIBERO の [-1, 1]、グリッパは −1 開 / +1 閉
- **成功の定義**: `success = done AND not collided`（衝突は成功の内側。二重計上しない）。学習には成功だけ使う（RS-SFT）。
- **チャンク境界**: 教師が方策ロールアウトのときは再推論の境界（π₀.₅ 産 stride 10 / OFT 産 stride 8）だけをサンプルする。人手デモ（libero_plus 変換、pool_human）は境界の概念が無いので密度合わせに 10。
- **分布ゲート**: 行動を z 化して |z|>5 の割合（SIG=[0.336,0.378,0.445,0.039,0.063,0.078,0.999]）。合成データは 0.05% 未満、人手データは 0.5% 未満で通す。
- **物差しは変えない**: `common/evalcfg/` の t2_tasks.txt(40) / t1_ruler_tasks.txt(90) / t3_holdout と重複するタスクは学習に使わない。

## 1. common/common_pools.tar.zst（11.1GB）
### pool_pi05（2,547 ファイル、10,188 エピソード、成功 6,150、1.95M フレーム）
- 教師: π₀.₅（lerobot/pi05_libero_finetuned_v044、配線修正 PARC_IMGFIX=1 済み）の LIBERO-plus ロールアウト。Mac MPS で 1.22 秒/推論。
- カテゴリ: Robot Initial States 5,824 ep（成功 3,545）/ Light Conditions 4,364 ep（成功 2,605）。他カテゴリは無い。
- 用途: Track2 の RIS の主教師（OFT 17% vs π 61%）。Track1 の Light。予選 0.6 レシピ（f5 レグ）の主成分。
- 注意: Light は LIBERO-plus に 1,142 タスクしか無く 1,091 使用済み。これ以上 Light を増やす余地は無い。
### dpo_data（204 ファイル、1.2GB）
- 予選期の教師データ（π₀.₅ 成功ロールアウト、7 カテゴリ混在、libero_10 を 0.5 倍に間引いた配合の元）。f5/t2 レグの `make_mix.py` が全部読む。
### pool_dagger（2.6GB）
- DAgger 収集（旧 d18 レグ）。直近の配合では未使用。
### pool_labels.csv / evalcfg/
- pool_pi05 のタスク×カテゴリ×難易度の表。evalcfg はタスクリスト（t1_tasks 20、t2_tasks 40、t1_ruler 90、eval7、tc.json = 全 LIBERO-plus タスクのカテゴリ表、t3_holdout 50、rp_exclude_*）。

## 2. Track2/track2_pools.tar.zst（6.7GB）
### pool_oft（782 ファイル、3,128 ep、成功 1,759）
- 教師: OFT 自身（Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata）の成功ロールアウト。**自己蒸留なので成功率の上限は自分**、狙いは衝突低減と滑らかさの選抜。stride 8。
- カテゴリ: Camera 1,160 ep（成功 789）/ Sensor 432（243）/ Language 400（239）/ RIS 392（66）/ Light 316（130）/ Background 191。
### pool_t2boost（161 ファイル、322 ep、成功 216）
- 教師: π₀.₅。Sensor Noise 196 ep（成功 125）/ Objects Layout 126 ep（成功 91）。
- 注意: Objects の 63 ファイルは register に `libero_newobj` 分岐が無かった時期の収集で **init がベース配置**（`_add_*` は次元不一致で落ち、`_level*` はベース init）。Objects として使うなら pool_rp_* を優先。
### pool_rp_*（Runpod 収集、2026-09-05、採点と同じ msgpack プロトコルで提出物の policy_server を教師に）
| プール | 教師 | ファイル | ep | 成功(∧非衝突∧非時間切れ) | 成功率 | 基タスク種 |
|---|---|---|---|---|---|---|
| pool_rp_pi_objects | π₀.₅ | 316 | 1,264 | 868 | 68.7% | 36/40 |
| pool_rp_oft_objects | OFT | 340 | 1,360 | 770 | 56.6% | 34/40 |
| pool_rp_oft_camera | OFT | 350 | 1,400 | 936 | 66.9% | 36/40 |
| pool_rp_oft_noise | OFT | 161 | 644 | 422 | 65.5% | 32/39 |
| pool_rp_pi_noise | π₀.₅ | 71 | 284 | 153 | 53.9% | 25/31 |
- タスク選抜: 物差し（t2_tasks/t1_ruler/eval7）を除外、既存 pool_oft/t2boost と id 一致で除外、基タスク→摂動 id の 2 段ラウンドロビン（先頭から採っても種類が偏らない）。4 ep/タスク、seed 42〜。
- 失敗エピソードも npz に残っている（`success=false`）。DPO の棄却側に使える。
- 注意: Sensor Noise の motion_blur 変種は wand(ImageMagick) が無いと収集器が落ちる。そのため Sensor は小さい。
- Objects Layout は π 69% vs OFT 57%（衝突 304 vs 454）で π が強い。
### lp_episode_labels.csv / lp_labels.csv / lp_lang_labels.csv
- Sylvest/libero_plus_lerobot（14,347 ep、40 元タスク、OFT ベースの学習データそのもの）を `work/lp_to_npz.py` で npz にしたときのカテゴリ判定（`work/classify_lp3.py`、画像から判定）。全量: clean 3,747 / Sensor 3,222 / Camera 3,100 / Light 2,215 / Background 2,048 / Objects 15 / **RIS 0 / Language 0**（言い換え文は lerobot 変換で消えている）。npz 本体は Drive に無い（元データが公開なので 10 分で再生成）。
- Language 補充: `work/make_lang_pool.py` が LIBERO-plus の言語 bddl（4 suite × 500、言い換え 1,954 種）を clean 人手デモに貼って 1,594 本を作る。
### 配合（Track2 のバランス配合 = `oft_gpu/make_mix.py --leg bal --cap 1500`）
- 7 カテゴリ均等（上限 1,500）。教師はカテゴリ別（RIS=π、Light=π+lp、Background/Camera/Sensor=lp+OFT 自身+t2boost、Objects=π+OFT の Runpod 分、Language=合成）。
- 選抜: 成功∧非衝突、時間切れ除外、**基タスク層化で jerk 上位 25% 除外**、(task, seed) 重複除外、基タスク上限。配合表は `data_bal/MIX.md` に出る。

## 3. Track3（公式 4 タスク: alphabet soup をトレイから / red mug を左の皿から / two mugs を皿から / yellow book を棚から、机へ戻す）
### pool_t3_official_all.tar.zst（3.2GB）と track3_pools_2.tar.zst（3.3GB）の手続き採取
`work/rh_official.py`: 公式 bddl + `.pruned_init`（25 配置）を起点に、把持姿勢を sim で探索（25 候補、持ち上がり高さ＋指幅で採点、`grasp_poses_v2.json`）→ 高い所を水平移動 → 真上から垂直降下 → 閉 → 持ち上げ → 運搬 → 接地まで降下 → 解放 → 人手 open_seg 借用で引く。採用は公式 success（contact guard）∧ 非衝突。
| プール | jitter | seed | ep | 備考 |
|---|---|---|---|---|
| pool_t3_official | 0 | — | 82 | red mug 15 本は指幅 0.008 の掬い上げ把持（欠陥）→ **学習から除外** |
| pool_t3_official_j03 | ±0.03 | — | 516 | 同上、red mug 100 本は除外 |
| pool_t3_official_j03b | ±0.03 | — | 620 | 胴掴み修正後（red mug 122 本は使える） |
| pool_t3_official_v1a | ±0.03 | 11 | 944 | 25 init × 12 ep |
| pool_t3_official_v1b | ±0.05 | 22 | 820 | |
| pool_t3_official_v1c | ±0.04 | 33 | 868 | |
| pool_t3_official_v1d | ±0.06 | 44 | 754 | red mug は 67/300 と落ちる（jitter 大は歩留まり低下） |
- 歩留まり（jitter 0.03）: soup 90% / book 80% / two mugs 60% / red mug 50%。
- 学習の実績: chain4（1,218 本、2,000 step）公式 7/100 → chain5（2,867 本、4,000 step）27 → chain6（同データ、8,000 step）36 → chain7（4,489 本、8,000 step）39。**同種データ（同じ 25 配置の jitter 違い）の増量は 27→39 の伸びには寄与が小さく、step 増が主**。
### 自己合成（chain7 の方策の成功ロールアウト、jitter ±0.03、成功のみ保存。`work/collect_self_t3.py`）
- pool_t3_self（Mac、seed 1）: red mug 132/300、two mugs 21/300、book 96/300 = 249 本。pool_t3_self_soup: soup の成功配置（2, 8〜10, 20, 23）だけ jitter 0.02 で 18/72。
- pool_t3_self_rp（Runpod、seed 11〜13）: red mug 129/300、book 87/300、two mugs 30/300、soup 21/108。
- pool_t3_self_rp2（Runpod、seed 31〜39、jitter 0.03/0.04 交互、9 ラウンド）: 約 1,000 本。`eval50/` は jitter 0 で 50 配置を 1 本ずつ回した記録（chain7 の 50 配置評価 43/131 = 32.8%）。
- 注意: **方策は 25 配置の位置を覚えていて ±3cm ずらすと成功率が半減**（red mug 68→33%）。自己合成は「方策が弱い場所の正解」として価値がある一方、歩留まりは 3 割。1 サーバ 1 クライアント（policy_server は状態を持つ。複数収集器をぶら下げると 4/12 が 3/114 に落ちた）。
### pool_human（3.4MB）
- libero_90 の人手デモ 25 タスク × 50 本の行動・状態列（画像無し。`work/replay_human.py` で sim 再生して画像を得る）。T3 では順方向デモが「机の上の位置」を教えてしまい不採用（公式 0/100、掴み 23→7）。T1/T2 の摂動再生には使える。
### 使わないもの
- pool_t3_f41 / 反転プール（人手デモの時間反転）: グリッパが掴んだ直後に開く・変位が半分・接近区間が無い、の 3 欠陥で棄却済み。Drive には上げていない。

## 4. 再現に必要なコード（PARC2026_pre リポジトリ）
- `work/rh_official.py`, `work/collect_self_t3.py`, `work/chain_pi_t3_official.sh`, `work/train_sft_pi05_fast.py`（π₀.₅ SFT、prefix KV キャッシュ版）、`work/T3_DATA_RECIPE.md`
- `work/lp_to_npz.py`, `work/classify_lp3.py`, `work/make_lang_pool.py`
- `oft_gpu/make_mix.py`（bal / t1 / t2 / f5 レグ）, `oft_gpu/runpod_collect.sh`, `oft_gpu/runpod_train.sh`, `oft_gpu/RUNPOD.md`
