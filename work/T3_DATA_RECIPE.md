# T3 教師データと学習のレシピ（2026-09-04 時点。公式 4 タスク 27/100 を出した手順）

## 1. 採取（公式 init 起点の手続き制御、Mac の sim。GPU 不要）
```zsh
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre:$HOME/dev/PARC2026_final"
G=work/pool_t3_official/grasp_poses_v2.json     # 把持姿勢キャッシュ(指幅で選抜した版。v1=掬い上げ混入で不採用)
./venv/bin/python work/rh_official.py --inits 25 --eps-per-init 12 --jitter 0.03 --goal-jitter 0.5 \
    --seed 11 --out work/pool_t3_official_v1a --grasp-json $G > work/rh_official_v1a.log 2>&1
```
- 公式 bddl + `.pruned_init`（25 配置）から始め、対象物 xy に ±jitter の揺らぎ、置き場に goal-jitter。
- 手順: zero 10 step → 高い所を水平移動 → **真上から垂直降下**（斜め接近はハンドが物体を押しのける）→ 閉 → 持ち上げ → 運搬 → 接地まで降下 → 解放 → 人手 open_seg 借用で引く。
- 採用条件: 公式 success（contact guard）∧ 非衝突。tanh 軟飽和で点質量を作らない。
- 歩留まりの目安: jitter 0.03 で soup 90%・book 80%・two mugs 60%・red mug 50%。1 試行 10〜15 秒。
- **学習中は回さない**（RAM 24GB、π が 21GB。同居で 3→14 秒/step）。評価中も不可（chain 側が待つ）。
- プールの系譜: 初回 82（jitter 0）/ j03 516 / j03b 620 / v1a 944 / v1b 820。**初回と j03 の red mug は指幅 0.008 の欠陥把持なので学習から除外**。

## 2. 束ね
```zsh
mkdir -p work/pool_official5/rev
for d in pool_t3_official pool_t3_official_j03; do for f in work/$d/*.npz; do case "$f" in *red_mug*) continue;; esac
  ln "$f" "work/pool_official5/rev/${d#pool_t3_official}__$(basename $f)"; done; done
for d in j03b v1a v1b; do for f in work/pool_t3_official_$d/*.npz; do ln "$f" "work/pool_official5/rev/${d}__$(basename $f)"; done; done
```
ハードリンク（Path.rglob はシンボリックリンクを辿らない）。`rev/` サブディレクトリ名は chain の rev_to_dpo が前提。

## 3. 学習＋評価（chain）
```zsh
MINFILES=3 GATE_MAX=0.5 TAG=official5 DATA=work/pool_official5 STEPS=4000 \
  TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  nohup zsh work/chain_pi_t3_official.sh > work/chain5.log 2>&1 &
```
- chain の中身: ディスクガード(空き 20GB) → rev_to_dpo で平坦化 → ラベル csv → 分布ゲート(|z|>5 < GATE_MAX%) → SFT(v044 起点、expert 面、lr 2.5e-5、batch 2、cosine、境界 stride 1) → checkpoint(sha256 表示) → policy_server(PARC_IMGFIX=1, port 8037) → 公式 4 タスク×25ep(init 注入) → holdout 50×2。
- fast trainer: 凍結 PaliGemma の prefix KV を no_grad で 1 回作り expert だけ k 回。k=8 で 3.0 秒/step（joint 7.1）。4,000 step ≈ 3.4h、評価 ≈ 2.3h。
- 結果の読み方: `work/eval_t3<TAG>_official.log` の「★ 成功 n/100」「掴めた」「step 使い切り」。**0/100 を見たら先に `work/t3_<TAG>_server.log` の `Could not load` を疑う**（ディスク枯渇で重み無しモデルを評価した前科）。
- checkpoint（10.5GB）は消して良いが `trained_params.partial.pt` は残す（`work/rebuild_ckpt.py` で組み直せる）。台帳 `~/deletion_ledger.txt` に 1 行。

## 4. 実測の系列
| chain | データ | step | 公式成功 | 掴み | 衝突 |
|---|---|---|---|---|---|
| chain1〜3（人手/反転） | — | 2,000 | 0/100 | 6〜15 | — |
| chain4 | 1,218 本 | 2,000 | 7/100 | 51 | 14 |
| chain5 | 2,867 本 | 4,000 (k=8) | **27/100** | 69 | 4 |
| chain6 | 2,867 本 | 8,000 (k=8) | **36/100** | 64 | 7 |
| chain7 | 4,489 本(+v1c/v1d) | 8,000 (k=8) | 39/100(誤差内) | 71 | 5 |

## 5. T1/T2 用: libero_plus_lerobot の変換（CPU のみ）
```zsh
./venv/bin/python work/classify_lp3.py            # 画像からカテゴリ判定 → work/lp_episode_labels.csv
./venv/bin/python work/lp_to_npz.py --workers 2 --max-per-group 50 --out work/pool_lp --labels work/lp_labels.csv \
    --ep-labels work/lp_episode_labels.csv > work/lp_to_npz.log 2>&1
```
- 正立動画を `[::-1, ::-1]` で生の向きに戻し 128 に縮小、state は軸角→四元数 xyzw。行動は無変換。
- 中身: clean 3,747 / Sensor Noise 3,222 / Camera 3,100 / Light 2,215 / Background 2,048 / Layout 15 / **RIS 0 / Language 0**。RIS は pool_pi05 で補う。
- 全量 14.4GB は入らないので元タスク×カテゴリ 50 本上限（8,810 本、7.7GB）。空きが戻れば同コマンドで再開（既存はスキップ）。

## 6. 把持姿勢の探索（sim 探索 ＋ 目視。新しい物体・場面で最初にやること）
`rh_official.py` の `search_grasp(obj)`（:408〜）。公式 init の場面で、対象物の位置からのオフセット候補を総当たり:
- グリッド: dz ∈ {+0.015, 0, +0.03, −0.015, +0.045} × dxy ∈ {(0,0), (±0.012,0), (0,±0.012)} = 25 候補。
- 各候補: 真上へ移動 → 垂直降下 → 閉 → 8cm 持ち上げ、を sim で実行し **rise（物体が上がった高さ）と指幅 w** を測る。
- 採点: `sc = rise + (0.05 if w > 0.015 else 0)`。**rise だけで選ぶと掬い上げ/引っ掛け（指幅 0.008＝指の間に何も無い）を採る**ので指幅で加点。rise > 5cm かつ w > 2cm で打ち切り採用。
- 結果は `work/pool_t3_official/grasp_poses_v2.json` にキャッシュ（`--grasp-json`）。旧 `grasp_poses.json` は指幅を見ていない版で、red mug が欠陥把持。

確定した姿勢（4 タスク 5 物体）:
| 物体 | off [x,y,z] | rise | 指幅 | 備考 |
|---|---|---|---|---|
| alphabet_soup | [0,0,0.015] | 7.0cm | 0.077 | 缶を真上から |
| yellow_book（棚） | [0,0,0.015] | 6.8cm | 0.025 | 棚の立った本も真上掴みで通る |
| red_coffee_mug | **[0,0.012,0.015]** | 7.3cm | 0.026 | 胴掴み。中心だと掬い上げになる |
| porcelain_mug / white_yellow_mug | [0,0,0.015] | 8.9 / 7.5cm | 0.023 | two mugs は 2 目標をループ |

目視の役割: `--search-png` / `--png-dir` で各候補・各エピソード終端の agentview/eye_in_hand を保存し、**数字が良くても絵がおかしい（掬い上げ・横倒し・押しのけ）候補を落とす**。斜め一直線の接近は 35 候補全滅（ハンドが物体を押しのけて降下が止まる）→「高い所を水平移動 → 真上から垂直降下」に分けるだけで通った。横掴みは解放高さ 0.089m で「落とす」デモになるため不採用。

新しい物体で再探索するとき: `--grasp-json` に無いキー（`<bddl stem>::<obj>`）は自動で探索される。25 init × 1 で `--dry --png-dir` を付けて回し、rise/指幅の表と絵を見てからキャッシュを確定し、jitter 付きの量産に入る。
