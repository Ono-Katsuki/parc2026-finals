# OpenVLA-OFT+ 追加学習レシピ（PARC2026 Track1・本番 0.6 超）

このモデルの作り方を、再現できる粒度で書き残す。
**本番スコアで検証済み**（提出物 `submission_oft_sft.zip` → 0.6 超）。

比較のため、同じ環境での他モデルの本番実測値：

| モデル | 本番スコア |
|---|---|
| π₀.₅（lerobot、カメラ配線修正 + AUTOFIX） | 0.400 |
| **OFT + 本レシピ** | **0.6 超** |

---

## 0. 先に読むべき注意（ここを外すと静かに壊れる）

| # | 罠 | 症状 | 対処 |
|---|---|---|---|
| 1 | **transformers は fork が必須** | 同一6タスクで **28% → 71%** と別物。版番号は fork も `4.40.1` なので**版では判別できない** | `moojink/transformers-openvla-oft` を使う。確認は `grep -c 'Moo Jin' transformers/models/llama/modeling_llama.py` |
| 2 | **bf16 のまま AdamW を掛けると学習が起きない** | loss は下がるのに性能が動かない。実測で **93% の要素が base とビット単位で同一** | 学習可能パラメータを `p.data = p.data.float()` で fp32 に上げる。計算は `autocast(bf16)` のまま |
| 3 | 20 サンプルの過学習テストは #2 を検出できない | loss 0.065→0.010 で「健全」と誤判定する | 勾配が大きいと ULP を越えるため通ってしまう。**dtype は別途確認する** |
| 4 | **peft のまま保存すると視覚が未初期化で読み込まれる** | エラーなしで全タスク 0 | 必ずマージし、マージ後に base との重み差が 0 でないことを検証する |
| 5 | `num_images_in_input` の既定は 1 | 2 枚入力で split に失敗して落ちる | 推論時に `vla.vision_backbone.num_images_in_input = 2` を明示 |
| 6 | proprio の正規化は **q01/q99**（min/max ではない） | 静かに精度が落ちる | `ACTION_PROPRIO_NORMALIZATION_TYPE` を定数から読んで分岐する |
| 7 | **グリッパは逆正規化を通らない** | 教師データ作成時に L1 損失がグリッパに支配される | `dataset_statistics` の action mask が `[True×6, False]`。`np.where(mask, unnorm, normalized)` なのでモデル出力がそのまま通る |

---

## 1. ベースモデル

```
Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata
```

LIBERO-plus 著者が 8×A100・100k step・約 2 万軌道で摂動オーグメント学習した 7B。
`action_head--150000_checkpoint.pt` と `proprio_projector--150000_checkpoint.pt` が同梱される。

> **ベース単体の本番スコアは測っていない。**したがって「追加学習が +N pt 効いた」とは言えない。
> 言えるのは「ベース + 本レシピ = 0.6 超」までである。

---

## 2. 教師データ

**別モデル（π₀.₅）の成功ロールアウトを OFT に蒸留する。**自己蒸留ではない点が要。

```
収集元   π₀.₅（配線修正済み）で LIBERO-plus のタスクをロールアウトし、成功したものだけ残す
規模     1,426 エピソード → 18,819 フレーム
配合     libero_10 を 0.5 倍に間引く
         suite:  libero_10 89 / libero_goal 465 / libero_object 481 / libero_spatial 391
         カテゴリ: Camera 328(23%) / Objects 222(16%) / Language 193(14%) /
                   Light 181(13%) / Background 174(12%) / Robot 170(12%) / Sensor 158(11%)
```

### なぜ libero_10 を間引くか

共通28タスクの実測（OFT 対 π₀.₅）:

```
Robot Initial States  20% 対 57%   ← 差の全てがここ。教える
Camera Viewpoints     68% 対 75%
Background Textures   68% 対 65%   互角
libero_10（suite）    67% 対 37%   ← OFT の方が強い。教えない
```

π₀.₅ の軌跡を一律に模倣させると **OFT が既に勝っている領域まで引き下げる**。
苦手だけ借りて強みは触らない、という配合になっている。

### フレームの取り方

**チャンク境界のフレームだけを使う。**

収集時は `obs[t0]` から CHUNK 步分を予測し、実行しながら毎步 obs を保存している。
そのため t0 以外では行動が古い観測から計算されている：

```
(obs[t0],   act[t0])    act は obs[t0] から予測  → 正しい
(obs[t0+3], act[t0+3])  act は obs[t0] から予測  → ずれている
```

全フレームを使うと「新しい観測を見て古い行動を答えろ」と教えることになり、
**体系的に遅れた方策**を学習させる。

```
PARC_CHUNK_STRIDE=10    # 本レシピが使った値。★変えてはいけない
```

> **★ この値は「収集時のチャンク長」であって、OFT の予測チャンク長ではない。**
> 教師データは π₀.₅（チャンク長 **10**）で収集したので、正しい境界は t=0,10,20,… である。
> 予測チャンク長 8 は `idx = [t+k for k in range(CHUNK)]` で別途扱われており、混同しないこと。
>
> **8 に変えてはいけない。** lcm(8,10)=40 なので 5 回に 1 回しか境界と一致せず、
> **80% のフレームが「ずれた観測から計算された行動」を教師にする**ことになる。
> これは上で「体系的に遅れた方策を学習させる」と書いた病理そのものの再注入である。
>
> 別ソースを混ぜるときは**そのソースの収集チャンク長**を使う
> （OFT 自身のロールアウトは 8 で収集されるので stride 8）。

### 行動の正規化（記録された環境行動 → OFT の学習空間）

```
0..5 次元   x = 2 (a_env − q01) / (q99 − q01) − 1
グリッパ     x = (1 − clip(a_env, −1, 1)) / 2        ← [0,1] に写す
```

グリッパを `x = −a_env`（[−1,1]）にすると **L1 損失がグリッパに支配される**。
逆正規化を通らないので、モデル出力の空間（[0,1]）に合わせる必要がある。

---

## 3. 学習

```bash
export PARC_OFT_MODEL=$HOME/oft_model
export PARC_CHUNK_STRIDE=10
PYTHONPATH=$HOME $HOME/venvoft/bin/python train_oft_sft.py \
  --model  $HOME/oft_model \
  --vendor $HOME/oft_vendor \
  --data   $HOME/w/work/dpo_data \
  --loader $HOME/w/work \
  --meta   $HOME/task_meta.json \
  --out    $HOME/oft_sft \
  --steps 3000 --save-every 1000 --batch 1 --accum 16
```

| 項目 | 値 | 備考 |
|---|---|---|
| LoRA | r=32 / alpha=min(r,16)=16 / dropout 0 / `target_modules="all-linear"` / `init_lora_weights="gaussian"` | 原典 openvla-oft の LIBERO.md 推奨。**alpha=2r や q_proj/v_proj だけに掛けるのは誤り** |
| 追加で学習 | action head、proprio projector | LoRA と一緒に optimizer へ渡す |
| 学習可能パラメータ | **110,828,288（全体の 1.45%）** | ここが合っていれば設定は正しい |
| 精度 | 重みは **fp32**、計算は `autocast(cuda, bf16)` | 罠 #2 |
| optimizer | AdamW、lr **1e-4**、weight_decay 既定 0.01 | 原典は 5e-4（15万step前提）。小規模追加学習なので控えめ |
| バッチ | batch 1 × accum 16 = **実効 16** | all-linear は 40GB に batch 1 でしか乗らない |
| step | 3000 予定 → **実際は 2860 付近で停止、ckpt_2000 を採用** | |
| 速度 | 0.69 秒/step（A100 40GB） | 3000 step で約 35 分 |

**採用したのは `ckpt_2000`。**3000 step 完走版は未評価。

> `vla.train()` を必ず呼ぶ。`from_pretrained` 後は eval のままになっている。

---

## 4. マージ

```bash
PYTHONPATH=$HOME PARC_OFT_MODEL=$HOME/oft_model $HOME/venvoft/bin/python merge_oft.py \
  --base $HOME/oft_model --adapter $HOME/oft_sft/ckpt_2000 \
  --vendor $HOME/oft_vendor --out $HOME/oft_merged_v4
```

マージ後に必ず確認する（罠 #4）:

1. **base との重み差が 0 でない**こと（マージが実際に効いているか）
2. remote code と `dataset_statistics.json` が揃っていること（`trust_remote_code` が解決できるか）

外れたら中断する。エラーは出ないので、ここを省くと気づけない。

---

## 5. 推論側の実装（提出サーバ）

学習と同じくらい落とし穴が多い。

```python
vla.vision_backbone.num_images_in_input = 2          # 罠 #5

# proprio = [eef_pos(3), quat2axisangle(quat)(3), gripper_qpos(2)]
# ★ quat は 4 次元。quat[:3] ではなく axis-angle に変換する
lo, hi = ns["q01"], ns["q99"]                        # 罠 #6
proprio = 2 * (p - lo) / (hi - lo) - 1

# 行動のグリッパ後処理。モデルは [0,1]、robosuite は [-1,1] で符号が逆
a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)
a[..., -1] *= -1.0                                   # 罠 #7
```

画像処理:

```
JPEG 往復 → lanczos3 で 224×224 → center_crop 0.9
両カメラとも 180 度回転
```

`unnorm_key`:

```python
UNNORM = "libero_10"   # 採点ハーネスは suite を渡してこないので固定
```

> 4 suite の統計は実測で同一なので、固定でも実害は無い。

チャンク管理はサーバ内部で行う（`CHUNK = 8`、使い切ったら再推論、`/reset` でクリア）。
採点ハーネスは毎ステップ `/act` を呼ぶ。

---

## 6. 提出パッケージ

```
oft_sub/
  policy_server.py
  requirements.txt
  vendor/
    transformers/        ← fork を同梱（罠 #1）。採点環境は外部通信が遮断される
    prismatic/           ← action head / proprio projector
  model_weights/
    policy/              ← マージ済み 4 shard
    action_head--150000_checkpoint.pt
    proprio_projector--150000_checkpoint.pt
    hf_cache/
```

`requirements.txt` の要点:

```
torch==2.11.0            # 採点環境は Python 3.10.12。torch 2.13 は py3.10 用配布が無い
torchvision==0.26.0      # torch==2.11.0 を要求する
# transformers は書かない（fork を同梱しているため）
tokenizers==0.19.1  timm==0.9.10  accelerate==1.14.0  huggingface_hub==0.23.0
safetensors==0.8.0  sentencepiece==0.2.2  pillow==11.3.0
```

- **π₀.₅ 提出物（transformers 5.5.4 + lerobot）とは両立しない。**この zip は OFT 専用
- 提出上限 20GB に対し実測 12GB（圧縮後）

---

## 7. ★ ローカル評価は当てにならない

**最も重要な注意。**

ローカルの LIBERO 評価（70タスク×4ep = 256本、`success = done AND not collided`）で測ると:

```
                        ローカル S×(1−C)   本番
OFT ベース                   0.382         未測定
OFT + 本レシピ ckpt_500      0.345         未測定
OFT + 本レシピ ckpt_2000     未測定        0.6 超
π₀.₅（配線修正 + AUTOFIX）   0.465         0.400
```

- ローカルは π₀.₅ を OFT より上と判定するが、**本番では逆転する**
- ckpt_500 はローカルでベースより下（−9.6%）だが、同系統の ckpt_2000 は本番 0.6
- **順位も符号も一致しない。**原因は未特定

したがって:

- **ローカル評価でこのレシピの変更の可否を判断してはいけない**
- 判断できるのは本番スコアだけ
- 同一モデル・同一ハーネス内の A/B すら信頼できるか不明

### 見つかった不一致（ただし順位逆転の説明にはならない）

```
本番     pipeline/config.py:53    max_steps_per_episode = 600
ローカル  collect_dpo.py:392       for step in range(300)
```

**ローカル評価器はエピソードに本番の半分の時間しか与えていない。**これ自体は明確なバグ。

ただし「これが OFT を不当に沈めている」という説明は**実測で否定された**：

```
300 歩に到達して失敗した本数（256 本中）
  π₀.₅   73 本 = 28.5%（うち衝突なし 46）
  OFT    57 本 = 22.3%（うち衝突なし 24）
```

**損をしていたのは π₀.₅ の方**で、600 に上げれば π₀.₅ がより多く救われる。
ローカルの順位差はむしろ開くので、逆転の原因は別にある。

**順位逆転の原因は未特定のまま。**

なお当初疑った「評価用サーバに center_crop が無い」は**誤り**だった。
A100 で実際に使われた `oft_server.py` にも `center_crop 0.9` は入っている。
残る差は `unnorm_key` の固定/切替だけで、4 suite の統計は同一なので機能的に等価。

### 残る不一致（未解決）

- 滑らかさ項の重みは非公開（`pipeline/total_score.py` の既定は空で、実体は採点サーバ側）。
  ローカルの `1/(1+|SPARC|)` は自作の代理指標なので、**忠実な総合点はローカルでは作れない**
- 本番のエピソード数は `n_eval_episodes = 20`（ローカルは 4）

---

## 8. 未検証の改善候補

| 案 | 判定 | 根拠 |
|---|---|---|
| **自己蒸留の錨を混ぜる** | 唯一やる価値がある | π₀.₅ の軌跡だけで模倣させると上限が π₀.₅ の水準になる。OFT 自身の成功軌跡を数%混ぜて強みを保つ。失敗モードが保守的（ベース挙動への引き戻し） |
| **fork 修正は SDPA 限定** | 監査 8/23 | 双方向注意の修正は `LlamaSdpaAttention` にしか入っていない。flash_attention_2 / eager は素の causal のまま＝**エラーなしで 28% 相当に縮退**。attn_implementation を触らない。サーバ起動時に選択クラスの assert を推奨 |
| **vendor/prismatic が正本** | 監査 8/23 | vendor 側は diffusers を遅延 import にパッチ済み。**venv の site-packages から上書きコピーするとパッチが消え**、diffusers の無い採点環境で import 即死。vendor→vendor でだけ複製する |
| **pool_oft（OFT産データ）は stride=8** | 監査 8/23 | `PARC_CHUNK_STRIDE=8` を必ず指定。convert は仮定 stride を必ず表示するようにした。π₀.₅ 産(10) と混ぜる場合はソースごとに分けて変換する |
| 末尾パディングの損失マスク | 2026-08-21 に追加 | サンプル末尾の「最後の行動の繰り返し」（要素の 2.43%）を L1 から除外する。`iter_samples` が 6 要素目に `n_real` を返し、学習側で重み付き L1 にする。全 1 マスク時は従来の `L1Loss().mean()` とビット一致（検算済み）。π₀.₅ SFT 側で 18.6% を占め、マスクが正しい修正と確認されたのを移植したもの |
| ~~`PARC_CHUNK_STRIDE` を 10 → 8~~ | **やってはいけない** | 上記のとおり、80% のフレームを壊す。この値は収集時のチャンク長であり、予測チャンク長ではない |
| 教師を「衝突しなかった成功」に絞る | **no-op** | `collect_dpo.py` が最初から `success = done AND not collided` で判定している。実測でも `success ∧ collided` は 1,632 本中 **0 本** |
| `unnorm_key` を per-suite に | **no-op** | 4 suite の統計は実測で同一 |
| ckpt_3000 まで回す | 根拠なし | 2860 で停止しており ckpt_3000 は存在しない。500→2000 で改善した事実はあるが外挿は賭け |

---

## 9. 採点式について（実装から読み取ったもの）

```
Total = success × (1 − collision) × smoothness
success = done AND not collided
```

- **衝突判定の閾値は 1mm**（`pipeline/total_score.py`: `threshold_m: 0.001`）
- 対象物（`obj_of_interest`）は判定から除外される
- 基準位置はゼロ動作 10 ステップ後に取る
- **衝突はエピソードを打ち切らない。**done に到達しても、対象外の物体が 1mm 動いていたら不成功
- smoothness は time / jerk / SPARC / 軌跡長 / 回転の重み付き和。**重みは非公開**

### ベンチマーク側の既知の問題

`LIVING_ROOM_SCENE1/2` の 6 タスク（24 エピソード）は、**ロボットが静止していても物体が落下する**。
`max_disp` が全エピソードで **0.5446 m ちょうど**になり、24/24 が不成功。
評価セットの **9.4% が方策と無関係にゼロ**になる。全参加者に共通と思われる。

---

## 10. 計算コスト

```
学習       A100 40GB × 約35分（3000 step、0.69 秒/step）
マージ     数分
評価       採点環境と同じ L4 相当で 256 本 約 79 分
```

学習そのものは 1 時間かからない。**時間を食うのは評価と、上記の罠のデバッグ。**
