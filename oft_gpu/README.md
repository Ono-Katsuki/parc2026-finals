# oft_gpu — 配布GPU環境で OFT の Track1-3 検証を連続実行する

RTX PRO 6000 Blackwell / Jupyter 型 / 本選1 の GPU 上限 60h。
チェーン1周の目安 12〜18h(学習 ~3h + 評価 ~10h)。

## 流れ

```
Mac:  bash oft_gpu/pack_payload.sh          # 約24GB を HF 私設repoへ(採取完了前でも可)
      bash oft_gpu/pack_payload.sh rev      # 反転プール完成後に追加
box:  chain.ipynb のセル1(トークン) → セル2(チェーン)
```

セル2 が走っている間はセッションが延命される。死んだら再実行=途中から。
成果物は `~/data/parc/`(adapters / results / logs)に置き、要所で `parc-home-sync data-push`。

## チェーンの中身(打ち手リスト対応)

| ステージ | 内容 | 打ち手 |
|---|---|---|
| s00-03 | 環境調査・payload/ベース取得・venv+EGL 検証(274倍罠のベンチ込み) | — |
| s10 | 反転プール→dpo形式 / T2 mix(dpo+pool_pi05 RIS) / F5 mix(全部) | F23/F35(自前版)/F5 |
| s15 | 20step ベンチでバッチ決定(「見積もりで決めない」) | F13系 |
| s20 | 学習 3レッグ×seed2、2000step 固定、アダプタは即 ~/data へ | F5/F23 |
| s30 | マージ(差分非ゼロ検証)+ 2ラン soup | F12 |
| s40 | 提出 zip 生成(compile検査・パス潰し・20GB検査) | 提出検査 |
| s50 | **公式 evaluate.sh** で zip を端到端評価(採点同型) | F26系/F29 |
| s60 | 大規模対応評価: T3=holdout50×2+公式例題×4(soup/素も=F29)、T1/T2=paired 40/20タスク×4ep | F13/F29 |
| s70 | 推論ノブ A/B: F6(継ぎ目平滑 k=2,4)/F7(接触前減速)。soup 基準・同シード | F6/F7 |
| s80 | 集計: Track×モデル表・対応比較・タスク別 advantage 表 | F10 |

見送った保留打ち手: F8(OFT は決定的推論なので2回平均が同値)・F15 best-of-K(選別器が無い)・
F11 ReST(本選2)・F28 MimicGen(重い)・F24/F25(LB運用でbox外)。

## 設定ノブ(セル2の環境変数)

- `LEGS="t3 t3m t2 f5 d18"` レッグ選択。プール未着のレッグは自動スキップ
- `d18` = F18 DAgger貼り替え蒸留(OFT自身のロールアウト3,128場面に教師πの8歩チャンクを貼付、44%が生徒の失敗場面)。境界抽出済みでstride不要、ローダ自動判別
- `t3m` = 反転 + 合成(v6ノイズσ0.08 881ep + フライパンDropRepick 21ep)。`T3M_V5=1` で v5(700ep) も混ぜる。
  t3(反転のみ) との paired A/B で「手続きデモの行動様式が OFT でも害か」を判定する
- `SEEDS="0 1"` / `STEPS=2000` / `RUN_AB=1`
- `HF_PAYLOAD=katsukiono/parc2026-box`

## 既知の罠(このチェーンが踏まないように作った所)

1. transformers fork 必須 → vendor 同梱を使用(setup で 'Moo Jin' を grep 検証)
2. bf16 凍結 → train_oft_sft が fp32 master を持つ(既存実装)
3. EGL vendor 未設定で描画274倍遅 → setup が描画ベンチで assert
4. peft のまま保存 → merge_oft が差分非ゼロを検証
5. _name_or_path のパス漏れ → merge/soup/zip の3箇所で潰す
6. ast.parse の検査漏れ → zip は compile() で検査
7. 共用 T1_TASKS.csv レース → 本チェーンは csv を使う評価が無い(bddl直/タスクtxt)

## 判断規約

- T2 の採否: tier2 の対応比較(40タスク×4ep=160対)で不一致数を見る。±10対未満は誤差。
- tier1 の overall はローカル重み不明のため**参考値**(衝突判定だけ本番同一)。
- **提出するビットは box で評価したビット**。マージ再現はビット一致しない(実測)ので、
  採用モデルは `~/data` に data-push して Mac へ回収し、その zip を提出する。
- LB は①動作確認②重み学習のみ。モデル選抜はローカル対応比較で。

## bal レッグ(7カテゴリ均等配合、2026-09-05)
1. Mac: `./venv/bin/python work/make_lang_pool.py`(pool_lp の clean × LIBERO-plus 言い換え bddl → work/pool_lp_lang、約1,600本/1.5GB)
2. `./venv/bin/python oft_gpu/make_mix.py --leg bal --cap 1500 --sources work/pool_pi05,work/pool_oft,work/pool_t2boost,work/pool_lp --lang-pool work/pool_lp_lang --tc work/evalcfg/tc.json --out work/data_bal --meta-out work/task_meta_bal.json`(`--dry` で配合表だけ。出力は symlink + `GROUPS.json` + 群別 `SELECT.json` + `MIX.md`)。`--cats "Light Conditions,Background Textures,Language Instructions"` で T1 の 3 カテゴリだけを均等に採る(t1bal レグ。`runpod_train.sh` は `LEG=t1bal BAL_CATS=... BAL_CAP=2500` で呼ぶ。RUNPOD.md「学習」)
3. data_bal/ は収集チャンク長が違うソースを **stride10/**(π産: pool_pi05,t2boost) **stride8/**(OFT産: pool_oft) **human/**(人手 lp,lp_lang、境界無し・密度合わせで10) に分けてある。変換(convert_data.iter_samples)はトレーナー内で群ごとに `CHUNK_STRIDE` を切り替えて回し結合する(`--self-data/--self-stride` と同じ方式)。単体で回すなら `PARC_CHUNK_STRIDE=10 … --data data_bal/stride10`、`=8 … --data data_bal/stride8`、`=10 … --data data_bal/human` の3回。
4. 学習: `PYTHONPATH=$KIT/oft python oft/train_oft_sft.py --data $ROOT/data_bal --meta $ROOT/task_meta_bal.json --loader $KIT/work …`(`GROUPS.json` があると `PARC_CHUNK_STRIDE`/`PARC_BOOST_CAT` は無視。均等化・複製重みは SELECT.json で確定済み)。box では `LEGS="bal"`/`balb`(1万step) で s10→s20 に乗る。
5. 上限未達カテゴリはエピソード複製で cap に揃える(トレーナーはフレーム一様抽出なので複製=重み)。Objects Layout は約10倍なので `--max-dup 4` 等で頭打ちにする判断もある(MIX.md の「扱い」列を見る)。

## π₀.₅ T3 チェーン(2026-09-04)
Mac の chain4(公式init起点の手続きデータ 1,218本・2,000step)が公式4タスク 7/100 を出したので、box で規模を上げる用。
1. Mac: `bash oft_gpu/pack_payload.sh pi`(kit に finals_pi と work/repack/vendor を含める + pool_t3_official_all 3.0GB)
2. box: `!HF_PAYLOAD=<hfユーザ>/parc2026-box bash /work/kit/oft_gpu/pi_chain.sh 2>&1 | tee -a ~/data/parc/pi_chain.log`
   (box_chain.sh の s01/s03 済みが前提。π 側は venv_pi を別に作る。ノブ: TAG/STEPS/KNOISE/BATCH/EVAL_BASE=1)
   ベンチ→学習(fast trainer, cuda)→checkpoint→公式4タスク×25ep(init注入)+holdout。結果は ~/data/parc/results/pi_t3_<TAG>_*.json
