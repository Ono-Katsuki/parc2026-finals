# 第三者のモデル・ソフトウェア・データ(Track 1 / Track 2 提出パッケージ)

このパッケージには、次の第三者の成果物と、それを私たちが書き換えたものが入っている。

## 1. 方策の重み `model_weights/policy` — Gemma Terms of Use

- 出どころ: `lerobot/pi05_libero_finetuned_v044`(Hugging Face、revision `7152f13e34c6c115d808aea0e5d08aca74eac14b`、license: gemma)。
  系譜: `google/paligemma-3b-pt-224` → `lerobot/pi05_base` → `lerobot/pi05_libero_base` → `lerobot/pi05_libero_finetuned_v044`。
- **改変の告知**: 同梱の重みは、上の公開重みを私たちが追加学習(ファインチューニング)で書き換えたもので、元の配布物と同じではない(Gemma Terms of Use 3.1 の 3)。
- **利用の制限の告知**: この重みは Gemma の Model Derivative で、Gemma Terms of Use 3.2 の利用の制限(Gemma Prohibited Use Policy、gemma.ai/resources/prohibited_use_policy)が、受け取った方の利用と再配布にも引き続きかかる(同 3.1 の 1)。
- 規約の写しは `GEMMA_TERMS_OF_USE.md`(gemma.ai/resources/terms、Last modified: April 1, 2026。同 3.1 の 2)、告知文は `NOTICE`(同 3.1 の 4)。

## 2. トークナイザ `model_weights/hf_cache` — Gemma Terms of Use

- `google/paligemma-3b-pt-224`(revision `35e4f46485b4d07967e7e9935bc3786aad50687c`)のトークナイザのファイル。書き換えていない。規約は 1 と同じ。

## 3. `vendor/lerobot` — Apache License 2.0

- Hugging Face LeRobot 0.6.0。ライセンスの全文(LeRobot が引く第三者の告知を含む)は `vendor/lerobot/LICENSE`。
- **改変の告知**(Apache License 2.0 の 4(b)): 採点環境の Python 3.10 で読めるように、PEP 695 の型の書き方と、typing の 3.11 以降の名前だけを書き換えた。実行時の処理は変えていない。

## 4. 学習データ

- 手本は私たちがシミュレータの中で作った。シミュレータと課題の定義は LIBERO(MIT License)と LIBERO-plus(Hugging Face のデータセットカードの宣言は MIT)。
- 手本の出どころ(どれもシミュレータの中で成功を確かめた本だけ):
  (a) 私たちが追加学習した方策の成功したロールアウト(π₀.₅ の追加学習と、下の OpenVLA-OFT の追加学習)、
  (b) LIBERO の公開の人手デモの行動列をシミュレータで再生したもの、
  (c) シミュレータの本当の位置を使う手続きの先生(縁つまみ・直線の運びなど)が作った本、
  (d) 成功した行動列を、物理が同じで見た目だけ違う変種で再生したもの。
  これらを、時間の付け直し・平滑化のあと、採点と同じ条件で再生し直して成功した本だけ使った。
- (a) の一部は、`Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`(MIT License。土台の言語モデルは Llama 2)を私たちが追加学習した方策のロールアウト。その重みはこのパッケージに入れていない。

そのほかの依存(`requirements.txt`)は採点環境が PyPI から入れるもので、このパッケージには入れていない。
