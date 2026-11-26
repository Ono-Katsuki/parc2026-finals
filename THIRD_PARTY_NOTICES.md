# 第三者のソフトウェア・モデル・データ

## このリポジトリに入っているもの

| もの | 場所 | 出どころ・ライセンス | 書き換え |
|---|---|---|---|
| LeRobot 0.6.0(Hugging Face) | `finals_pi/vendor/lerobot/` | Apache License 2.0。全文は `finals_pi/vendor/lerobot/LICENSE` | Python 3.10 で読めるように、PEP 695 の型の書き方と typing の 3.11 以降の名前だけを書き換えた。実行時の処理は変えていない |
| 提出サーバの骨組み | 各 `policy_server.py` | 運営の公開リポジトリ matsuolab/PARC2026_pre の `submission_template/policy_server.py` を土台にしている | `MyPolicy` の中身を書いた |
| 運営のファイルへの変更 | `patches/organizer_base.diff` | 同上(変更前の行を数行含む) | — |
| LIBERO-plus への手元の変更 | `patches/libero_plus_local.diff` | https://github.com/sylvestf/LIBERO-plus (変更の前後の行を含む) | macOS で ImageMagick が無くても読み込めるようにする変更など |

提出パッケージに同梱したライセンス文書の写しは `oft_gpu/licenses_r3/` にあります。

## 入っていないが、使ったもの

| もの | 出どころ・ライセンス |
|---|---|
| π₀.₅ の重み | `lerobot/pi05_libero_finetuned_v044`(Hugging Face、revision `7152f13e34c6c115d808aea0e5d08aca74eac14b`)。Gemma Terms of Use。トークナイザは `google/paligemma-3b-pt-224` |
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B`(revision `2fc06364715b967f1860aea9cf38778875588b17`)。Apache License 2.0 |
| DINOv2-small | `facebook/dinov2-small`(revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`)。Apache License 2.0 |
| OpenVLA-OFT(R1・R2 とデモの収集) | `Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata`。表記は MIT、土台の言語モデルは Llama 2 |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO 。MIT License。人手デモのデータセットは CC BY 4.0 |
| LIBERO-plus | https://github.com/sylvestf/LIBERO-plus 。Hugging Face のデータセットカードの表記は MIT(GitHub のリポジトリには LICENSE ファイルが無い) |
