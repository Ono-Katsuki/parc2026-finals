#!/bin/zsh
# ★ 11/20 04:35 通しと同じ作り方の全重ね(見た目 × 視点 × ノイズ)・ホーム始まりの画を作る(sim だけ・nice・1 本 = 2 シャードの通しと同居できる軽さ)。
#   c7_all = 学習用(Qwen の点・視点の網): init は物差しと別の置き場(t3_pool_init_synth・t3_pool_init・t3_u55_train_init・t3_gtr_init_z)、課題ごと 環境 16 × 配置 4、腕はホームへ。
#   c7_ho  = 確かめ用(学習に入れない): 物差しの init(t3_u55_init_h・t3_gtr_init_h)を別の種 953 で、環境 4 × 配置 2。通しの最初の画面と同じ条件の静止画の物差し。
#   c7_arm = 視点の網の保険用: 腕がホームでない配置(C7_HOME なし)、環境 6 × 配置 3。印 C7GEN_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
P=work/t3_pool_init_synth,work/t3_pool_init,work/t3_u55_train_init,work/t3_gtr_init_z
VIS_ONLY="" C7_HOME=1 nice ./venv/bin/python $S/cam_gen7.py $S/c7_ho 0/1 work/t3_u55_init_h,work/t3_gtr_init_h 4 2 953 2>&1 | grep -a "DONE\|作れない\|失敗\|読めず" | tail -5
VIS_ONLY="" C7_HOME=1 nice ./venv/bin/python $S/cam_gen7.py $S/c7_all 0/1 $P 16 4 7 2>&1 | grep -a "DONE\|作れない\|失敗\|読めず" | tail -5
VIS_ONLY="" nice ./venv/bin/python $S/cam_gen7.py $S/c7_arm 0/1 work/t3_pool_init_synth,work/t3_u55_train_init 6 3 8 2>&1 | grep -a "DONE\|作れない\|失敗\|読めず" | tail -5
for d in c7_ho c7_all c7_arm; do echo "$d $(ls $S/$d | grep -c npz) 枚"; done; echo "$(date +%H:%M) C7GEN_DONE"
