import sys,os,runpy,numpy as np,torch,glob
sys.argv=['mini_dagger.py','eval','--teacher','--list','/dev/null','--out','/dev/null']
g=runpy.run_path('work/t3lite/mini_dagger.py')
enc=g['setup']();Student=g['Student'];Scene=g['Scene'];Teacher=g['Teacher'];goal_vec=g['goal_vec'];rawstate=g['rawstate']
from pathlib import Path
st=Student('work/t3lite/mini/head_0ni.pt',enc)
# 学習のコマでの出力
fs=sorted(glob.glob('work/t3lite/mini/r0/*.npz'))[:1];z=np.load(fs[0])
x=np.concatenate([z['ff'].astype(np.float32)*0,z['fw'].astype(np.float32)*0,z['s'],z['g']],1)
with torch.no_grad(): y=st.net((torch.as_tensor(x,device=enc.dev)-st.mu)/st.sd).reshape(-1,8,7).cpu().numpy()
print('学習のコマ 誤差',np.abs(y-z['y']).mean().round(3));print(' 正解',z['y'][0,0].round(2),' 出力',y[0,0].round(2));print(' s',z['s'][0].round(3),' g',z['g'][0].round(3))
n='A_LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate'
bp=sorted(Path('work/t3lite/gtr_bddl').glob('A_LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate*'))[0]
sc=Scene(bp);sc.reset(1000);T=Teacher();T.z0=float(sc.o0[2])
print('物',sc.o0.round(3),'目標',None if sc.tgt is None else sc.tgt.round(3))
for t in range(120):
    a=st.act(sc);b=T.act(sc.eef(),sc.op(),sc.tgt)
    if t%16==0:
        print(t,'手先',sc.eef().round(3),'s',rawstate(sc.o).round(2)[3:6],'g',goal_vec(sc,sc.eef())[:3].round(3),'生徒',a.round(2),'先生',b[:3].round(2),b[6],T.ph)
    sc.step(a)
os._exit(0)
