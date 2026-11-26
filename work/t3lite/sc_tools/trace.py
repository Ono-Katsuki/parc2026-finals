import sys,json,glob; sys.argv=['x']; sys.path.insert(0,'work/t3lite')
import mini3 as X, mini_dagger as M, numpy as np, torch
from pathlib import Path
X.guard(); sn=X.Sense('work/t3lite/refd/dref2.pt'); rng=np.random.default_rng(0)
R=[r for f in glob.glob('work/t3lite/mini/teacher_u40_*.json') for r in json.load(open(f)) if r['success']]
for r in R[:4]:
    n=r['task']; ep=r['ep']; bp=Path('work/t3_u55')/f'{n}.bddl'; ip=Path('work/t3_u55_init')/f'{n}.pruned_init'; sc=M.Scene(bp,torch.load(ip,weights_only=False)); sc.reset(ep)
    prior=np.r_[sc.o0+rng.normal(0,.03,3)*[1,1,.5], sc.tgt+rng.normal(0,.045,3)*[1,1,.5]]; T=M.Teacher(); print('==',n[:70],ep,'o0',np.round(sc.o0,3),'tgt',np.round(sc.tgt,3),'見当',np.round(prior,3))
    while sc.t<M.MAXS and not sc.done:
        e=sc.eef(); r0,r1,lf=sn(sc.o,prior); oh=e+r0; L=lf>0; o0h=np.r_[prior[:2],oh[2]-(.05 if L else 0)]; w=float(sc.o['robot0_gripper_qpos'][0]); a=T.act(e,oh,e+r1,w,o0h); tp=sc.op()
        if sc.t%20==0: print(sc.t,'e',np.round(e,3),'真の物-手',np.round(tp-e,3),'推定-手',np.round(r0,3),'lf',round(lf,1),'w',round(w,3),'a',np.round(a[:3],2),int(a[6]))
        sc.step(a)
    print('結果',sc.ok(),sc.lift,sc.eemin); sc.env.close()
