"""Can the robot physically get up? A search over motor targets, without learning.

    python scripts/get_up_search.py back|front|side [max torque] [seconds]

Cross-entropy method on 7 joint targets, 0.32 s each, for the flexible robot. A found way
up proves that it is possible; finding none is only evidence. No policy uses its movements.
"""
import sys,time,numpy as np,mujoco
from bipedal_rl.robot import Biped
side = sys.argv[1]; torque = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4; limit = float(sys.argv[3]) if len(sys.argv) > 3 else 80.0; from bipedal_rl.robot import load_config; r=Biped(load_config(flexible=True)); m,d=r.model,r.data
m.actuator_forcerange[:]=[-torque,torque]
r.reset()
ang={'back':(0,-90),'front':(0,90),'side':(90,0)}[side]
r.reset(lift=.12,roll=np.radians(ang[0]),pitch=np.radians(ang[1]))
r.data.qpos[2]=.12; mujoco.mj_forward(m,d)
for _ in range(75): r.step()
q0,v0=d.qpos.copy(),d.qvel.copy(); print(side,'start tilt',round(np.degrees(r.tilt)),'height',round(r.torso_height,3),flush=True)
sym=side!='side'; K=7; n=3 if sym else 6; lo,hi=r.joint_low,r.joint_high; rng=np.random.default_rng(0)
def run(x,full=False):
    mujoco.mj_resetData(m,d); d.qpos[:]=q0; d.qvel[:]=v0; mujoco.mj_forward(m,d); X=np.clip(x.reshape(K,n),-1,1); best=0;s=0
    for k in range(K+4):
        t=(np.tile(X[k],2) if sym else X[k]) if k<K else None
        r.set_targets(lo+(t+1)/2*(hi-lo) if t is not None else r.nominal)
        for _ in range(4):
            r.step(substeps=20)   # 0.08 s
        u=np.cos(r.tilt); h=r.torso_height/r.nominal_height; best=max(best,u+h); 
        if k>=K+2: s+=(u+h)/2
    ok=np.degrees(r.tilt)<15 and r.torso_height>.85*r.nominal_height and not r.body_touches_floor()
    return s+.3*best+2*ok,ok
top=(-9,None,False);wins=0;T=time.time()
for restart in range(6):
    mu=np.zeros(K*n);sd=np.ones(K*n)*.8
    for it in range(40):
        P=mu+sd*rng.normal(size=(80,K*n)); R=[run(p) for p in P]; f=np.array([a for a,_ in R]); e=np.argsort(-f)[:12]
        mu=.2*mu+.8*P[e].mean(0); sd=.2*sd+.8*P[e].std(0)+.02
        if f[e[0]]>top[0]: top=(f[e[0]],P[e[0]],R[e[0]][1])
        if time.time()-T>limit : break
    if top[2] or time.time()-T>limit: break
run(top[1]); print(side,'torque limit',torque,'stood up:',bool(top[2]),'| best end: tilt',round(np.degrees(r.tilt)),'height share',round(r.torso_height/r.nominal_height,2),'restarts',restart+1,'seconds',round(time.time()-T),flush=True)
