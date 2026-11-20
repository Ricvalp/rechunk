"""Cross-distribution forecasts from the same verified physical anchor."""
import numpy as np

from rechunk.data import history
from rechunk.models import forecast
from .common import execute, measured_history, physical_errors


def local_forecasts(ds,b,predictor,ensemble,calibration,cfg,seed,fresh_policy,candidate):
    ep=ds.episode(b.eid)
    L,K,B,Lf=[cfg[k] for k in ('L','K','B','L_f')]
    n=K+B+Lf
    expert=np.asarray(ep.actions[b.t:b.t+n])
    angle=np.random.default_rng(seed).uniform(0,2*np.pi)
    mag=(0,2,5,10,20) if ds.task=='pusht' else (0.,.125,.25,.50)
    variants={}
    for m in mag:
        for mode in (('fixed','smooth') if m else ('fixed',)):
            theta=angle+(np.linspace(0,np.pi/2,K) if mode=='smooth' else np.zeros(K))
            commands=expert.copy()
            commands[:K]+=m*np.stack((np.cos(theta),np.sin(theta)),-1)
            variants[f'perturb-{m:g}-{mode}']=(commands,float(m))
    mask=np.ones(2*L-1,dtype='f')
    fresh=fresh_policy.sample(np.r_[b.history,mask],None,np.random.default_rng(seed).normal(size=(cfg['H'],2)).astype('f'),cfg['M'])
    for name,chunk in [('F',fresh),('R',b.chunk)]:
        # If B+Lf extends past H, resume the same recorded continuation.
        variants[name]=(np.concatenate((chunk[:n],expert[len(chunk):n])),None)
    variants['optimizer']=(np.concatenate((b.chunk[:K],candidate['final_commands'],expert[K+B:n])),None)
    variants['unchanged']=(np.concatenate((b.chunk[:K],expert[K:])),None)
    records={}
    for name,(commands,magnitude) in variants.items():
        env=b.open_env()
        try:
            commands=np.array([env.project(u) for u in commands])
            actual,issued,infos=execute(env,commands)
        finally: env.close()
        pred=forecast(ds,predictor,b.history,commands,images=b.initial_rgb)
        observed=[*b.observations]
        acts=[*b.issued]
        reached=[]
        for x,u in zip(actual,issued):
            reached.append(measured_history(ds,observed,acts,L)[0])
            observed.append(x)
            acts.append(u)
        hh=np.concatenate(([b.history],pred['history'][:-1]),axis=0)
        member_x=[forecast(ds,model,b.history,commands,images=b.initial_rgb)['obs'] for model in ensemble]
        spread=(
            np.sqrt(np.mean(np.var(member_x,axis=0),axis=-1)) if len(member_x)>1 else None)
        truth=np.asarray(actual)
        end=len(truth)
        def support_distances(ds,calibration,h,u):
            nearest,kth=calibration.support.query(h,u)
            return dict(nearest=nearest,kth=kth)
        rec=dict(issued=issued,commands=commands,actual=actual,predicted=pred['native'],
                 physical_errors=physical_errors(ds.task,truth,pred['native'][:end]),ensemble_rms=spread,
                 magnitude=magnitude,actual_edit=np.linalg.norm(commands-expert,axis=-1),
                 support_predicted=support_distances(ds,calibration,hh,commands),
                 support_actual=support_distances(ds,calibration,np.asarray(reached),issued),
                 initial_reference_rms=np.sqrt(np.mean((b.history-history(ep,b.t,L,ds.norm)[0])**2)),
                 infos=infos,native_steps=end)
        records[name]=rec
    return records
