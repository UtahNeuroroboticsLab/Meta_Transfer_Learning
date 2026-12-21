"""Two confirmed people only; raw EMG, fixed sliding windows, no target calibration.

Prediction inputs: 1 s causal context at 2 kHz; the 250 ms comparator takes
the trailing quarter of that same context. Prompt labels score windows, never
choose a waveform peak. All four active gestures; rest/transitions unscored.
Train/validation split by whole source trial, never by overlapping windows.
"""
import json
import os
from pathlib import Path
import numpy as np
import torch
import h5py
from scipy.signal import butter,sosfilt,resample_poly
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["UTAH_EMG_ROOT"]) / "00_data_preparation/session_20260826_143555/aligned_h5"
KEEP=[0,1,2,3,4,5,6,7,8,9,11,13,14,15]
FS=2000
HP=butter(4,40,btype="highpass",fs=30000,output="sos")
LP=butter(4,850,btype="lowpass",fs=30000,output="sos")


def load(block):
    ds=torch.load(ROOT/f"Gesture_Trial_Dataset_Labeled_20260826_{block}.pt",map_location="cpu",weights_only=False)
    source=Path(ds["metadata"]["source_file"]).stem.rsplit("_",1)[1]
    path=next(ROOT.glob(f"*_{source}_ns5_aligned.h5"))
    with h5py.File(path,"r") as f:
        raw=f["data"]
        emg=np.asarray(raw[:]).T if raw.shape[0]==32 else np.asarray(raw[:])
    assert emg.shape[1]==32
    # Fixed causal filters applied to the recording; no recording-specific
    # mean, variance, peak or amplitude estimated from the test signal.
    x=resample_poly(sosfilt(LP,sosfilt(HP,emg[:,KEEP],axis=0),axis=0),1,15,axis=0).astype(np.float32)
    rows=[]
    for i,t in enumerate(ds["all_trials"]):
        g=int(t["gesture"])
        if g not in range(4):continue
        cue=np.asarray(t["trainKin_original"])
        if cue.ndim!=2:raise ValueError(cue.shape)
        if cue.shape[1]<4 or cue.shape[1]>32:cue=cue.T
        cue=cue[:,g]>.5
        start,end=int(t["start_idx"]),int(t["end_idx"])
        assert end-start==len(cue)
        windows=[]
        # Fixed 50 ms sample-grid; use only past context. The scoring label
        # requires the trailing 250 ms to be inside the original gesture cue.
        for e in range(((start+7500+1499)//1500)*1500,end+1,1500):
            if e-start<7500 or not cue[e-start-7500:e-start].all():continue
            k=e//15
            # For the 1-s comparison, zero-pad preceding context at the trial
            # boundary so source validation and training cannot share samples.
            first=max((start+14)//15,k-2000)
            available=x[first:k].T
            window=np.zeros((14,2000),np.float32)
            window[:,-available.shape[1]:]=available
            windows.append(window)
        if windows:rows.append((i,g,np.stack(windows)))
    print(block,"actual KDF",source,"eligible trials",len(rows),"windows",sum(len(r[2]) for r in rows),flush=True)
    return rows


def features(x,short):
    if short:x=x[...,-500:]
    chunks=np.split(x,1 if short else 4,axis=-1)
    out=[]
    for z in chunks:
        dz=np.diff(z,axis=-1)
        out.extend([np.mean(np.abs(z),axis=-1),np.sqrt(np.mean(z*z,axis=-1)),
                    np.mean(np.abs(dz),axis=-1),np.mean(z[...,:-1]*z[...,1:]<0,axis=-1),
                    np.mean(dz[...,:-1]*dz[...,1:]<0,axis=-1)])
    return np.concatenate(out,axis=1).astype(np.float64)


def arrays(rows,short):
    x=np.concatenate([features(z,short) for _,_,z in rows])
    y=np.concatenate([np.full(len(z),g) for _,g,z in rows])
    ids=np.concatenate([np.full(len(z),i) for i,_,z in rows])
    return x,y,ids


def fit_svm(x,y,c):
    # One-vs-rest linear SVM, L2 regularization and squared hinge loss.
    # This avoids requiring scikit-learn in the local runtime.
    X=np.c_[x,np.ones(len(x))]
    def solve(g):
        target=np.where(y==g,1.,-1.)
        def obj(w):
            margin=np.maximum(0,1-target*(X@w))
            reg=w.copy();reg[-1]=0
            return .5*(reg@reg)+c*np.mean(margin**2),reg-2*c*(X.T@(margin*target))/len(X)
        opt=minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300})
        if not opt.success:raise RuntimeError(opt.message)
        return opt.x
    w=np.stack([solve(g) for g in range(4)],axis=1)
    return lambda t:(np.c_[t,np.ones(len(t))]@w).argmax(1)


def evaluate(source,target,short):
    tr,va=[],[]
    rng=np.random.default_rng(7)
    for g in range(4):
        group=[r for r in source if r[1]==g]
        order=rng.permutation(len(group))
        assert len(group)>=3
        va.extend(group[i] for i in order[:2]);tr.extend(group[i] for i in order[2:])
    (x,y,_),(v,vy,_),(t,ty,ids)=[arrays(r,short) for r in (tr,va,target)]
    mean,sd=x.mean(0),x.std(0);sd[sd<1e-8]=1
    x,v,t=[(z-mean)/sd for z in (x,v,t)]
    results={}
    def score(name,options):
        setting,fn=max(options,key=lambda z:np.mean(z[1](v)==vy))
        pred=fn(t)
        trial=[(int(ty[ids==i][0]),int(np.bincount(pred[ids==i],minlength=4).argmax())) for i in np.unique(ids)]
        results[name]=dict(setting=setting,validation_window_accuracy=float(np.mean(fn(v)==vy)),
                           test_window_accuracy=float(np.mean(pred==ty)),
                           test_trial_vote_accuracy=float(np.mean([a==b for a,b in trial])))
    design=np.c_[x,np.ones(len(x))]
    opts=[]
    for a in (.01,.1,1,10,100):
        w=np.linalg.solve(design.T@design+a*np.eye(design.shape[1]),design.T@np.eye(4)[y])
        opts.append((a,lambda q,w=w:(np.c_[q,np.ones(len(q))]@w).argmax(1)))
    score("ridge",opts)
    means=np.stack([x[y==g].mean(0) for g in range(4)])
    residual=x-means[y];cov=residual.T@residual/(len(x)-4)
    opts=[]
    for a in (.05,.1,.3,.5,.7,.9,1):
        w=np.linalg.solve((1-a)*cov+a*np.trace(cov)/len(cov)*np.eye(len(cov)),means.T)
        b=-.5*(means*w.T).sum(1)
        opts.append((a,lambda q,w=w,b=b:(q@w+b).argmax(1)))
    score("shrinkage_lda",opts)
    score("linear_svm",[(c,fit_svm(x,y,c)) for c in (.1,1,10,100)])
    return dict(train_trials=len(tr),validation_trials=len(va),test_trials=len(target),test_windows=len(t),results=results)


if __name__=="__main__":
    data={b:load(b) for b in ("143555","150538")}
    results={}
    for source,target in (("143555","150538"),("150538","143555")):
        results[f"{source}_to_{target}"]={}
        for short in (True,False):
            key="250ms" if short else "1s"
            results[f"{source}_to_{target}"][key]=evaluate(data[source],data[target],short)
            print(source,target,key,json.dumps(results[f"{source}_to_{target}"][key]),flush=True)
    (HERE/"standard_cross_person_results.json").write_text(json.dumps(results,indent=2))
