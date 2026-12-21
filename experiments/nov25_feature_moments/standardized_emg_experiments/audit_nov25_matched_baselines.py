"""Classical baseline using exact cached Meta adapter inputs and source split."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import diagnose_coral_waveforms as d
m = d.m
base = d.ROOT/"05_cross_user_generalization/results/within_day_D25_Nov"
protocol = next(r for r in json.loads((base/"summary_checkpoint.json").read_text())["runs"]
                if r["method"]=="meta_coral" and r["source_blocks"]==6)
records = torch.load(base/"preprocessed_records.pt",map_location="cpu",weights_only=False)
train,val = m.split_pool(records,protocol["pool"],"meta")
test = [r["meta"] for r in records[protocol["holdout"]]]
assert protocol["holdout"] not in protocol["pool"]
assert [len(train),len(val),len(test)]==[239,60,50]

def hashes(rows):
    return {hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for x,_ in rows}
a,b,c = map(hashes,(train,val,test))
overlaps = dict(train_val=len(a&b),train_test=len(a&c),val_test=len(b&c))
assert not any(overlaps.values()), overlaps

def arrays(rows):
    return m.p.arrays(m.p.ridge_rows([(x,y,i) for i,(x,y) in enumerate(rows)]))

(x,y),(v,vy),(t,ty) = map(arrays,(train,val,test))
mu,sd=x.mean(0),x.std(0)
sd[sd<1e-8]=1
x,v,t=[(f-mu)/sd for f in (x,v,t)]
means=np.stack([x[y==g].mean(0) for g in range(5)])
res=x-means[y]
cov=res.T@res/(len(x)-5)
scale=np.trace(cov)/len(cov)
predictions={}
def record(name, options):
    setting, vp, tp = max(options,key=lambda row:np.mean(row[1]==vy))
    predictions[name] = dict(setting=setting,validation_accuracy=float(np.mean(vp==vy)),
                             test_accuracy=float(np.mean(tp==ty)))
options=[]
for alpha in (.05,.1,.3,.5,.7,.9,1):
    w=np.linalg.solve((1-alpha)*cov+alpha*scale*np.eye(len(cov)),means.T)
    bias=-.5*(means*w.T).sum(1)
    options.append((alpha,(v@w+bias).argmax(1),(t@w+bias).argmax(1)))
record("shrinkage_lda",options)
options=[]
design=np.c_[x,np.ones(len(x))]
for lam in (.01,.1,1,10,100):
    w=np.linalg.solve(design.T@design+lam*np.eye(design.shape[1]),design.T@np.eye(5)[y])
    options.append((lam,(np.c_[v,np.ones(len(v))]@w).argmax(1),(np.c_[t,np.ones(len(t))]@w).argmax(1)))
record("ridge",options)
try:
    from sklearn.svm import SVC
except ImportError:
    predictions["svm"]={"status":"scikit-learn unavailable in experiment runtime"}
else:
    options=[]
    for kernel in ("linear","rbf"):
        for C in (.01,.1,1,10,100):
            clf=SVC(C=C,kernel=kernel).fit(x,y)
            options.append(([kernel,C],clf.predict(v),clf.predict(t)))
    record("svm",options)
result=dict(holdout=protocol["holdout"],split_counts=[len(train),len(val),len(test)],exact_waveform_hash_overlaps=overlaps,
            input="same cached pre-adapter 14-channel 1-second Meta input; engineered features; training-only standardization",
            results=predictions)
m.atomic_write(here/"nov25_matched_classical_audit.json",result)
print(json.dumps(result),flush=True)
