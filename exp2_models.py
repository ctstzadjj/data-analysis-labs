"""Reproduce Titanic KNN and manually implemented ANN experiment."""
import json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "exp2"
SEED, EPOCHS, BATCH = 20261102, 450, 32
KS = (3, 5, 7, 11)
RATES = (0.1, 0.01, 0.001, 0.0001)

def read_inputs():
    tr = pd.read_csv(DATA / "titanic_student_train_polluted.csv")
    te = pd.read_csv(DATA / "titanic_student_test_polluted.csv")
    ytest = pd.read_csv(DATA / "titanic_teacher_test_ground_truth.csv")
    assert len(tr) == 445 and len(te) == len(ytest) == 446
    assert list(tr.columns) == ["Survived", *te.columns]
    assert list(ytest.columns) == ["Survived"]
    assert set(tr.Survived) == set(ytest.Survived) == {0, 1}
    return tr, te, ytest.Survived.to_numpy(dtype=int)

def clean(df):
    d = pd.DataFrame(index=df.index)
    cls = df.Pclass.astype("string").str.strip().str.lower().replace(
        {"first": "1", "second": "2", "third": "3"})
    d["Pclass"] = cls.where(cls.isin(["1", "2", "3"]), "Unknown")
    sex = df.Sex.astype("string").str.strip().str.lower().replace(
        {"f": "female", "woman": "female", "m": "male", "man": "male"})
    d["Sex"] = sex.where(sex.isin(["female", "male"]), "Unknown")
    port = df.Embarked.astype("string").str.strip().str.lower().replace(
        {"southampton": "s", "cherbourg": "c", "queenstown": "q"})
    d["Embarked"] = port.str.upper().where(port.isin(["s", "c", "q"]), "Unknown")
    for col, lo, hi in (("Age",0,80),("SibSp",0,8),("Parch",0,6),("Fare",0,600)):
        v = pd.to_numeric(df[col], errors="coerce")
        d[col] = v.where(v.between(lo, hi), np.nan)
    cabin = df.Cabin.astype("string").str.strip().str.upper()
    d["Cabin"] = cabin.fillna("Unknown").replace("", "Unknown")
    d["Deck"] = cabin.str[0].where(cabin.str[0].isin(list("ABCDEFG")), "Unknown")
    return d

def audit(raw, cleaned):
    return [{"column": c, "raw_missing": int(raw[c].isna().sum()),
             "clean_missing": int(cleaned[c].isna().sum()),
             "raw_unique": int(raw[c].nunique(dropna=True)),
             "clean_unique": int(cleaned[c].nunique(dropna=True))}
            for c in raw.columns if c != "Survived"]

class Preprocessor:
    def fit(self, d):
        self.age_all, self.fare_all = float(d.Age.median()), float(d.Fare.median())
        self.age_group = {}
        for key, part in d.groupby(["Sex", "Pclass"]):
            x = part.Age.dropna()
            self.age_group[key] = float(x.median()) if len(x) >= 3 else self.age_all
        self.fare_group = {}
        for key, part in d.groupby("Pclass"):
            x = part.Fare.dropna()
            self.fare_group[key] = float(x.median()) if len(x) >= 3 else self.fare_all
        x, self.names = self.features(d)
        self.mean, std = x.mean(0), x.std(0)
        self.scale = np.maximum(std, 0.5)
        self.scale[std < 1e-12] = 1
        return self

    def features(self, d):
        d = d.copy()
        for c in ("Age","Fare","SibSp","Parch"):
            d[c+"_missing"] = d[c].isna().astype(float)
        d["Age"] = [self.age_group.get((r.Sex,r.Pclass),self.age_all)
                    if pd.isna(r.Age) else r.Age for r in d.itertuples()]
        d["Fare"] = [self.fare_group.get(r.Pclass,self.fare_all)
                     if pd.isna(r.Fare) else r.Fare for r in d.itertuples()]
        d["SibSp"], d["Parch"] = d.SibSp.fillna(0), d.Parch.fillna(0)
        family = 1+d.SibSp+d.Parch
        x = pd.DataFrame({
            "age":d.Age, "sibsp":d.SibSp, "parch":d.Parch,
            "log_fare":np.log1p(d.Fare), "family_size":family,
            "log_fare_per_person":np.log1p(d.Fare/family),
            "child":(d.Age<16).astype(float), "alone":(family==1).astype(float),
            "large_family":(family>=5).astype(float),
            "female_age":(d.Sex=="female").astype(float)*d.Age,
            **{c.lower()+"_missing":d[c+"_missing"] for c in ("Age","Fare","SibSp","Parch")}},
            index=d.index)
        for c, vals in (("Pclass",("1","2","3","Unknown")),
                        ("Sex",("female","male","Unknown")),
                        ("Embarked",("S","C","Q","Unknown")),
                        ("Deck",(*"ABCDEFG","Unknown"))):
            for v in vals:
                x[f"{c}_{v}"] = (d[c]==v).astype(float)
        a=x.to_numpy(dtype=float)
        assert np.isfinite(a).all()
        return a,list(x.columns)

    def transform(self,d):
        x,names=self.features(d)
        assert names==self.names
        return (x-self.mean)/self.scale

def knn_predict(x,y,xt,k):
    d2=np.maximum((xt*xt).sum(1)[:,None]+(x*x).sum(1)[None,:]-2*xt@x.T,0)
    near=np.argsort(d2,axis=1,kind="stable")[:,:k]
    return (y[near].mean(1)>=0.5).astype(int)

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40,40)))

class ANN:
    def __init__(self,n,seed):
        rng=np.random.default_rng(seed)
        dims=(n,16,8,1)
        self.w=[rng.normal(0,np.sqrt(2/dims[i]),(dims[i],dims[i+1])) for i in range(3)]
        self.b=[np.zeros((1,dims[i+1])) for i in range(3)]
    def forward(self,x):
        z1=x@self.w[0]+self.b[0]; a1=np.maximum(z1,0)
        z2=a1@self.w[1]+self.b[1]; a2=np.maximum(z2,0)
        z3=a2@self.w[2]+self.b[2]; p=sigmoid(z3)
        return x,z1,a1,z2,a2,z3,p
    def step(self,x,y,rate):
        a0,z1,a1,z2,a2,z3,p=self.forward(x)
        d3=(p-y[:,None])/len(y); dw3=a2.T@d3; db3=d3.sum(0,keepdims=True)
        d2=(d3@self.w[2].T)*(z2>0); dw2=a1.T@d2; db2=d2.sum(0,keepdims=True)
        d1=(d2@self.w[1].T)*(z1>0); dw1=a0.T@d1; db1=d1.sum(0,keepdims=True)
        for i,dw,db in ((0,dw1,db1),(1,dw2,db2),(2,dw3,db3)):
            self.w[i]-=rate*dw;self.b[i]-=rate*db
    def loss(self,x,y):
        z=self.forward(x)[-2].ravel()
        return float(np.mean(np.logaddexp(0,z)-y*z))
    def predict(self,x):
        return (self.forward(x)[-1].ravel()>=0.5).astype(int)

def run():
    raw,raw_test,truth=read_inputs()
    tr,te=clean(raw),clean(raw_test)
    prep=Preprocessor().fit(tr)
    x,xt=prep.transform(tr),prep.transform(te)
    y=raw.Survived.to_numpy(dtype=int)
    knn=[]
    for k in KS:
        timings=[]
        for _ in range(31):
            t=time.perf_counter();pred=knn_predict(x,y,xt,k)
            timings.append(time.perf_counter()-t)
        knn.append({"k":k,"seconds_median":float(np.median(timings[1:])),
                    "correct":int((pred==truth).sum()),"accuracy":float((pred==truth).mean())})
    ann=[]
    for rate in RATES:
        model=ANN(x.shape[1],SEED)
        rng=np.random.default_rng(SEED+1)
        losses=[model.loss(x,y)];t=time.perf_counter()
        for epoch in range(EPOCHS):
            order=rng.permutation(len(y))
            for batch in np.array_split(order,range(BATCH,len(y),BATCH)):
                model.step(x[batch],y[batch],rate)
            losses.append(model.loss(x,y))
        pred=model.predict(xt)
        ann.append({"learning_rate":rate,"seconds_training":time.perf_counter()-t,
                    "correct":int((pred==truth).sum()),"accuracy":float((pred==truth).mean()),
                    "initial_loss":losses[0],"final_loss":losses[-1],"losses":losses})
    result={"seed":SEED,"train_rows":len(tr),"test_rows":len(te),
            "train_positive":int(y.sum()),"test_positive":int(truth.sum()),
            "features":prep.names,"train_columns":audit(raw,tr),"test_columns":audit(raw_test,te),
            "knn":knn,"ann":ann,"ann_architecture":[x.shape[1],16,8,1],
            "ann_epochs":EPOCHS,"ann_batch":BATCH,
            "knn_timing":"median of 30 runs after warmup; full 446-row prediction per run",
            "versions":{"Python":platform.python_version(),"NumPy":np.__version__,"pandas":pd.__version__}}
    (ROOT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"features":len(prep.names),"knn":knn,"ann":[{k:v for k,v in a.items() if k!="losses"} for a in ann]},indent=2))
    return result

if __name__=="__main__":run()
