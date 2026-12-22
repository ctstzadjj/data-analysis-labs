"""Reproduce the fixed A-versus-second comparison; no hyperparameter search."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import exp1_logistic as model

def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return float("nan")

def clean(raw):
    cls = str(raw["Pclass"]).strip().lower()
    sex = str(raw["Sex"]).strip().lower()
    sex = {"f": "female", "woman": "female", "m": "male", "man": "male"}.get(sex, sex)
    port = str(raw["Embarked"]).strip().lower()
    port = {"s": "S", "southampton": "S", "c": "C", "cherbourg": "C",
            "q": "Q", "queenstown": "Q"}.get(port, "Unknown")
    cabin = raw["Cabin"].strip().upper()
    d = dict(pclass=int(cls) if cls in {"1", "2", "3"} else None,
             sex=sex, embarked=port, cabin=cabin or "Unknown",
             deck=cabin[0] if cabin and cabin[0] in "ABCDEFG" else "Unknown")
    for source, target, maximum in [("Age", "age", 80), ("Fare", "fare", 600),
                                     ("SibSp", "sibsp", 8), ("Parch", "parch", 6)]:
        v = num(raw[source])
        d[target] = v if 0 <= v <= maximum else float("nan")
    return d

def grouped_folds(raw, labels, n_folds=5, seed=17):
    """Keep identical cleaned passengers in one fold and balance class counts."""
    groups = defaultdict(list)
    for i, r in enumerate(raw):
        canonical = clean(r)
        # Group identity is fixed independently of the imputation experiment.
        original_class = str(r["Pclass"]).strip().lower()
        original_class = {"first": "1", "second": "2", "third": "3"}.get(original_class, original_class)
        canonical["pclass"] = int(original_class) if original_class in {"1", "2", "3"} else None
        key = tuple("missing" if isinstance(v, float) and not np.isfinite(v) else v
                    for v in canonical.values())
        groups[key].append(i)
    parts = list(groups.values())
    rng = np.random.default_rng(seed)
    rng.shuffle(parts)
    parts.sort(key=len, reverse=True)
    sizes = np.zeros(n_folds)
    counts = np.zeros((n_folds, 2))
    totals = np.bincount(labels.astype(int), minlength=2)
    folds = [[] for _ in range(n_folds)]
    for ids in parts:
        group_counts = np.bincount(labels[ids].astype(int), minlength=2)
        j = min(range(n_folds), key=lambda k: (
            np.sum(((counts[k]+group_counts)/totals)**2-(counts[k]/totals)**2), sizes[k]))
        sizes[j] += len(ids)
        counts[j] += group_counts
        folds[j].extend(ids)
    return [np.array(sorted(ids), dtype=int) for ids in folds]

def train_bgd(x,y,l2):
    rate=1/(np.linalg.eigvalsh(x.T@x/len(y))[-1]/4+l2)
    weights,_=model.fit_gd(x,y,'BGD',l2,epochs=6000,learning_rate=rate)
    return weights

def main():
    raw=model.read_csv(model.TRAIN)
    rows=[model.clean_row(r) for r in raw]
    labels=np.array([int(r['Survived']) for r in raw])
    seeds=[901,902,903,904,905]
    methods=[dict(name='A_submitted',features=model.ENGINEERED,floor=0.,l2=.03,threshold=.5),
             dict(name='second_submission',features=model.FINAL_FEATURES,floor=.25,l2=.01,threshold=.55)]
    probabilities=np.zeros((len(seeds),2,len(rows)))
    for ri,seed in enumerate(seeds):
        for valid in grouped_folds(raw,labels,seed=seed):
            train=np.setdiff1d(np.arange(len(rows)),valid)
            tr=[rows[i] for i in train];va=[rows[i] for i in valid]
            for mi,c in enumerate(methods):
                prep=model.Preprocessor(c['features'],c['floor']).fit(tr)
                w=train_bgd(prep.transform(tr),labels[train],c['l2'])
                probabilities[ri,mi,valid]=model.sigmoid(prep.transform(va)@w)
        print('Completed seed',seed,flush=True)
    results=[]
    for mi,c in enumerate(methods):
        per_seed=[dict(seed=s,**model.metrics(labels,probabilities[ri,mi],c['threshold'])) for ri,s in enumerate(seeds)]
        results.append(dict(name=c['name'],feature_count=len(c['features']),l2=c['l2'],threshold=c['threshold'],
            accuracy=float(np.mean([v['accuracy'] for v in per_seed])),log_loss=float(np.mean([v['log_loss'] for v in per_seed])),per_seed=per_seed))
    root=Path(__file__).resolve().parent
    (root/'validation_reproduced.json').write_text(json.dumps(dict(seeds=seeds,results=results,
        note='Repeated splits reuse the same 445 people. These are not hidden-test scores.'),indent=2))
    np.savez(root/'validation_reproduced.npz',probabilities=probabilities,labels=labels,seeds=seeds)
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
