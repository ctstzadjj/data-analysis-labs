"""Audit, record, and reproduce fixed KNN/ANN experiments. No test tuning."""
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import exp2_models as m

ROOT = Path(__file__).resolve().parent


def filled_frame(cleaned, prep):
    d = cleaned.copy()
    d['Age'] = [prep.age_group.get((r.Sex, r.Pclass), prep.age_all)
                if pd.isna(r.Age) else r.Age for r in d.itertuples()]
    d['Fare'] = [prep.fare_group.get(r.Pclass, prep.fare_all)
                 if pd.isna(r.Fare) else r.Fare for r in d.itertuples()]
    d['SibSp'] = d.SibSp.fillna(0)
    d['Parch'] = d.Parch.fillna(0)
    return d


def table(raw, normalized, filled):
    out = []
    for c in raw.columns:
        if c == 'Survived':
            series = [raw[c]] * 3
        else:
            series = [raw[c], normalized[c], filled[c]]
        out.append(dict(column=c,
                        missing=[int(s.isna().sum()) for s in series],
                        unique=[int(s.nunique(dropna=True)) for s in series]))
    return out


def metrics(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return dict(correct=tp+tn, total=len(y), accuracy=(tp+tn)/len(y),
                tp=tp, tn=tn, fp=fp, fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def gradient_check(x, y):
    model = m.ANN(x.shape[1], m.SEED)
    old = [a.copy() for a in model.w + model.b]
    model.step(x[:9], y[:9], 1.)
    analytic = [a-b for a, b in zip(old, model.w + model.b)]
    for a, b in zip(model.w + model.b, old):
        a[:] = b
    eps = 1e-5
    observed, expected = [], []
    for param, gradient in zip(model.w + model.b, analytic):
        for idx in np.ndindex(param.shape):
            value = param[idx]
            param[idx] = value + eps
            plus = model.loss(x[:9], y[:9])
            param[idx] = value - eps
            minus = model.loss(x[:9], y[:9])
            param[idx] = value
            observed.append((plus-minus)/(2*eps))
            expected.append(gradient[idx])
    observed, expected = np.array(observed), np.array(expected)
    error = np.max(np.abs(observed-expected))
    relative = np.linalg.norm(observed-expected)/(np.linalg.norm(observed)+np.linalg.norm(expected)+1e-12)
    assert error < 1e-6
    return dict(parameters=len(observed), epsilon=eps,
                max_absolute_error=float(error), relative_l2_error=float(relative))


def main():
    raw = pd.read_csv(m.DATA/'titanic_student_train_polluted.csv')
    test = pd.read_csv(m.DATA/'titanic_student_test_polluted.csv')
    assert len(raw) == 445 and len(test) == 446
    assert list(raw.columns) == ['Survived', *test.columns]
    y = raw.Survived.to_numpy(dtype=int)
    tr, te = m.clean(raw), m.clean(test)
    prep = m.Preprocessor().fit(tr)
    x, xt = prep.transform(tr), prep.transform(te)
    assert np.isfinite(x).all() and np.isfinite(xt).all()
    check = gradient_check(x, y)
    knn, network = [], []
    timings = {k: [] for k in m.KS}
    predictions = {k: m.knn_predict(x, y, xt, k) for k in m.KS}
    rng = np.random.default_rng(m.SEED+2)
    for repeat in range(30):
        for k in rng.permutation(m.KS):
            t = time.perf_counter()
            pred = m.knn_predict(x, y, xt, int(k))
            timings[int(k)].append(time.perf_counter()-t)
            assert np.array_equal(pred, predictions[int(k)])
    direct = ((xt[:12, None, :]-x[None, :, :])**2).sum(axis=2)
    for k in m.KS:
        p = (y[np.argsort(direct, axis=1, kind='stable')[:, :k]].mean(1) >= .5).astype(int)
        assert np.array_equal(p, predictions[k][:12])
        ts = timings[k]
        knn.append(dict(k=k, seconds=float(np.median(ts)),
                        q1=float(np.quantile(ts, .25)), q3=float(np.quantile(ts, .75)),
                        timing_raw=ts, predictions=predictions[k].tolist()))
    for rate in m.RATES:
        net = m.ANN(x.shape[1], m.SEED)
        order_rng = np.random.default_rng(m.SEED+1)
        losses = [net.loss(x, y)]
        start = time.perf_counter()
        for epoch in range(m.EPOCHS):
            order = order_rng.permutation(len(y))
            for batch in np.array_split(order, range(m.BATCH, len(y), m.BATCH)):
                net.step(x[batch], y[batch], rate)
            losses.append(net.loss(x, y))
        train_seconds = time.perf_counter()-start
        train_pred, test_pred = net.predict(x), net.predict(xt)
        prediction_times = []
        for _ in range(30):
            t = time.perf_counter()
            net.predict(xt)
            prediction_times.append(time.perf_counter()-t)
        network.append(dict(rate=rate, losses=losses,
                            training_seconds=train_seconds,
                            prediction_seconds=float(np.median(prediction_times)),
                            train=metrics(y, train_pred), predictions=test_pred.tolist()))
    # Ground truth is opened only after all predictions are complete.
    truth_frame = pd.read_csv(m.DATA/'titanic_teacher_test_ground_truth.csv')
    assert list(truth_frame.columns) == ['Survived'] and len(truth_frame) == 446
    truth = truth_frame.Survived.to_numpy(dtype=int)
    assert set(y) == set(truth) == {0, 1}
    for row in knn+network:
        row['test'] = metrics(truth, np.array(row['predictions']))
    anomalous = []
    for c in ['Age', 'SibSp', 'Parch', 'Fare']:
        for name, r, cleaned in [('train', raw, tr), ('test', test, te)]:
            invalid = r[c].notna() & cleaned[c].isna()
            anomalous.append(dict(dataset=name, column=c,
                                  count=int(invalid.sum()),
                                  values=r.loc[invalid, c].value_counts().to_dict()))
    unknown = []
    for name, frame in [('train', tr), ('test', te)]:
        unknown.append(dict(dataset=name, **{c:int((frame[c]=='Unknown').sum())
                       for c in ['Pclass', 'Sex', 'Embarked', 'Cabin', 'Deck']}))
    fingerprints = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in m.DATA.glob('*.csv')}
    old_path = ROOT/'reference_results.json'
    if not old_path.exists():
        old_path = ROOT/'reference_results.json'
    reproducibility = {}
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding='utf-8'))
        reproducibility = dict(knn_correct_match=all(a['test']['correct']==b['correct']
                     for a,b in zip(knn,old['knn'])),
                     ann_correct_match=all(a['test']['correct']==b['correct']
                     for a,b in zip(network,old['ann'])),
                     maximum_curve_difference=float(max(np.max(np.abs(np.array(a['losses'])-b['losses']))
                     for a,b in zip(network,old['ann']))))
    result = dict(rows=dict(train=len(raw), test=len(test), train_after=len(tr), test_after=len(te)),
                  label_counts=dict(train_0=int((y==0).sum()),train_1=int(y.sum()),
                                    test_0=int((truth==0).sum()),test_1=int(truth.sum())),
                  audits=dict(train=table(raw,tr,filled_frame(tr,prep)),
                              test=table(test,te,filled_frame(te,prep))),
                  invalid=anomalous, unknown=unknown, features=prep.names,
                  train_mean=prep.mean.tolist(), train_scale=prep.scale.tolist(),
                  medians=dict(age_global=prep.age_all,fare_global=prep.fare_all,
                               age_groups={str(k):v for k,v in prep.age_group.items()},
                               fare_groups=prep.fare_group),
                  duplicates=dict(train=int(raw.duplicated(subset=test.columns).sum()),
                                  test=int(test.duplicated().sum())),
                  knn=knn, ann=network, gradient_check=check,
                  reproducibility=reproducibility, input_sha256=fingerprints,
                  settings=dict(seed=m.SEED, shuffle_seed=m.SEED+1,
                                epochs=m.EPOCHS,batch=m.BATCH,dimensions=[x.shape[1],16,8,1]),
                  environment=dict(python=platform.python_version(),os=platform.platform(),
                                   processor=platform.processor(),
                                   versions={p:importlib.metadata.version(p)
                                   for p in ['numpy','pandas','reportlab','pypdf']}))
    (ROOT/'results_v2.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(knn=[(a['k'],a['test']) for a in knn],
                          ann=[(a['rate'],a['train']['accuracy'],a['test']) for a in network],
                          gradient=check, reproduction=reproducibility),indent=2))

if __name__ == '__main__':
    main()
