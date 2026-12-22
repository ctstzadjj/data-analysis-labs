"""Fixed-coefficient recurrence. A prediction depends only on its input row."""
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parent
D = P / 'data' / 'exp4'

import csv,math
def predict_one(row):
    a,b,c,d,cmd,f=row.astype(np.float64).T
    heat=0.;T=37.;m=cmd[0]
    out=[]
    for h in range(168):
        if cmd[h]!=0:m=cmd[h]
        delay=16 if m>0 else 4
        heat=.988*heat+.012*(math.tanh(a[h])+.8*math.tanh(f[h]))
        eq=35+4.5*m+2*a[h]**2+6*math.tanh(a[h]+.4*c[h])+3*math.tanh(a[max(0,h-delay)])+2*d[h]+1.2*f[h]+12*heat
        rate=.06+.21/(1+math.exp(-2*b[h]+.5*m))
        T+=rate*(eq-T)
        if h>=72:out.append(T)
    return np.array(out)

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    if args.validate:
        train=np.load(D/'train_x.npy',mmap_mode='r',allow_pickle=False)
        target=np.load(D/'train_y.npy',mmap_mode='r',allow_pickle=False)
        val=np.random.default_rng(2026).permutation(len(train))[:2000]
        estimate=np.stack([predict_one(train[i]) for i in val])
        err=np.abs(estimate-target[val])
        print('Validation MAE',float(err.mean()))
        print('24-hour MAE',err.reshape(len(val),4,24).mean(axis=(0,2)))
    with (D/'sample_submission.csv').open('r',encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.reader(stream))
    test=np.load(D/'test_x.npy',mmap_mode='r',allow_pickle=False)
    assert test.shape==(3389,168,6)
    assert rows[0]==['sample_id']+[f'y_step_{j}' for j in range(1,97)]
    assert [r[0] for r in rows[1:]]==list(map(str,range(len(test))))
    with (P/'oil_v2.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(rows[0])
        for row,sample in zip(rows[1:],test):
            pred=predict_one(sample)
            assert pred.shape==(96,) and np.isfinite(pred).all()
            writer.writerow([row[0],*[f'{v:.6f}' for v in pred]])

if __name__=='__main__':
    main()
