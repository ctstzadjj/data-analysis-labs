"""Forecast 96 hourly temperatures independently for each input schedule."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'exp4'
SEED = 2026
WARM_UP = 72
HORIZON = 96


def predict_one(row):
    """Use only this schedule, including its own initial operating mode."""
    load, cooling, noise, ambient, commands, auxiliary = row.astype(np.float64).T
    heat = 0.0
    temperature = 37.0
    mode = commands[0]
    out = []
    for t in range(WARM_UP + HORIZON):
        if commands[t] != 0:
            mode = commands[t]
        delay = 16 if mode > 0 else 4
        lagged_load = load[max(0, t - delay)]
        heat = 0.988 * heat + 0.012 * (math.tanh(load[t]) + 0.8 * math.tanh(auxiliary[t]))
        equilibrium = (
            35 + 4.5 * mode + 2 * load[t] ** 2
            + 6 * math.tanh(load[t] + 0.4 * noise[t])
            + 3 * math.tanh(lagged_load)
            + 2 * ambient[t] + 1.2 * auxiliary[t] + 12 * heat
        )
        rate = 0.06 + 0.21 / (1 + math.exp(-2 * cooling[t] + 0.5 * mode))
        temperature += rate * (equilibrium - temperature)
        if t >= WARM_UP:
            out.append(temperature)
    return np.array(out)


def validate():
    """Compute the report diagnostics on the training holdout only."""
    train = np.load(DATA / 'train_x.npy', mmap_mode='r', allow_pickle=False)
    target = np.load(DATA / 'train_y.npy', mmap_mode='r', allow_pickle=False)
    val = np.random.default_rng(SEED).permutation(len(train))[:2000]
    schedules = train[val]
    estimate = np.stack([predict_one(row) for row in schedules])
    err = np.abs(estimate - target[val])
    print('Validation MAE', float(err.mean()))
    print('24-hour MAE', err.reshape(len(val), 4, 24).mean(axis=(0, 2)))

    # The first forecast hour follows the mode at hour 72 of the same row.
    modes = schedules[:, :, 4].copy()
    for t in range(1, modes.shape[1]):
        modes[:, t] = np.where(modes[:, t] == 0, modes[:, t - 1], modes[:, t])
    future = modes[:, WARM_UP:]
    for mode in (-1, 1):
        print('Mode', mode, 'MAE', float(err[future == mode].mean()))
    switches = future != modes[:, WARM_UP - 1:-1]
    print('Switch hours', int(switches.sum()), 'MAE', float(err[switches].mean()))
    # Figure 4-1 uses the 1,000th lowest per-sample MAE, with one-based row numbers.
    row_mae = err.mean(axis=1)
    example = np.argsort(row_mae, kind='stable')[999]
    print('Figure 4-1 training row', int(val[example]) + 1, 'MAE', float(row_mae[example]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true', help='also evaluate the training holdout')
    args = parser.parse_args()
    if args.validate:
        validate()
    with (DATA / 'sample_submission.csv').open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    test = np.load(DATA / 'test_x.npy', mmap_mode='r', allow_pickle=False)
    assert test.shape == (3389, 168, 6)
    assert rows[0] == ['sample_id'] + [f'y_step_{j}' for j in range(1, HORIZON + 1)]
    assert [r[0] for r in rows[1:]] == list(map(str, range(len(test))))
    with (ROOT / 'oil_v2.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0])
        for row, sample in zip(rows[1:], test):
            pred = predict_one(sample)
            assert pred.shape == (HORIZON,) and np.isfinite(pred).all()
            writer.writerow([row[0], *[f'{v:.6f}' for v in pred]])


if __name__ == '__main__':
    main()
