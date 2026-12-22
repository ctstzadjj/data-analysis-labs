"""Titanic homework: data cleaning and logistic regression with three GD methods.

Run with Python, NumPy and Matplotlib installed. Input order is preserved.
No test labels or external Titanic data are used.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent
DATA = OUT / "data" / "exp1"
TRAIN = DATA / "titanic_student_train_polluted.csv"
TEST = DATA / "titanic_student_test_polluted.csv"
SAMPLE = DATA / "submit_sample.txt"
SEED = 20261013


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value: str | None) -> float:
    try:
        return float(value) if value is not None and value.strip() else math.nan
    except (ValueError, AttributeError):
        return math.nan


def clean_row(row: dict[str, str]) -> dict[str, object]:
    cls = (row["Pclass"] or "").strip().lower()
    cls = {"first": "1", "second": "2", "third": "3"}.get(cls, cls)
    pclass = int(cls) if cls in {"1", "2", "3"} else None

    sex = (row["Sex"] or "").strip().lower()
    sex = "female" if sex in {"female", "f", "woman"} else (
        "male" if sex in {"male", "m", "man"} else "unknown"
    )

    embarked = (row["Embarked"] or "").strip().lower()
    embarked = {
        "s": "S", "southampton": "S", "c": "C", "cherbourg": "C",
        "q": "Q", "queenstown": "Q",
    }.get(embarked, "unknown")

    age = number(row["Age"])
    age = age if 0 <= age <= 80 else math.nan
    sibsp = number(row["SibSp"])
    sibsp = sibsp if 0 <= sibsp <= 8 else math.nan
    parch = number(row["Parch"])
    parch = parch if 0 <= parch <= 6 else math.nan
    fare = number(row["Fare"])
    fare = fare if 0 <= fare <= 600 else math.nan

    cabin = (row["Cabin"] or "").strip().upper()
    deck = cabin[0] if cabin and cabin[0] in "ABCDEFG" else "unknown"
    return dict(pclass=pclass, sex=sex, embarked=embarked, age=age,
                sibsp=sibsp, parch=parch, fare=fare, deck=deck)


BASE = [
    "female", "pclass_1", "pclass_2", "pclass_unknown", "age",
    "age_missing", "sibsp", "parch", "sibsp_missing", "parch_missing",
    "log_fare", "fare_missing", "embarked_C", "embarked_Q",
    "embarked_unknown", "has_cabin",
]
ENGINEERED = BASE + [
    "female_class1", "female_class2", "female_age", "child",
    "female_child", "is_alone", "family_size", "large_family",
    "log_fare_per_person", "female_large_family",
]
WITH_DECK = ENGINEERED + [f"deck_{d}" for d in "ABCDEFG"]
FINAL_FEATURES = ENGINEERED + ["deck_E", "female_port_C", "female_port_Q", "female_port_unknown"]
L2 = 0.01
THRESHOLD = 0.55
FEATURE_SETS = {"basic": BASE, "engineered": ENGINEERED, "with_deck": WITH_DECK}


class Preprocessor:
    def __init__(self, names: list[str], scale_floor: float = 0.25):
        self.names = names
        self.scale_floor = scale_floor

    def fit(self, rows: list[dict[str, object]]) -> "Preprocessor":
        self.age_by_group: dict[tuple[object, object], float] = {}
        ages = [float(r["age"]) for r in rows if np.isfinite(r["age"])]
        self.age_median = float(np.median(ages))
        for sex in ("female", "male", "unknown"):
            for cls in (1, 2, 3, None):
                group = [float(r["age"]) for r in rows
                         if r["sex"] == sex and r["pclass"] == cls
                         and np.isfinite(r["age"])]
                self.age_by_group[(sex, cls)] = (
                    float(np.median(group)) if len(group) >= 3 else self.age_median
                )
        fares = [float(r["fare"]) for r in rows if np.isfinite(r["fare"])]
        self.fare_median = float(np.median(fares))
        self.fare_by_class: dict[object, float] = {}
        for cls in (1, 2, 3, None):
            group = [float(r["fare"]) for r in rows
                     if r["pclass"] == cls and np.isfinite(r["fare"])]
            self.fare_by_class[cls] = (
                float(np.median(group)) if len(group) >= 3 else self.fare_median
            )

        raw = np.array([[self._values(r)[name] for name in self.names]
                        for r in rows], dtype=float)
        self.mean = raw.mean(axis=0)
        self.scale = raw.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        self.scale = np.maximum(self.scale, self.scale_floor)
        return self

    def _values(self, r: dict[str, object]) -> dict[str, float]:
        sex, cls = r["sex"], r["pclass"]
        female = float(sex == "female")
        age_missing = not np.isfinite(r["age"])
        age = self.age_by_group.get((sex, cls), self.age_median) if age_missing else float(r["age"])
        sibsp_missing = not np.isfinite(r["sibsp"])
        parch_missing = not np.isfinite(r["parch"])
        sibsp = 0.0 if sibsp_missing else float(r["sibsp"])
        parch = 0.0 if parch_missing else float(r["parch"])
        family = 1.0 + sibsp + parch
        fare_missing = not np.isfinite(r["fare"])
        fare = self.fare_by_class[cls] if fare_missing else float(r["fare"])
        log_fare = math.log1p(fare)
        values = dict(
            female=female, pclass_1=float(cls == 1), pclass_2=float(cls == 2),
            pclass_unknown=float(cls is None), age=age, age_missing=float(age_missing),
            sibsp=sibsp, parch=parch, sibsp_missing=float(sibsp_missing),
            parch_missing=float(parch_missing), log_fare=log_fare,
            fare_missing=float(fare_missing), embarked_C=float(r["embarked"] == "C"),
            embarked_Q=float(r["embarked"] == "Q"),
            embarked_unknown=float(r["embarked"] == "unknown"),
            has_cabin=float(r["deck"] != "unknown"),
            female_class1=female * float(cls == 1),
            female_class2=female * float(cls == 2), female_age=female * age,
            child=float(age < 16), female_child=female * float(age < 16),
            is_alone=float(family == 1), family_size=family,
            large_family=float(family >= 5),
            log_fare_per_person=math.log1p(fare / family),
            female_large_family=female * float(family >= 5),
        )
        values.update({f"deck_{d}": float(r["deck"] == d) for d in "ABCDEFG"})
        values.update(female_port_C=female * values["embarked_C"],
                      female_port_Q=female * values["embarked_Q"],
                      female_port_unknown=female * values["embarked_unknown"])
        return values

    def transform(self, rows: list[dict[str, object]]) -> np.ndarray:
        raw = np.array([[self._values(r)[name] for name in self.names]
                        for r in rows], dtype=float)
        scaled = (raw - self.mean) / self.scale
        return np.column_stack((np.ones(len(rows)), scaled))


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Clipping only protects exp; log loss below uses the stable logaddexp form.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def loss(x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> float:
    z = x @ w
    return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * (w[1:] @ w[1:]))


def fit_gd(x: np.ndarray, y: np.ndarray, method: str, l2: float,
           epochs: int, learning_rate: float, seed: int = SEED,
           record: bool = False) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    n, p = x.shape
    w = np.zeros(p)
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.perf_counter()
    if record:
        history.append((0, 0.0, loss(x, y, w, l2)))

    for epoch in range(1, epochs + 1):
        if method == "BGD":
            gradient = x.T @ (sigmoid(x @ w) - y) / n
            gradient[1:] += l2 * w[1:]
            w -= learning_rate * gradient
        else:
            order = rng.permutation(n)
            batch_size = 1 if method == "SGD" else 32
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb = x[idx], y[idx]
                gradient = xb.T @ (sigmoid(xb @ w) - yb) / len(idx)
                gradient[1:] += l2 * w[1:]
                eta = learning_rate / (1.0 + 0.015 * (epoch - 1))
                w -= eta * gradient
        if record:
            history.append((epoch, time.perf_counter() - t0, loss(x, y, w, l2)))
        if method == "BGD" and np.max(np.abs(gradient)) < 1e-9:
            break
    return w, history


SETTINGS = {
    "BGD": dict(epochs=6000, learning_rate=0.12),
    "SGD": dict(epochs=1200, learning_rate=0.012),
    "mini-batch GD": dict(epochs=1200, learning_rate=0.08),
}


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    return {
        "accuracy": float((pred == y).mean()),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
    }


def plot_curves(histories: dict[str, list[tuple[int, float, float]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    colors = {"BGD": "#1f77b4", "SGD": "#ff7f0e", "mini-batch GD": "#2ca02c"}
    for name, history in histories.items():
        h = np.array(history)
        shown = h[h[:, 0] <= 160]
        axes[0].plot(shown[:, 0], shown[:, 2], label=name,
                color=colors[name], linewidth=2)
        axes[1].plot(h[:, 1], h[:, 2], label=name,
                     color=colors[name], linewidth=2)
    axes[0].set(xlabel="Epoch (first 160)", ylabel="Training loss + L2 penalty",
           title="Loss versus training epochs",
           xlim=(0, 160), ylim=(0.4, 0.70))
    axes[1].set(xlabel="Elapsed training time (seconds)",
                ylabel="Training loss + L2 penalty",
                title="Loss versus elapsed time (full run)", ylim=(0.4, 0.70))
    lower = min(min(record[2] for record in history) for history in histories.values()) - 0.01
    axes[1].set_xscale("symlog", linthresh=0.001)
    axes[1].set_xlim(0, max(history[-1][1] for history in histories.values()) * 1.05)
    axes[1].set_xlabel("Elapsed seconds (symlog scale)")
    for ax in axes:
        ax.set_ylim(lower, 0.70)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Logistic regression: BGD, SGD and mini-batch GD", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "titanic_loss_curves.png", bbox_inches="tight")
    plt.close(fig)
    with (OUT / "loss_history.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "epoch", "elapsed_seconds", "training_loss_with_l2"])
        for name, history in histories.items():
            writer.writerows((name, *record) for record in history)


def csv_number(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def export_processed_tables(
    train_raw: list[dict[str, str]],
    train: list[dict[str, object]],
    prep: Preprocessor,
    x_train: np.ndarray,
    names: list[str],
) -> None:
    """Export a readable original-schema table and the exact model feature matrix."""
    original_columns = ["Survived", "Pclass", "Sex", "Age", "SibSp",
                        "Parch", "Fare", "Cabin", "Embarked"]
    with (OUT / "titanic_train_cleaned.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=original_columns)
        writer.writeheader()
        for raw, row in zip(train_raw, train):
            sex, cls = row["sex"], row["pclass"]
            age = (prep.age_by_group.get((sex, cls), prep.age_median)
                   if not np.isfinite(row["age"]) else float(row["age"]))
            fare = (prep.fare_by_class[cls] if not np.isfinite(row["fare"])
                    else float(row["fare"]))
            writer.writerow({
                "Survived": raw["Survived"],
                "Pclass": cls if cls is not None else "Unknown",
                "Sex": sex,
                "Age": csv_number(age),
                "SibSp": csv_number(0.0 if not np.isfinite(row["sibsp"])
                                     else float(row["sibsp"])),
                "Parch": csv_number(0.0 if not np.isfinite(row["parch"])
                                     else float(row["parch"])),
                "Fare": csv_number(fare),
                "Cabin": (raw["Cabin"] or "").strip().upper() or "Unknown",
                "Embarked": row["embarked"] if row["embarked"] != "unknown"
                            else "Unknown",
            })

    with (OUT / "titanic_train_model_features.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["Survived", *names])
        for raw, values in zip(train_raw, x_train[:, 1:]):
            writer.writerow([raw["Survived"], *(f"{v:.8f}" for v in values)])


def write_submission(filename, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)
    path = OUT / filename
    path.write_text("\n".join(map(str, predictions)) + "\n", encoding="ascii")
    lines = path.read_text(encoding="ascii").splitlines()
    assert len(lines) == 446 and set(lines) <= {"0", "1"}
    return predictions


def main():
    train_raw, test_raw = read_csv(TRAIN), read_csv(TEST)
    assert len(train_raw) == 445 and len(test_raw) == 446
    assert len(SAMPLE.read_text(encoding="utf-8-sig").splitlines()) == 446
    y = np.array([int(r["Survived"]) for r in train_raw], dtype=float)
    assert set(y) == {0.0, 1.0}
    train, test = [clean_row(r) for r in train_raw], [clean_row(r) for r in test_raw]
    prep = Preprocessor(FINAL_FEATURES).fit(train)
    xt, xv = prep.transform(train), prep.transform(test)
    assert np.isfinite(xt).all() and np.isfinite(xv).all()
    export_processed_tables(train_raw, train, prep, xt, FINAL_FEATURES)
    models, histories = {}, {}
    for method in SETTINGS:
        models[method], histories[method] = fit_gd(
            xt, y, method, L2, **SETTINGS[method], record=True)
    plot_curves(histories)
    prob = sigmoid(xv @ models["BGD"])
    pred = write_submission("submit_second.txt", prob)
    with (OUT / "prediction_probabilities.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_row", "survival_probability", "predicted_class"])
        writer.writerows((i+1, f"{p:.10f}", int(label)) for i,(p,label) in enumerate(zip(prob,pred)))
    gradient = xt.T @ (sigmoid(xt @ models["BGD"]) - y) / len(y)
    gradient[1:] += L2 * models["BGD"][1:]
    report = dict(feature_count=len(FINAL_FEATURES), features=FINAL_FEATURES,
        l2=L2, threshold=THRESHOLD, scale_floor=0.25, settings=SETTINGS,
        train_rows=len(train_raw), test_rows=len(test_raw), predicted_survivors=int(pred.sum()),
        training_objectives={name: history[-1][2] for name,history in histories.items()},
        training_epochs={name: history[-1][0] for name,history in histories.items()},
        bgd_max_gradient=float(np.max(np.abs(gradient))),
        prior_submission_correct=363, prior_submission_total=446,
        note="Training and prediction only. No test labels are used.")
    (OUT / "training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(OUT / "model_parameters.npz", weights=models["BGD"],
        weights_sgd=models["SGD"], weights_minibatch=models["mini-batch GD"],
        mean=prep.mean, scale=prep.scale, features=np.array(FINAL_FEATURES), threshold=THRESHOLD, l2=L2)
    cleaned, features = read_csv(OUT / "titanic_train_cleaned.csv"), read_csv(OUT / "titanic_train_model_features.csv")
    assert len(cleaned) == len(features) == 445
    assert list(cleaned[0]) == list(train_raw[0])
    assert all(a["Survived"] == b["Survived"] for a,b in zip(cleaned, train_raw))
    assert all(a["Survived"] == b["Survived"] for a,b in zip(features, train_raw))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
