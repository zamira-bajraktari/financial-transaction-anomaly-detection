"""
common.py - funksione te perbashketa per skriptet/notebook-et e temes.
Vendose ne te njejtin folder me skriptet (p.sh. notebooks/common.py).

Cka mbulon:
1. Scaler-i fit-ohet VETEM ne train (pa leakage nga test set); tuning-u perdor vetem train + validim.
2. Metrikat llogariten ne nje vend (accuracy, precision, recall, F1, ROC-AUC, AP).
3. Corrected resampled t-test (Nadeau & Bengio, 2003) per krahasim ne cross-validation.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# LOF (novelty=True) leshon nje warning te pademshem per emrat e kolonave
warnings.filterwarnings("ignore", message="X does not have valid feature names")

DATA_PATH = Path(r"C:\fraud-detection-thesis\data\creditcard.csv")
SELECTED_PARAMS_PATH = Path("../outputs/results/tuning_selected_params.json")


def ensure_output_dirs(base_outputs_dir="../outputs"):
    """Krijon direktorite e outputs, results dhe figures nese nuk ekzistojne."""
    results_dir = Path(base_outputs_dir) / "results"
    figures_dir = Path(base_outputs_dir) / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return Path(base_outputs_dir), figures_dir


def load_data(path=DATA_PATH):
    """Kthen X (V1..V28, Amount, Time - te pashkallezuara) dhe y (Class)."""
    df = pd.read_csv(path)
    v_cols = sorted([c for c in df.columns if c.startswith("V")], key=lambda col: int(col[1:]))
    X = df[v_cols + ["Amount", "Time"]]
    y = df["Class"]
    return X, y


def scale_amount_time(X_train, X_test):
    """
    Standardizon Amount dhe Time duke fit-uar scaler-in vetem ne X_train.
    Kthen DataFrame-a me kolonat: V1..V28, Amount_scaled, Time_scaled.
    """
    scaler = StandardScaler().fit(X_train[["Amount", "Time"]])
    out = []
    for X in (X_train, X_test):
        X_copy = X.copy()
        scaled = scaler.transform(X_copy[["Amount", "Time"]])
        X_copy["Amount_scaled"] = scaled[:, 0]
        X_copy["Time_scaled"] = scaled[:, 1]
        out.append(X_copy.drop(columns=["Amount", "Time"]))
    return out[0], out[1]


def load_split(test_size=0.3, random_state=42, path=DATA_PATH):
    """Train/test split (stratified) + scaling pa leakage."""
    X, y = load_data(path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_test = scale_amount_time(X_train, X_test)
    return X_train, X_test, y_train, y_test


def load_dev_data(test_size=0.3, random_state=42, path=DATA_PATH):
    """
    Grupi i zhvillimit (70%, i pashkallezuar) - i njejti split si ne load_split / load_tuning_split.
    Perdoret per cross-validation (05). Test set-i 30% nuk kthehet fare.
    """
    X, y = load_data(path)
    X_dev, _, y_dev, _ = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, y_dev


def load_tuning_split(val_size=0.25, test_size=0.3, random_state=42, path=DATA_PATH):
    """
    Per tuning (03): grupi i trajnimit (70%) ndahet ne train dhe validim (stratified).
    Test set-i (30%) NUK kthehet fare. Scaler-i fit-ohet vetem ne pjesen train te tuning-ut.
    Kthen X_tr, X_val, y_tr, y_val.
    """
    X, y = load_data(path)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
    )
    X_tr, X_val = scale_amount_time(X_tr, X_val)
    return X_tr, X_val, y_tr, y_val


def _read_selected_params(path=SELECTED_PARAMS_PATH):
    params_path = Path(path)
    if not params_path.exists():
        raise FileNotFoundError(
            f"Nuk u gjet skedari '{params_path}'. Ekzekuto se pari skriptin e tuning-ut (03)."
        )
    with open(params_path, encoding="utf-8") as f:
        return json.load(f)


def load_selected_neighbors(path=SELECTED_PARAMS_PATH):
    """Lexon n_neighbors-in e zgjedhur ne 03 (me validim)."""
    return int(_read_selected_params(path)["n_neighbors"])


def load_selected_if_params(path=SELECTED_PARAMS_PATH):
    """
    Lexon parametrat e Isolation Forest te zgjedhura ne 03 (me validim):
    {'n_estimators': ..., 'max_samples': ...}.
    """
    sel = _read_selected_params(path)
    if "if_params" not in sel:
        raise KeyError(
            f"'{path}' nuk ka 'if_params'. Ekzekuto 03 te perditesuar nga fillimi."
        )
    p = sel["if_params"]
    return {"n_estimators": int(p["n_estimators"]), "max_samples": int(p["max_samples"])}


def evaluate(model, X_test, y_test):
    """
    Metrikat per nje model unsupervised (IsolationForest / LOF me novelty=True):
- accuracy, precision, recall, f1: nga pragu decision_function < 0 (njesoj si predict())
- roc_auc, ap: nga score-t e vazhdueshem (-decision_function)
    """
    dec = model.decision_function(X_test)
    pred = (dec < 0).astype(int)
    scores = -dec
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "ap": average_precision_score(y_test, scores),
    }


def corrected_resampled_ttest(a, b, n_train, n_test):
    """
    Corrected resampled t-test (Nadeau & Bengio, 2003).
    a, b: vlerat e metrikes per dy modele ne fold-e te ciftuara.
    Kthen (diferenca mesatare, t, p-value). Nese variansa e diferencave eshte 0,
    kthen (diferenca mesatare, nan, nan).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan, np.nan
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p