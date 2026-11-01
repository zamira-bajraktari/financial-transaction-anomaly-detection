"""
common.py - funksione te perbashketa per notebook-et e temes.
Vendose ne te njejtin folder me notebook-et (p.sh. notebooks/common.py).

Cka rregullon:
  1. Scaler-i fit-ohet VETEM ne train (pa leakage nga test set); tuning-u perdor vetem train + validim.
  2. Metrikat llogariten ne nje vend (precision, recall, F1, ROC-AUC, AP, accuracy).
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

# LOF (novelty=True) leshon nje warning te padëmshëm per emrat e kolonave
warnings.filterwarnings("ignore", message="X does not have valid feature names")

DATA_PATH = "../data/creditcard.csv"
SELECTED_PARAMS_PATH = "../outputs/lof_selected_params.json"


def ensure_output_dirs():
    """Krijon ../outputs dhe ../outputs/figures nese nuk ekzistojne (savefig/to_csv nuk dështojne)."""
    Path("../outputs/figures").mkdir(parents=True, exist_ok=True)


ensure_output_dirs()


def load_data(path=DATA_PATH):
    """Kthen X (V1..V28, Amount, Time - te paskaluara) dhe y (Class)."""
    df = pd.read_csv(path)
    v_cols = [c for c in df.columns if c.startswith("V")]
    X = df[v_cols + ["Amount", "Time"]]
    y = df["Class"]
    return X, y


def scale_amount_time(X_train, X_test):
    """
    Standardizon Amount dhe Time duke e fit-uar scaler-in vetem ne X_train.
    Kthen DataFrame-a me kolonat: V1..V28, Amount_scaled, Time_scaled
    (te njejtat emra si me pare, qe figurat/SHAP te mbeten konsistente).
    """
    scaler = StandardScaler().fit(X_train[["Amount", "Time"]])
    out = []
    for X in (X_train, X_test):
        X = X.copy()
        scaled = scaler.transform(X[["Amount", "Time"]])
        X["Amount_scaled"] = scaled[:, 0]
        X["Time_scaled"] = scaled[:, 1]
        out.append(X.drop(columns=["Amount", "Time"]))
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
    Grupi i zhvillimit (70%, i paskaluar) - i njejti split si ne load_split / load_tuning_split.
    Perdoret per cross-validation (05). Test set-i 30% nuk kthehet fare, pra mbetet
    i paprekur deri te vleresimi final (ROC/PR).
    """
    X, y = load_data(path)
    X_dev, _X_test, y_dev, _y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_dev, y_dev


def load_tuning_split(val_size=0.25, test_size=0.3, random_state=42, path=DATA_PATH):
    """
    Per tuning (03): grupi i trajnimit (70%) ndahet ne train dhe validim (stratified).
    Test set-i (30%, i njejti si ne load_split) NUK kthehet fare, pra tuning-u nuk mund ta prek.
    Scaler-i fit-ohet vetem ne pjesen train te tuning-ut.
    Kthen X_tr, X_val, y_tr, y_val.
    """
    X, y = load_data(path)
    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=random_state, stratify=y_train
    )
    X_tr, X_val = scale_amount_time(X_tr, X_val)
    return X_tr, X_val, y_tr, y_val


def load_selected_neighbors(path=SELECTED_PARAMS_PATH):
    """
    Lexon n_neighbors-in e zgjedhur ne 03 (me validim). Kshtu 04, 05, 07 perdorin
    te njejtin parameter dhe asnje nuk e zgjedh vete duke pare test set-in.
    """
    with open(path, encoding="utf-8") as f:
        return int(json.load(f)["n_neighbors"])


def load_selected_if_params(path=SELECTED_PARAMS_PATH):
    """
    Lexon parametrat e Isolation Forest te zgjedhura ne 03 (me validim):
    {'n_estimators': ..., 'max_samples': ...}. Perdoren ne ROC/PR, k-fold dhe SHAP.
    """
    with open(path, encoding="utf-8") as f:
        sel = json.load(f)
    if "if_params" not in sel:
        raise KeyError(
            "lof_selected_params.json nuk ka 'if_params'. Ekzekuto 03 te perditesuar "
            "(me grid per Isolation Forest) nga fillimi."
        )
    p = sel["if_params"]
    return {"n_estimators": int(p["n_estimators"]), "max_samples": int(p["max_samples"])}


def evaluate(model, X_test, y_test):
    """
    Metrikat per nje model unsupervised (IsolationForest / LOF me novelty=True).
    - precision/recall/F1/accuracy: nga pragu decision_function < 0 (njesoj si predict(), pragu nga contamination)
    - ROC-AUC dhe AP (Average Precision): nga score-t e vazhdueshem (-decision_function)
      AP = average_precision_score e sklearn, qe e perdorim si permbledhje te kurbes
      Precision-Recall (ne tekst: "Average Precision (AP)").
    """
    dec = model.decision_function(X_test)   # nje kalim i vetem (me i shpejte se predict + decision_function)
    pred = (dec < 0).astype(int)            # njesoj si predict(): 1 = anomali
    scores = -dec                           # me i larte = me anomal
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
    a, b: metrika e dy modeleve nga i njejti seri fold-esh (te çiftuara).
    Shton korrigjimin n_test/n_train sepse train set-et e fold-eve mbivendosen,
    ndaj rezultatet nuk jane te pavarura (paired t-test i thjeshte del shume optimist).
    Interpretoje si tregues, jo si prove absolute: edhe me korrigjim, fold-et
    nuk jane plotesisht te pavarura.
    Kthen (diferenca mesatare, t, p-value). Nese variansa e diferencave eshte 0,
    testi nuk llogaritet dhe kthen (diferenca mesatare, nan, nan).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan, np.nan
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p