"""Reproducible, credential-free benchmark using the committed feature dataset."""
from pathlib import Path
import json
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

SEED = 42
ROOT = Path(__file__).resolve().parent

def main():
    raw = pd.read_csv(ROOT / "Network_Data" / "phisingData.csv")
    data = raw.drop_duplicates().reset_index(drop=True)
    X = data.drop(columns="Result")
    y = data["Result"].replace(-1, 0)
    # Identical feature vectors must stay together to avoid train/test leakage,
    # even when they carry conflicting labels.
    groups = pd.util.hash_pandas_object(X, index=False)
    train, test = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                       .split(X, y, groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
    }
    scores = {}
    for name, model in candidates.items():
        pipe = make_pipeline(KNNImputer(n_neighbors=3), model)
        scores[name] = float(cross_val_score(pipe, X.iloc[train], y.iloc[train],
            groups=groups.iloc[train], cv=inner, scoring="f1_macro").mean())
    winner = max(scores, key=scores.get)
    pipe = make_pipeline(KNNImputer(n_neighbors=3), candidates[winner])
    pipe.fit(X.iloc[train], y.iloc[train])
    pred = pipe.predict(X.iloc[test])
    result = {
        "scikit_learn": sklearn_version, "seed": SEED,
        "raw_rows": len(raw), "deduplicated_rows": len(data), "feature_count": X.shape[1],
        "training_rows": len(train), "holdout_rows": len(test),
        "training_cv_macro_f1": scores, "selected_model": winner,
        "holdout_accuracy": accuracy_score(y.iloc[test], pred),
        "holdout_macro_f1": f1_score(y.iloc[test], pred, average="macro"),
        "label_order": [0, 1], "confusion_matrix": confusion_matrix(y.iloc[test], pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y.iloc[test], pred, labels=[0, 1], output_dict=True, zero_division=0),
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
