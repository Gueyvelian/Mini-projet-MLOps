import argparse
import os
import pathlib
import joblib
import mlflow
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

DATA = "data/raw/breast_cancer.csv"
TRACKING = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def load_split():
    df = pd.read_csv(DATA)
    X, y = df.drop(columns="target"), df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def run(n_estimators, max_depth, min_samples_split, run_name, out=None):
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment("breast-cancer")
    X_tr, X_te, y_tr, y_te = load_split()
    params = dict(n_estimators=n_estimators, max_depth=max_depth,
                  min_samples_split=min_samples_split)
    with mlflow.start_run(run_name=run_name):
        model = RandomForestClassifier(**params, random_state=42).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        f1, acc = f1_score(y_te, pred), accuracy_score(y_te, pred)
        mlflow.log_params(params)
        mlflow.log_metrics({"f1": f1, "accuracy": acc})
        ConfusionMatrixDisplay.from_predictions(y_te, pred)
        plt.savefig("confusion_matrix.png")
        plt.close()
        mlflow.log_artifact("confusion_matrix.png")
        path = pathlib.Path(out or "models/last") / "model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        mlflow.log_artifact(str(path))
        print(f"{run_name}: f1={f1:.4f} acc={acc:.4f}")
    return f1


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n_estimators", type=int, default=50)
    a.add_argument("--max_depth", type=int, default=3)
    a.add_argument("--min_samples_split", type=int, default=2)
    a.add_argument("--run_name", default="baseline")
    a.add_argument("--out", default=None)
    args = a.parse_args()
    run(args.n_estimators, args.max_depth, args.min_samples_split, args.run_name, args.out)