import pathlib
from typing import Tuple
from typing_extensions import Annotated
import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from zenml import pipeline, step
from train import load_split, TRACKING


@step
def data_step() -> Tuple[
    Annotated[pd.DataFrame, "X_train"], Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"], Annotated[pd.Series, "y_test"],
]:
    X_tr, X_te, y_tr, y_te = load_split()
    return X_tr, X_te, y_tr, y_te


@step
def train_step(X_train: pd.DataFrame, y_train: pd.Series,
               n_estimators: int, max_depth: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  random_state=42).fit(X_train, y_train)


@step
def eval_step(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series,
              n_estimators: int, max_depth: int, run_name: str) -> float:
    pred = model.predict(X_test)
    f1, acc = f1_score(y_test, pred), accuracy_score(y_test, pred)
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment("breast-cancer-zenml")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({"n_estimators": n_estimators, "max_depth": max_depth})
        mlflow.log_metrics({"f1": f1, "accuracy": acc})
    return float(f1)


@step
def export_step(model: RandomForestClassifier, run_name: str) -> str:
    path = pathlib.Path("models") / run_name / "model.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return str(path)


@pipeline
def training_pipeline(n_estimators: int = 50, max_depth: int = 3, run_name: str = "zenml_baseline"):
    X_tr, X_te, y_tr, y_te = data_step()
    model = train_step(X_tr, y_tr, n_estimators, max_depth)
    eval_step(model, X_te, y_te, n_estimators, max_depth, run_name)
    export_step(model, run_name)


if __name__ == "__main__":
    training_pipeline(50, 3, "zenml_baseline")
    training_pipeline(100, 5, "zenml_n100_d5")
    training_pipeline(200, 10, "zenml_n200_d10")