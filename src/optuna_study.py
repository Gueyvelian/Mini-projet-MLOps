import optuna
from train import run


def objective(trial):
    return run(
        n_estimators=trial.suggest_int("n_estimators", 50, 400),
        max_depth=trial.suggest_int("max_depth", 2, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
        run_name=f"optuna_trial_{trial.number}",
        out=f"models/optuna_trial_{trial.number}",
    )


study = optuna.create_study(direction="maximize", study_name="rf-f1")
study.optimize(objective, n_trials=8)
print("BEST:", study.best_params, study.best_value)
bp = study.best_params
run(bp["n_estimators"], bp["max_depth"], bp["min_samples_split"], "optuna_best", out="models/v2")