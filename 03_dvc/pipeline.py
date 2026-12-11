"""Five-stage DVC experiment; paths are relative to this project, not cwd."""
import argparse
import json
from pathlib import Path
import pickle
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from features import SPEND, engineer
from benchmark_utils import run_info

ROOT = Path(__file__).resolve().parent
STAGES = ("sanitize", "prepare", "featurize", "train", "evaluate")
COLUMNS = ["PassengerId", "HomePlanet", "CryoSleep", "Cabin", "Destination",
           "Age", "VIP", *SPEND, "Name"]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_pickle(name, value):
    path = ROOT / "artifacts" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(name):
    # Only load intermediate artifacts created by this pipeline.
    with (ROOT / "artifacts" / name).open("rb") as stream:
        return pickle.load(stream)


def sanitize(params):
    """Normalize whitespace and validate schema without filling missing features."""
    out = ROOT / "artifacts/sanitized"
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ("train", "test", "sample_submission"):
        frame = pd.read_csv(ROOT / "data" / f"{name}.csv")
        expected = (["PassengerId", "Transported"] if name == "sample_submission"
                    else COLUMNS + (["Transported"] if name == "train" else []))
        if set(frame.columns) != set(expected):
            raise ValueError(f"{name}: unexpected schema {list(frame.columns)}")
        if params["sanitize"]["strip_whitespace"]:
            for col in frame.select_dtypes(include="object"):
                frame[col] = frame[col].map(lambda x: x.strip() if isinstance(x, str) else x)
                frame[col] = frame[col].replace("", np.nan)
        if frame.empty or frame.PassengerId.isna().any() or frame.PassengerId.duplicated().any():
            raise ValueError(f"{name}: empty data, missing or duplicate PassengerId")
        if not frame.PassengerId.str.fullmatch(r"\d{4}_\d{2}").all():
            raise ValueError(f"{name}: malformed PassengerId")
        for col in ("CryoSleep", "VIP", "Transported"):
            if col in frame:
                valid = frame[col].dropna().isin([True, False])
                if not valid.all():
                    raise ValueError(f"{name}: {col} must be boolean")
        if name != "sample_submission":
            for col in ["Age", *SPEND]:
                frame[col] = pd.to_numeric(frame[col], errors="raise")
                values = frame[col].dropna()
                if (values < 0).any() or not np.isfinite(values).all():
                    raise ValueError(f"{name}: {col} must be finite and nonnegative")
        if name == "train" and frame.Transported.isna().any():
            raise ValueError("train: missing target")
        tables[name] = frame
    if not tables["test"].PassengerId.equals(tables["sample_submission"].PassengerId):
        raise ValueError("Test and sample submission PassengerId order differs")
    if set(tables["train"].PassengerId) & set(tables["test"].PassengerId):
        raise ValueError("Train and test PassengerId overlap")
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    save_json(out / "report.json", {
        name: {"rows": len(frame), "missing_values": int(frame.isna().sum().sum())}
        for name, frame in tables.items()
    })


def prepare(params):
    """Persist target and repeatable CV folds. Kaggle test is never validation."""
    from sklearn.model_selection import StratifiedKFold

    data = {name: pd.read_csv(ROOT / "artifacts/sanitized" / f"{name}.csv")
            for name in ("train", "test", "sample_submission")}
    y = data["train"].Transported.astype(int).to_numpy()
    config = params["prepare"]
    if config["folds"] < 2 or pd.Series(y).value_counts().min() < config["folds"]:
        raise ValueError("Each class must have at least folds observations; folds >= 2")
    splitter = StratifiedKFold(n_splits=config["folds"], shuffle=True,
                              random_state=config["seed"])
    data["y"] = y
    data["folds"] = list(splitter.split(np.zeros(len(y)), y))
    save_pickle("prepared.pkl", data)


def featurize(params):
    """Keep the original features; optionally run a raw-feature ablation."""
    data = load_pickle("prepared.pkl")
    if params["featurize"]["enabled"]:
        x, test, cats = engineer(data["train"], data["test"])
    else:
        raw = pd.concat([data["train"].drop(columns="Transported"), data["test"]],
                        ignore_index=True).drop(columns=["PassengerId", "Name", "Cabin"])
        cats = raw.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        for col in raw:
            raw[col] = (raw[col].fillna("Missing").astype(str) if col in cats
                        else raw[col].fillna(-999))
        x = raw.iloc[:len(data["train"])].reset_index(drop=True)
        test = raw.iloc[len(data["train"]):].reset_index(drop=True)
    if list(x.columns) != list(test.columns) or x.isna().any().any() or test.isna().any().any():
        raise ValueError("Feature schema mismatch or missing feature values")
    save_pickle("features.pkl", {"x": x, "test": test, "cats": cats})


class LearningCurve:
    """Send CatBoost CPU iteration metrics to DVCLive while fitting."""
    def __init__(self, live, fold, every):
        self.live, self.fold, self.every = live, fold, every
        self.last_iteration = 0

    def log(self, iteration, metrics):
        for dataset, values in metrics.items():
            for metric, history in values.items():
                self.live.log_metric(f"fold_{self.fold}/{dataset}/{metric}", float(history[-1]))
        self.live.log_metric(f"fold_{self.fold}/iteration", iteration)
        self.live.next_step()
        self.last_iteration = iteration

    def after_iteration(self, info):
        if info.iteration == 1 or info.iteration % self.every == 0:
            self.log(info.iteration, info.metrics)
        return True


def train(params):
    from catboost import CatBoostClassifier
    from dvclive import Live
    from sklearn.metrics import accuracy_score

    data, features = load_pickle("prepared.pkl"), load_pickle("features.pkl")
    x, test, y = features["x"], features["test"], data["y"]
    every = params["tracking"]["log_every"]
    if every < 1:
        raise ValueError("tracking.log_every must be >= 1")
    for name in ("models", "artifacts/training"):
        path = ROOT / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
    oof, test_predictions = np.zeros(len(y)), np.zeros(len(test))
    scores, importances = [], []
    config = dict(params["train"])
    patience = config.pop("early_stopping_rounds")
    start = perf_counter()
    # dvc.yaml is managed manually; experiment snapshots belong to `dvc exp run`.
    with Live(dir=str(ROOT / "dvclive"), report="html", save_dvc_exp=False,
              dvcyaml=False) as live:
        live.log_params(params)
        for fold, (a, b) in enumerate(data["folds"], 1):
            model = CatBoostClassifier(**config, loss_function="Logloss", eval_metric="Accuracy",
                                       random_seed=params["prepare"]["seed"] + fold,
                                       verbose=False, allow_writing_files=False, task_type="CPU")
            callback = LearningCurve(live, fold, every)
            model.fit(x.iloc[a], y[a], cat_features=features["cats"],
                      eval_set=(x.iloc[b], y[b]), early_stopping_rounds=patience,
                      callbacks=[callback], verbose=False)
            history = model.get_evals_result()
            iterations = len(history["learn"]["Logloss"])
            if callback.last_iteration != iterations:
                callback.log(iterations, history)
            oof[b] = model.predict_proba(x.iloc[b])[:, 1]
            test_predictions += model.predict_proba(test)[:, 1] / len(data["folds"])
            score = float(accuracy_score(y[b], oof[b] >= 0.5))
            scores.append({"fold": fold, "accuracy": score,
                           "best_iteration": int(model.best_iteration_)})
            importances.append(model.get_feature_importance())
            model.save_model(str(ROOT / "models" / f"fold_{fold}.cbm"))
            live.log_metric("cv/fold_accuracy", score)
            live.log_metric("cv/mean_accuracy", float(np.mean([s["accuracy"] for s in scores])))
            live.next_step()
            print(f"Fold {fold}: accuracy {score:.5f}, best_iteration {model.best_iteration_}", flush=True)
        live.log_metric("oof/accuracy_05", float(accuracy_score(y, oof >= 0.5)))
    out = ROOT / "artifacts/training"
    save_json(out / "run.json", run_info(ROOT, "catboost", params, perf_counter() - start))
    pd.DataFrame({"PassengerId": data["train"].PassengerId, "Actual": y,
                  "OOF_probability": oof}).to_csv(out / "oof_predictions.csv", index=False)
    pd.DataFrame({"PassengerId": data["test"].PassengerId,
                  "Probability": test_predictions}).to_csv(out / "test_probabilities.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "cv_scores.csv", index=False)
    pd.DataFrame({"feature": x.columns, "importance": np.mean(importances, axis=0)}).sort_values(
        "importance", ascending=False).to_csv(out / "feature_importance.csv", index=False)


def evaluate(params):
    from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score

    data = load_pickle("prepared.pkl")
    source, out = ROOT / "artifacts/training", ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(source / "oof_predictions.csv")
    test = pd.read_csv(source / "test_probabilities.csv")
    if not oof.PassengerId.equals(data["train"].PassengerId) or not test.PassengerId.equals(data["test"].PassengerId):
        raise ValueError("Prediction rows do not match prepared data")
    y, probability = data["y"], oof.OOF_probability.to_numpy()
    if not np.array_equal(oof.Actual.to_numpy(), y):
        raise ValueError("OOF targets do not match prepared targets")
    for values in (probability, test.Probability.to_numpy()):
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Invalid predicted probabilities")
    config = params["evaluate"]
    threshold = float(config["threshold"])
    low, high, step = (config[k] for k in ("threshold_min", "threshold_max", "threshold_step"))
    if not (0 <= low <= high <= 1 and step > 0 and 0 <= threshold <= 1):
        raise ValueError("Thresholds must be in [0, 1], with positive step and min <= max")
    thresholds = np.round(np.arange(low, high + step / 2, step), 10)
    thresholds = thresholds[thresholds <= high]
    curve = pd.DataFrame({"threshold": thresholds,
                          "accuracy": [accuracy_score(y, probability >= t) for t in thresholds]})
    if config["optimize_threshold"]:
        threshold = float(curve.loc[curve.accuracy.idxmax(), "threshold"])
    predicted = probability >= threshold
    scores = pd.read_csv(source / "cv_scores.csv")
    metrics = {
        "oof_accuracy_05": float(accuracy_score(y, probability >= 0.5)),
        "oof_accuracy_selected": float(accuracy_score(y, predicted)),
        "threshold": threshold,
        "oof_roc_auc": float(roc_auc_score(y, probability)),
        "oof_log_loss": float(log_loss(y, probability)),
        "cv_accuracy_mean": float(scores.accuracy.mean()),
        "cv_accuracy_std": float(scores.accuracy.std(ddof=0)),
        "folds": len(scores), "train_rows": len(y), "test_rows": len(test),
    }
    submission = data["sample_submission"].copy()
    submission["Transported"] = test.Probability.to_numpy() >= threshold
    submission.to_csv(out / "submission.csv", index=False)
    for name in ("oof_predictions", "test_probabilities", "cv_scores", "feature_importance"):
        shutil.copy2(source / f"{name}.csv", out / f"{name}.csv")
    curve.to_csv(out / "threshold_scores.csv", index=False)
    pd.DataFrame({"actual": y, "predicted": predicted.astype(int)}).to_csv(
        out / "confusion_matrix.csv", index=False)
    save_json(out / "metrics.json", metrics)
    (out / "metrics.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in metrics.items())
        + "\nSelected-threshold accuracy uses the same OOF labels for tuning and scoring."
        + "\nUse oof_accuracy_05 for fixed-threshold comparison; this is not a Kaggle score.\n",
        encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Confusion matrix:\n", confusion_matrix(y, predicted))


def main(default_stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"), nargs="?", default=default_stage or "all")
    parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    args = parser.parse_args()
    with args.params.open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)
    for name in (STAGES if args.stage == "all" else (args.stage,)):
        print(f"== {name} ==", flush=True)
        globals()[name](params)


if __name__ == "__main__":
    main()
