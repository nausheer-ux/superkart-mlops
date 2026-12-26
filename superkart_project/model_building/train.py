"""Model building with MLflow experiment tracking.

Tunes three tree-based regressors with GridSearchCV, logs every tried
parameter combination to MLflow, evaluates on the test set and saves the
best model (by cross-validated R2) for deployment.
"""
import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SPLITS = "superkart_project/splits"
MODEL_PATH = "superkart_project/deployment/best_model.joblib"

Xtrain = pd.read_csv(f"{SPLITS}/Xtrain.csv")
Xtest = pd.read_csv(f"{SPLITS}/Xtest.csv")
ytrain = pd.read_csv(f"{SPLITS}/ytrain.csv").squeeze("columns")
ytest = pd.read_csv(f"{SPLITS}/ytest.csv").squeeze("columns")

numeric = Xtrain.select_dtypes(include="number").columns.tolist()
categorical = Xtrain.select_dtypes(exclude="number").columns.tolist()
print("Numeric:", numeric)
print("Categorical:", categorical)

preprocessor = make_column_transformer(
    (StandardScaler(), numeric),
    (OneHotEncoder(handle_unknown="ignore"), categorical),
)

candidates = {
    "RandomForest": (
        RandomForestRegressor(random_state=42),
        {"randomforestregressor__n_estimators": [100, 200],
         "randomforestregressor__max_depth": [6, 10, None],
         "randomforestregressor__min_samples_leaf": [1, 3]},
    ),
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=42),
        {"gradientboostingregressor__n_estimators": [100, 200],
         "gradientboostingregressor__learning_rate": [0.05, 0.1],
         "gradientboostingregressor__max_depth": [2, 3, 4]},
    ),
    "XGBoost": (
        XGBRegressor(random_state=42, n_jobs=1),
        {"xgbregressor__n_estimators": [100, 200],
         "xgbregressor__learning_rate": [0.05, 0.1],
         "xgbregressor__max_depth": [2, 3, 4]},
    ),
}


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


mlflow.set_experiment("SuperKart_Sales_Forecast")

results = []
best = {"cv_r2": -np.inf}

for name, (estimator, grid) in candidates.items():
    pipe = make_pipeline(preprocessor, estimator)
    with mlflow.start_run(run_name=name):
        search = GridSearchCV(pipe, grid, cv=3, scoring="r2", n_jobs=-1)
        search.fit(Xtrain, ytrain)

        # log every tuned parameter combination as a nested run
        for params, score in zip(search.cv_results_["params"],
                                 search.cv_results_["mean_test_score"]):
            with mlflow.start_run(nested=True):
                mlflow.log_param("algorithm", name)
                mlflow.log_params({k.split("__")[-1]: v for k, v in params.items()})
                mlflow.log_metric("cv_r2", float(score))

        model = search.best_estimator_
        train_m = evaluate(model, Xtrain, ytrain)
        test_m = evaluate(model, Xtest, ytest)

        mlflow.log_param("algorithm", name)
        mlflow.log_params({f"best_{k.split('__')[-1]}": v
                           for k, v in search.best_params_.items()})
        mlflow.log_metric("best_cv_r2", float(search.best_score_))
        for k, v in train_m.items():
            mlflow.log_metric(f"train_{k}", v)
        for k, v in test_m.items():
            mlflow.log_metric(f"test_{k}", v)

        results.append({"model": name, "cv_r2": search.best_score_,
                        "train_r2": train_m["r2"], "test_r2": test_m["r2"],
                        "test_rmse": test_m["rmse"], "test_mae": test_m["mae"],
                        "best_params": search.best_params_})
        if search.best_score_ > best["cv_r2"]:
            best = {"name": name, "cv_r2": search.best_score_, "model": model,
                    "test": test_m}

summary = pd.DataFrame(results).drop(columns="best_params")
print("\nModel comparison:")
print(summary.round(4).to_string(index=False))
print("\nBest hyperparameters per model:")
for r in results:
    print(f"  {r['model']}: {r['best_params']}")

print(f"\nBest model: {best['name']} (cv R2 = {best['cv_r2']:.4f})")
print("Test metrics:", {k: round(v, 4) for k, v in best["test"].items()})

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(best["model"], MODEL_PATH)
print(f"Saved best model to {MODEL_PATH}")
