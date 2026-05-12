from pathlib import Path
from io import StringIO
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from app.backend.config import MODELS_DIR, RANDOM_STATE
from app.backend.utils.io import save_artifact

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


NON_FEATURE_COLUMNS = {
    "tx_id",
    "timestamp",
    "user_id",
    "account_id",
    "merchant_id",
    "ip_address",
    "risk_level",
    "is_fraud",
}


def _get_feature_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns if col not in NON_FEATURE_COLUMNS]


def train_models(df: pd.DataFrame) -> Tuple[Dict[str, object], Dict[str, str], List[str]]:
    raw_feature_cols = _get_feature_columns(df)
    x = pd.get_dummies(
        df[raw_feature_cols],
        columns=["country", "device_type", "channel", "transaction_type"],
        drop_first=True,
    )
    feature_cols = x.columns.tolist()
    y = df["is_fraud"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    models: Dict[str, object] = {}
    metrics: Dict[str, str] = {}
    leaderboard_rows = []
    roc_rows = []
    cm_rows = []
    fi_rows = []

    def _register_metrics(model_name: str, y_true: pd.Series, probs: np.ndarray) -> None:
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y_true, probs)
        acc = accuracy_score(y_true, preds)
        pre = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

        leaderboard_rows.append(
            {
                "model": model_name,
                "roc_auc": round(float(auc), 5),
                "accuracy": round(float(acc), 5),
                "precision": round(float(pre), 5),
                "recall": round(float(rec), 5),
                "f1": round(float(f1), 5),
            }
        )
        cm_rows.append({"model": model_name, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})

        fpr, tpr, thresholds = roc_curve(y_true, probs)
        for idx in range(len(fpr)):
            roc_rows.append(
                {
                    "model": model_name,
                    "fpr": float(fpr[idx]),
                    "tpr": float(tpr[idx]),
                    "threshold": float(thresholds[idx]),
                }
            )

    random_forest = RandomForestClassifier(
        n_estimators=250, max_depth=12, random_state=RANDOM_STATE, class_weight="balanced"
    )
    random_forest.fit(x_train, y_train)
    rf_probs = random_forest.predict_proba(x_test)[:, 1]
    metrics["random_forest_auc"] = f"{roc_auc_score(y_test, rf_probs):.4f}"
    metrics["random_forest_report"] = classification_report(y_test, (rf_probs > 0.5).astype(int))
    models["random_forest"] = random_forest
    _register_metrics("random_forest", y_test, rf_probs)
    rf_importance = pd.DataFrame({"feature": feature_cols, "importance": random_forest.feature_importances_})
    rf_importance["model"] = "random_forest"
    fi_rows.extend(rf_importance.to_dict(orient="records"))

    isolation_forest = IsolationForest(
        n_estimators=250, contamination=0.05, random_state=RANDOM_STATE
    )
    isolation_forest.fit(x_train)
    anomaly_score = isolation_forest.decision_function(x_test)
    anomaly_prob = ((-anomaly_score - (-anomaly_score).min()) / (np.ptp(-anomaly_score) + 1e-9)).clip(0, 1)
    metrics["isolation_forest_auc"] = f"{roc_auc_score(y_test, anomaly_prob):.4f}"
    models["isolation_forest"] = isolation_forest
    _register_metrics("isolation_forest", y_test, anomaly_prob)

    if XGBClassifier is not None:
        xgb_model = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        )
        xgb_model.fit(x_train, y_train)
        xgb_probs = xgb_model.predict_proba(x_test)[:, 1]
        metrics["xgboost_auc"] = f"{roc_auc_score(y_test, xgb_probs):.4f}"
        models["xgboost"] = xgb_model
        _register_metrics("xgboost", y_test, xgb_probs)
        xgb_importance = pd.DataFrame({"feature": feature_cols, "importance": xgb_model.feature_importances_})
        xgb_importance["model"] = "xgboost"
        fi_rows.extend(xgb_importance.to_dict(orient="records"))
    else:
        metrics["xgboost_auc"] = "not_available"

    metrics["model_leaderboard"] = pd.DataFrame(leaderboard_rows).sort_values("roc_auc", ascending=False).to_json(
        orient="records"
    )
    metrics["roc_curve_points"] = pd.DataFrame(roc_rows).to_json(orient="records")
    metrics["confusion_matrices"] = pd.DataFrame(cm_rows).to_json(orient="records")
    metrics["feature_importances"] = pd.DataFrame(fi_rows).to_json(orient="records")

    return models, metrics, feature_cols


def save_models(models: Dict[str, object], feature_cols: List[str], output_dir: Path = MODELS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_artifact(models, output_dir / "fraud_models.joblib")
    save_artifact(feature_cols, output_dir / "feature_columns.joblib")


def save_evaluation_artifacts(metrics: Dict[str, str], output_dir: Path = MODELS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_df = pd.read_json(StringIO(metrics["model_leaderboard"]))
    roc_df = pd.read_json(StringIO(metrics["roc_curve_points"]))
    cm_df = pd.read_json(StringIO(metrics["confusion_matrices"]))
    fi_df = pd.read_json(StringIO(metrics["feature_importances"]))

    leaderboard_df.to_csv(output_dir / "model_leaderboard.csv", index=False)
    roc_df.to_csv(output_dir / "roc_curve.csv", index=False)
    cm_df.to_csv(output_dir / "confusion_matrices.csv", index=False)
    fi_df.to_csv(output_dir / "feature_importance.csv", index=False)
