"""Multi-sport GroupKFold training, fold-internal preprocessing, and true OOF stacking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from haruspex_shared.features import get_sport_config

from data_loader import load_training_data
from feature_config import FeatureConfig


def fit_preprocessor(
    X_train: pd.DataFrame,
    feature_cols: list[str],
    cat_features: list[str],
    scale_numeric: bool = False,
) -> dict[str, Any]:
    """Fit categorical OrdinalEncoder and numeric medians strictly on a training split."""
    num_features = [c for c in feature_cols if c not in cat_features]
    num_medians: dict[str, float] = {}
    for col in num_features:
        s = pd.to_numeric(X_train[col], errors="coerce")
        med = float(s.median()) if s.notna().any() else -999.0
        num_medians[col] = med

    ordinal_encoder = None
    if cat_features:
        ordinal_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
            dtype=np.float64,
        )
        cat_df = X_train[cat_features].fillna("Unknown").astype(str)
        ordinal_encoder.fit(cat_df)

    scaler = None
    if scale_numeric:
        X_encoded = transform_features(
            X_train,
            {
                "features": feature_cols,
                "cat_features": cat_features,
                "num_features": num_features,
                "num_medians": num_medians,
                "ordinal_encoder": ordinal_encoder,
                "scaler": None,
            },
            for_catboost=False,
        )
        scaler = StandardScaler()
        scaler.fit(X_encoded.to_numpy(dtype=np.float64))

    return {
        "features": list(feature_cols),
        "cat_features": list(cat_features),
        "num_features": num_features,
        "num_medians": num_medians,
        "ordinal_encoder": ordinal_encoder,
        "scaler": scaler,
    }


def transform_features(
    X: pd.DataFrame,
    preprocessor: dict[str, Any],
    for_catboost: bool = False,
) -> pd.DataFrame:
    """Transform a feature DataFrame using a fitted preprocessor without leaking or failing on unseen labels."""
    feature_cols: list[str] = preprocessor["features"]
    cat_features: list[str] = preprocessor["cat_features"]
    num_features: list[str] = preprocessor["num_features"]
    num_medians: dict[str, float] = preprocessor["num_medians"]

    cols_data: dict[str, Any] = {}
    for col in feature_cols:
        if col not in X.columns:
            cols_data[col] = "Unknown" if col in cat_features else num_medians.get(col, -999.0)
        else:
            cols_data[col] = X[col]
    out = pd.DataFrame(cols_data, index=X.index)

    for col in num_features:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(num_medians.get(col, -999.0)).astype(float)

    if cat_features:
        cat_df = out[cat_features].fillna("Unknown").astype(str)
        if for_catboost:
            for col in cat_features:
                out[col] = cat_df[col]
        else:
            enc: OrdinalEncoder = preprocessor["ordinal_encoder"]
            encoded = enc.transform(cat_df)
            for idx, col in enumerate(cat_features):
                out[col] = encoded[:, idx]

    return out[feature_cols]


def _build_base_estimator(model_type: str, task_type: str, n_classes: int, seed: int) -> Any:
    if model_type == "catboost":
        loss = "MultiClass" if task_type == "multiclass" else "Logloss"
        return CatBoostClassifier(
            iterations=250,
            learning_rate=0.05,
            depth=6,
            loss_function=loss,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
    if model_type == "lightgbm":
        if task_type == "multiclass":
            return lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                n_estimators=200,
                learning_rate=0.05,
                random_state=seed,
                verbosity=-1,
            )
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=200,
            learning_rate=0.05,
            random_state=seed,
            verbosity=-1,
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported base model_type: {model_type}")


def _fit_and_predict_base(
    model_type: str,
    task_type: str,
    n_classes: int,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None,
    feature_cols: list[str],
    cat_features: list[str],
    seed: int,
) -> tuple[Any, dict[str, Any], np.ndarray | None]:
    prep = fit_preprocessor(X_train, feature_cols, cat_features, scale_numeric=False)
    for_cb = model_type == "catboost"
    X_tr = transform_features(X_train, prep, for_catboost=for_cb)
    est = _build_base_estimator(model_type, task_type, n_classes, seed)

    if for_cb:
        tr_pool = Pool(X_tr, y_train, cat_features=cat_features)
        if X_val is not None:
            X_va = transform_features(X_val, prep, for_catboost=True)
            va_pool = Pool(X_va, cat_features=cat_features)
            est.fit(tr_pool)
            proba = np.asarray(est.predict_proba(va_pool), dtype=np.float64)
            return est, prep, proba
        est.fit(tr_pool)
        return est, prep, None

    est.fit(X_tr, y_train)
    if X_val is not None:
        X_va = transform_features(X_val, prep, for_catboost=False)
        proba = np.asarray(est.predict_proba(X_va), dtype=np.float64)
        return est, prep, proba
    return est, prep, None


def predict_bundle_proba(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Predict class probabilities from any serialized Haruspex ModelBundle."""
    model_type = bundle["model_type"]
    task_type = bundle["task_type"]

    if model_type == "stacked":
        base_bundles: dict[str, dict[str, Any]] = bundle["model"]["base_bundles"]
        base_order: list[str] = bundle["model"]["base_order"]
        meta_model = bundle["model"]["meta_model"]
        meta_cols = []
        for name in base_order:
            p = predict_bundle_proba(base_bundles[name], X)
            if task_type == "field_binary":
                meta_cols.append(p[:, 1:2])
            else:
                meta_cols.append(p)
        meta_X = np.hstack(meta_cols)
        return np.asarray(meta_model.predict_proba(meta_X), dtype=np.float64)

    prep = bundle["preprocessor"]
    for_cb = model_type == "catboost"
    X_t = transform_features(X, prep, for_catboost=for_cb)
    model = bundle["model"]
    if for_cb:
        pool = Pool(X_t, cat_features=prep["cat_features"])
        return np.asarray(model.predict_proba(pool), dtype=np.float64)
    return np.asarray(model.predict_proba(X_t), dtype=np.float64)


def _compute_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: pd.Series,
    task_type: str,
    n_classes: int,
) -> dict[str, float]:
    labels = list(range(n_classes))
    ll = float(log_loss(y_true, np.clip(proba, 1e-7, 1.0 - 1e-7), labels=labels))
    preds = np.argmax(proba, axis=1)
    acc = float(accuracy_score(y_true, preds))

    metrics: dict[str, float] = {"log_loss": round(ll, 5), "accuracy": round(acc, 5)}

    if task_type == "field_binary":
        pos = proba[:, 1]
        metrics["brier_score"] = round(float(brier_score_loss(y_true, pos)), 5)
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, pos)), 5)
        # Event top-1 accuracy: did highest-probability entrant in each event win?
        ev_df = pd.DataFrame({"event_id": groups.values, "y": y_true, "p": pos})
        top_hits = []
        for _, grp in ev_df.groupby("event_id"):
            if grp["y"].sum() > 0:
                best_idx = grp["p"].idxmax()
                top_hits.append(int(grp.loc[best_idx, "y"] == 1))
        if top_hits:
            metrics["event_top1_accuracy"] = round(float(np.mean(top_hits)), 5)
    else:
        y_onehot = np.eye(n_classes)[y_true]
        metrics["brier_score"] = round(float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1))), 5)
        if len(np.unique(y_true)) == n_classes:
            metrics["roc_auc_ovr"] = round(float(roc_auc_score(y_true, proba, multi_class="ovr")), 5)
    return metrics


def _align_proba(proba: np.ndarray, est_classes: np.ndarray, n_classes: int) -> np.ndarray:
    if proba.shape[1] == n_classes and np.array_equal(est_classes, np.arange(n_classes)):
        return proba
    aligned = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    for col_idx, cls in enumerate(est_classes):
        cls_int = int(cls)
        if 0 <= cls_int < n_classes:
            aligned[:, cls_int] = proba[:, col_idx]
    row_sums = aligned.sum(axis=1, keepdims=True)
    aligned = np.where(row_sums > 0, aligned / row_sums, 1.0 / n_classes)
    return aligned


def train_model(
    sport: str,
    model_type: str,
    source: str,
    output_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    feature_config: FeatureConfig | None = None,
) -> dict[str, Any]:
    """Train a single model or true OOF stacked ensemble for a sport and persist a ModelBundle .joblib."""
    sport_key = sport.strip().lower()
    cfg = get_sport_config(sport_key)
    task_type: str = cfg["task_type"]
    outcome_classes: list[str] = list(cfg["outcome_classes"])
    n_classes = len(outcome_classes)
    fc = feature_config or FeatureConfig(sport=sport_key)

    X, y, groups, feature_cols, cat_features, _ = load_training_data(source, sport_key, fc)
    n_unique_events = int(groups.nunique())
    effective_splits = min(n_splits, n_unique_events)
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 distinct events for GroupKFold CV; found {n_unique_events}")

    gkf = GroupKFold(n_splits=effective_splits)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if model_type == "stacked":
        base_order = ["catboost", "lightgbm", "random_forest"]
        col_width = 1 if task_type == "field_binary" else n_classes
        oof_meta = np.zeros((len(X), len(base_order) * col_width), dtype=np.float64)

        # True out-of-fold base predictions (fresh base models fitted inside every fold!)
        for train_idx, val_idx in gkf.split(X, y, groups):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr = y.iloc[train_idx]
            for b_idx, b_type in enumerate(base_order):
                est, _, raw_p = _fit_and_predict_base(
                    b_type, task_type, n_classes, X_tr, y_tr, X_va, feature_cols, cat_features, seed
                )
                aligned = _align_proba(raw_p, np.asarray(est.classes_), n_classes)
                start_c = b_idx * col_width
                if task_type == "field_binary":
                    oof_meta[val_idx, start_c : start_c + 1] = aligned[:, 1:2]
                else:
                    oof_meta[val_idx, start_c : start_c + col_width] = aligned

        # Evaluate meta-model via GroupKFold OOF on oof_meta
        meta_oof_proba = np.zeros((len(X), n_classes), dtype=np.float64)
        for train_idx, val_idx in gkf.split(oof_meta, y, groups):
            m = LogisticRegression(random_state=seed, max_iter=1000)
            m.fit(oof_meta[train_idx], y.iloc[train_idx])
            meta_oof_proba[val_idx] = _align_proba(m.predict_proba(oof_meta[val_idx]), np.asarray(m.classes_), n_classes)

        cv_metrics = _compute_metrics(y.to_numpy(), meta_oof_proba, groups, task_type, n_classes)

        # Fit final meta-model on all OOF predictions & final base models on full data
        final_meta = LogisticRegression(random_state=seed, max_iter=1000)
        final_meta.fit(oof_meta, y)

        base_bundles: dict[str, dict[str, Any]] = {}
        for b_type in base_order:
            est, prep, _ = _fit_and_predict_base(
                b_type, task_type, n_classes, X, y, None, feature_cols, cat_features, seed
            )
            base_bundles[b_type] = {
                "bundle_version": 2,
                "sport": sport_key,
                "task_type": task_type,
                "model_type": b_type,
                "outcome_classes": outcome_classes,
                "features": feature_cols,
                "cat_features": cat_features,
                "num_features": prep["num_features"],
                "preprocessor": prep,
                "model": est,
            }

        bundle = {
            "bundle_version": 2,
            "sport": sport_key,
            "task_type": task_type,
            "model_type": "stacked",
            "outcome_classes": outcome_classes,
            "features": feature_cols,
            "cat_features": cat_features,
            "num_features": [c for c in feature_cols if c not in cat_features],
            "preprocessor": None,
            "model": {"meta_model": final_meta, "base_bundles": base_bundles, "base_order": base_order},
            "cv_metrics": cv_metrics,
            "feature_groups": fc.get_enabled_groups(),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        model_path = out_path / f"{sport_key}_stacked.joblib"
        joblib.dump(bundle, model_path)
        return {"model_path": str(model_path), "bundle": bundle, "cv_metrics": cv_metrics, "oof_preds": oof_meta}

    # Single base model training with GroupKFold CV
    oof_proba = np.zeros((len(X), n_classes), dtype=np.float64)
    for train_idx, val_idx in gkf.split(X, y, groups):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr = y.iloc[train_idx]
        est, _, raw_p = _fit_and_predict_base(
            model_type, task_type, n_classes, X_tr, y_tr, X_va, feature_cols, cat_features, seed
        )
        oof_proba[val_idx] = _align_proba(raw_p, np.asarray(est.classes_), n_classes)

    cv_metrics = _compute_metrics(y.to_numpy(), oof_proba, groups, task_type, n_classes)
    final_est, final_prep, _ = _fit_and_predict_base(
        model_type, task_type, n_classes, X, y, None, feature_cols, cat_features, seed
    )

    bundle = {
        "bundle_version": 2,
        "sport": sport_key,
        "task_type": task_type,
        "model_type": model_type,
        "outcome_classes": outcome_classes,
        "features": feature_cols,
        "cat_features": cat_features,
        "num_features": final_prep["num_features"],
        "preprocessor": final_prep,
        "model": final_est,
        "cv_metrics": cv_metrics,
        "feature_groups": fc.get_enabled_groups(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    model_path = out_path / f"{sport_key}_{model_type}.joblib"
    joblib.dump(bundle, model_path)
    return {"model_path": str(model_path), "bundle": bundle, "cv_metrics": cv_metrics, "oof_preds": oof_proba}


def train_all_models(
    sport: str,
    source: str,
    output_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    feature_config: FeatureConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Train CatBoost, LightGBM, Random Forest, and Stacked Ensemble and save comparison JSON."""
    results: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}
    for mtype in ("catboost", "lightgbm", "random_forest", "stacked"):
        res = train_model(sport, mtype, source, output_dir, n_splits=n_splits, seed=seed, feature_config=feature_config)
        results[mtype] = res
        summary[mtype] = {"model_path": res["model_path"], "cv_metrics": res["cv_metrics"]}

    comp_path = Path(output_dir) / f"{sport.strip().lower()}_model_comparison.json"
    comp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results
