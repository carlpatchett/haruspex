"""Multi-sport walk-forward / GroupKFold training, probability calibration, and true OOF stacking."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from haruspex_shared.catalog import record_pipeline_run, register_model_bundle
from haruspex_shared.features import get_sport_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OrdinalEncoder

from .calibration import apply_temperature, compute_ece, fit_temperature, normalize_field_event_probs
from .data_loader import load_training_data
from .feature_config import FeatureConfig
from .splits import ChronologicalEventSplit


def fit_preprocessor(
    X_train: pd.DataFrame,
    feature_cols: list[str],
    cat_features: list[str],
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

    return {
        "features": list(feature_cols),
        "cat_features": list(cat_features),
        "num_features": num_features,
        "num_medians": num_medians,
        "ordinal_encoder": ordinal_encoder,
    }


def transform_features(
    X: pd.DataFrame,
    preprocessor: dict[str, Any],
    for_catboost: bool = False,
) -> pd.DataFrame:
    """Transform a feature DataFrame using a fitted preprocessor without fragmentation or label crashes."""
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
        loss = "MultiClass" if (task_type == "multiclass" and n_classes > 2) else "Logloss"
        return CatBoostClassifier(
            iterations=250,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=5.0,
            loss_function=loss,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
    if model_type == "lightgbm":
        if task_type == "multiclass" and n_classes > 2:
            return lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                n_estimators=150,
                learning_rate=0.03,
                min_child_samples=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=seed,
                verbosity=-1,
            )
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=150,
            learning_rate=0.03,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            verbosity=-1,
        )
    if model_type == "random_forest":
        # Avoid class_weight="balanced" so predicted probabilities remain calibrated to empirical priors
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            random_state=seed,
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
    prep = fit_preprocessor(X_train, feature_cols, cat_features)
    for_cb = model_type == "catboost"
    X_tr = transform_features(X_train, prep, for_catboost=for_cb)
    est = _build_base_estimator(model_type, task_type, n_classes, seed)

    if for_cb:
        tr_pool = Pool(X_tr, y_train, cat_features=cat_features)
        est.fit(tr_pool)
        if X_val is not None:
            X_va = transform_features(X_val, prep, for_catboost=True)
            va_pool = Pool(X_va, cat_features=cat_features)
            proba = np.asarray(est.predict_proba(va_pool), dtype=np.float64)
            return est, prep, proba
        return est, prep, None

    est.fit(X_tr, y_train)
    if X_val is not None:
        X_va = transform_features(X_val, prep, for_catboost=False)
        proba = np.asarray(est.predict_proba(X_va), dtype=np.float64)
        return est, prep, proba
    return est, prep, None


def predict_bundle_proba(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Predict calibrated class probabilities from any serialized Haruspex ModelBundle."""
    model_type = bundle["model_type"]
    task_type = bundle["task_type"]
    temperature = float(bundle.get("temperature", 1.0))

    if model_type == "stacked":
        base_bundles: dict[str, dict[str, Any]] = bundle["model"]["base_bundles"]
        base_order: list[str] = bundle["model"]["base_order"]
        meta_model = bundle["model"]["meta_model"]
        meta_cols = []
        for name in base_order:
            p = predict_bundle_proba(base_bundles[name], X)
            meta_cols.append(p[:, 1:2] if task_type == "field_binary" else p)
        raw_proba = np.asarray(meta_model.predict_proba(np.hstack(meta_cols)), dtype=np.float64)
        return apply_temperature(raw_proba, temperature)

    prep = bundle["preprocessor"]
    for_cb = model_type == "catboost"
    X_t = transform_features(X, prep, for_catboost=for_cb)
    model = bundle["model"]
    if for_cb:
        pool = Pool(X_t, cat_features=prep["cat_features"])
        raw_proba = np.asarray(model.predict_proba(pool), dtype=np.float64)
    else:
        raw_proba = np.asarray(model.predict_proba(X_t), dtype=np.float64)
    return apply_temperature(raw_proba, temperature)


def _align_proba(proba: np.ndarray, est_classes: np.ndarray, n_classes: int) -> np.ndarray:
    if proba.shape[1] == n_classes and np.array_equal(est_classes, np.arange(n_classes)):
        return proba
    aligned = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    for col_idx, cls in enumerate(est_classes):
        cls_int = int(cls)
        if 0 <= cls_int < n_classes:
            aligned[:, cls_int] = proba[:, col_idx]
    row_sums = aligned.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, aligned / row_sums, 1.0 / n_classes)


def _compute_market_baseline(
    y_true: np.ndarray,
    groups: pd.Series,
    meta_df: pd.DataFrame | None,
    task_type: str,
    n_classes: int,
) -> dict[str, float | None]:
    if meta_df is None or meta_df.empty:
        return {"market_log_loss": None, "market_brier_score": None}

    if task_type == "field_binary":
        odds_col = "market_odds_decimal" if "market_odds_decimal" in meta_df.columns else (
            "sp_decimal" if "sp_decimal" in meta_df.columns else None
        )
        if odds_col is None:
            return {"market_log_loss": None, "market_brier_score": None}
        odds = pd.to_numeric(meta_df[odds_col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(odds) & (odds >= 1.0)
        if not valid.all():
            return {"market_log_loss": None, "market_brier_score": None}
        inv = 1.0 / odds
        mkt_p = normalize_field_event_probs(inv, groups)
        ll = float(log_loss(y_true, np.clip(mkt_p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        brier = float(brier_score_loss(y_true, mkt_p))
        return {"market_log_loss": round(ll, 5), "market_brier_score": round(brier, 5)}

    req: tuple[str, ...] = (
        ("market_odds_home", "market_odds_away")
        if n_classes == 2
        else ("market_odds_home", "market_odds_draw", "market_odds_away")
    )
    if n_classes not in (2, 3) or not all(c in meta_df.columns for c in req):
        return {"market_log_loss": None, "market_brier_score": None}
    odds_mat = np.column_stack([pd.to_numeric(meta_df[c], errors="coerce").to_numpy(dtype=np.float64) for c in req])
    if not (np.isfinite(odds_mat).all() and (odds_mat >= 1.0).all()):
        return {"market_log_loss": None, "market_brier_score": None}
    inv = 1.0 / odds_mat
    mkt_probs = inv / inv.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, np.clip(mkt_probs, 1e-7, 1.0 - 1e-7), labels=list(range(n_classes))))
    y_oh = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((mkt_probs - y_oh) ** 2, axis=1)))
    return {"market_log_loss": round(ll, 5), "market_brier_score": round(brier, 5)}


def _compute_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    groups: pd.Series,
    task_type: str,
    n_classes: int,
    meta_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    labels = list(range(n_classes))
    market_stats = _compute_market_baseline(y_true, groups, meta_df, task_type, n_classes)

    if task_type == "field_binary":
        pos_norm = normalize_field_event_probs(proba[:, 1], groups)
        ll = float(log_loss(y_true, np.clip(pos_norm, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        brier = float(brier_score_loss(y_true, pos_norm))
        ece = compute_ece(pos_norm, y_true)
        ev_df = pd.DataFrame({"event_id": groups.values, "y": y_true, "p": pos_norm})
        top_hits = []
        for _, grp in ev_df.groupby("event_id"):
            if grp["y"].sum() > 0:
                best_idx = grp["p"].idxmax()
                top_hits.append(int(grp.loc[best_idx, "y"] == 1))
        top1_acc = float(np.mean(top_hits)) if top_hits else 0.0
        metrics: dict[str, Any] = {
            "log_loss": round(ll, 5),
            "event_normalized_log_loss": round(ll, 5),
            "brier_score": round(brier, 5),
            "ece": ece,
            "accuracy": round(float(accuracy_score(y_true, (pos_norm >= 0.5).astype(int))), 5),
            "event_top1_accuracy": round(top1_acc, 5),
            **market_stats,
        }
        if len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, pos_norm)), 5)
        return metrics

    ll = float(log_loss(y_true, np.clip(proba, 1e-7, 1.0 - 1e-7), labels=labels))
    preds = np.argmax(proba, axis=1)
    acc = float(accuracy_score(y_true, preds))
    y_onehot = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))
    ece = compute_ece(proba.reshape(-1), y_onehot.reshape(-1))
    metrics = {
        "log_loss": round(ll, 5),
        "brier_score": round(brier, 5),
        "ece": ece,
        "accuracy": round(acc, 5),
        **market_stats,
    }
    if len(np.unique(y_true)) == n_classes:
        if n_classes == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, proba[:, 1])), 5)
        else:
            metrics["roc_auc_ovr"] = round(float(roc_auc_score(y_true, proba, multi_class="ovr")), 5)
    return metrics


def _get_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    meta_df: pd.DataFrame,
    n_splits: int,
    cv_strategy: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if cv_strategy == "walk_forward":
        event_dates = meta_df["event_date"] if "event_date" in meta_df.columns else None
        splitter = ChronologicalEventSplit(n_splits=n_splits)
        return list(splitter.split(X, y, groups, event_dates=event_dates))
    if cv_strategy == "group_kfold":
        eff = min(n_splits, int(groups.nunique()))
        return list(GroupKFold(n_splits=eff).split(X, y, groups))
    raise ValueError(f"Unsupported cv_strategy '{cv_strategy}'. Expected 'walk_forward' or 'group_kfold'.")


def train_model(
    sport: str,
    model_type: str,
    source: str,
    output_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    feature_config: FeatureConfig | None = None,
    cv_strategy: str = "walk_forward",
) -> dict[str, Any]:
    """Train a calibrated single model or true OOF stacked ensemble and persist a ModelBundle .joblib."""
    t0 = time.perf_counter()
    sport_key = sport.strip().lower()
    cfg = get_sport_config(sport_key)
    task_type: str = cfg["task_type"]
    outcome_classes: list[str] = list(cfg["outcome_classes"])
    n_classes = len(outcome_classes)
    fc = feature_config or FeatureConfig(sport=sport_key)

    X, y, groups, feature_cols, cat_features, meta_df = load_training_data(source, sport_key, fc)
    n_unique_events = int(groups.nunique())
    if n_unique_events < 2:
        raise ValueError(f"Need at least 2 distinct events for CV; found {n_unique_events}")

    splits = _get_cv_splits(X, y, groups, meta_df, n_splits=n_splits, cv_strategy=cv_strategy)
    if not splits:
        raise ValueError("CV splitter produced zero folds")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    covered_mask = np.zeros(len(X), dtype=bool)
    for _, val_idx in splits:
        covered_mask[val_idx] = True

    if model_type == "stacked":
        base_order = ["catboost", "lightgbm", "random_forest"]
        col_width = 1 if task_type == "field_binary" else n_classes
        oof_meta = np.zeros((len(X), len(base_order) * col_width), dtype=np.float64)

        for train_idx, val_idx in splits:
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr = y.iloc[train_idx]
            for b_idx, b_type in enumerate(base_order):
                est, _, raw_p = _fit_and_predict_base(
                    b_type, task_type, n_classes, X_tr, y_tr, X_va, feature_cols, cat_features, seed
                )
                assert raw_p is not None
                aligned = _align_proba(raw_p, np.asarray(est.classes_), n_classes)
                start_c = b_idx * col_width
                if task_type == "field_binary":
                    oof_meta[val_idx, start_c : start_c + 1] = aligned[:, 1:2]
                else:
                    oof_meta[val_idx, start_c : start_c + col_width] = aligned

        # Evaluate meta-model via chronological/grouped splits over covered OOF rows
        cov_indices = np.flatnonzero(covered_mask)
        cov_X_meta = oof_meta[cov_indices]
        cov_y = y.iloc[cov_indices].reset_index(drop=True)
        cov_groups = groups.iloc[cov_indices].reset_index(drop=True)
        cov_meta_df = meta_df.iloc[cov_indices].reset_index(drop=True)

        meta_splits = _get_cv_splits(
            pd.DataFrame(cov_X_meta),
            cov_y,
            cov_groups,
            cov_meta_df,
            n_splits=min(3, max(2, len(splits) - 1)),
            cv_strategy="group_kfold",
        )
        meta_oof_proba = np.zeros((len(cov_indices), n_classes), dtype=np.float64)
        for tr_m, va_m in meta_splits:
            m = LogisticRegression(random_state=seed, max_iter=1000)
            m.fit(cov_X_meta[tr_m], cov_y.iloc[tr_m])
            meta_oof_proba[va_m] = _align_proba(m.predict_proba(cov_X_meta[va_m]), np.asarray(m.classes_), n_classes)

        temperature = fit_temperature(meta_oof_proba, cov_y.to_numpy(), cov_groups, task_type=task_type)
        cal_meta_oof = apply_temperature(meta_oof_proba, temperature)
        cv_metrics = _compute_metrics(cov_y.to_numpy(), cal_meta_oof, cov_groups, task_type, n_classes, cov_meta_df)

        final_meta = LogisticRegression(random_state=seed, max_iter=1000)
        final_meta.fit(cov_X_meta, cov_y)

        base_bundles: dict[str, dict[str, Any]] = {}
        for b_type in base_order:
            est, prep, _ = _fit_and_predict_base(
                b_type, task_type, n_classes, X, y, None, feature_cols, cat_features, seed
            )
            base_bundles[b_type] = {
                "bundle_version": 3,
                "sport": sport_key,
                "task_type": task_type,
                "model_type": b_type,
                "outcome_classes": outcome_classes,
                "features": feature_cols,
                "cat_features": cat_features,
                "num_features": prep["num_features"],
                "preprocessor": prep,
                "model": est,
                "temperature": 1.0,
            }

        bundle = {
            "bundle_version": 3,
            "sport": sport_key,
            "task_type": task_type,
            "model_type": "stacked",
            "odds_mode": fc.odds_mode,
            "cv_strategy": cv_strategy,
            "temperature": temperature,
            "outcome_classes": outcome_classes,
            "features": feature_cols,
            "cat_features": cat_features,
            "num_features": [c for c in feature_cols if c not in cat_features],
            "preprocessor": None,
            "model": {"meta_model": final_meta, "base_bundles": base_bundles, "base_order": base_order},
            "cv_metrics": cv_metrics,
            "feature_groups": fc.get_enabled_groups(),
            "trained_at": datetime.now(UTC).isoformat(),
        }
        model_path = out_path / f"{sport_key}_stacked.joblib"
        joblib.dump(bundle, model_path)
        if source.startswith("md:") or source.endswith(".duckdb"):
            register_model_bundle(source, bundle, str(model_path))
            record_pipeline_run(
                source,
                stage="train",
                sport=sport_key,
                rows_written=len(X),
                completed_events=n_unique_events,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return {"model_path": str(model_path), "bundle": bundle, "cv_metrics": cv_metrics, "oof_preds": oof_meta}

    # Single base model training with walk-forward or GroupKFold CV
    oof_proba = np.zeros((len(X), n_classes), dtype=np.float64)
    for train_idx, val_idx in splits:
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr = y.iloc[train_idx]
        est, _, raw_p = _fit_and_predict_base(
            model_type, task_type, n_classes, X_tr, y_tr, X_va, feature_cols, cat_features, seed
        )
        assert raw_p is not None
        oof_proba[val_idx] = _align_proba(raw_p, np.asarray(est.classes_), n_classes)

    cov_idx = np.flatnonzero(covered_mask)
    cov_oof = oof_proba[cov_idx]
    cov_y = y.iloc[cov_idx].to_numpy()
    cov_groups = groups.iloc[cov_idx].reset_index(drop=True)
    cov_meta = meta_df.iloc[cov_idx].reset_index(drop=True)

    temperature = fit_temperature(cov_oof, cov_y, cov_groups, task_type=task_type)
    cal_oof = apply_temperature(cov_oof, temperature)
    cv_metrics = _compute_metrics(cov_y, cal_oof, cov_groups, task_type, n_classes, cov_meta)

    final_est, final_prep, _ = _fit_and_predict_base(
        model_type, task_type, n_classes, X, y, None, feature_cols, cat_features, seed
    )

    bundle = {
        "bundle_version": 3,
        "sport": sport_key,
        "task_type": task_type,
        "model_type": model_type,
        "odds_mode": fc.odds_mode,
        "cv_strategy": cv_strategy,
        "temperature": temperature,
        "outcome_classes": outcome_classes,
        "features": feature_cols,
        "cat_features": cat_features,
        "num_features": final_prep["num_features"],
        "preprocessor": final_prep,
        "model": final_est,
        "cv_metrics": cv_metrics,
        "feature_groups": fc.get_enabled_groups(),
        "trained_at": datetime.now(UTC).isoformat(),
    }
    model_path = out_path / f"{sport_key}_{model_type}.joblib"
    joblib.dump(bundle, model_path)
    if source.startswith("md:") or source.endswith(".duckdb"):
        register_model_bundle(source, bundle, str(model_path))
        record_pipeline_run(
            source,
            stage="train",
            sport=sport_key,
            rows_written=len(X),
            completed_events=n_unique_events,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    return {"model_path": str(model_path), "bundle": bundle, "cv_metrics": cv_metrics, "oof_preds": cal_oof}


def train_all_models(
    sport: str,
    source: str,
    output_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    feature_config: FeatureConfig | None = None,
    cv_strategy: str = "walk_forward",
) -> dict[str, dict[str, Any]]:
    """Train CatBoost, LightGBM, Random Forest, and Stacked Ensemble and save comparison JSON."""
    results: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}
    for mtype in ("catboost", "lightgbm", "random_forest", "stacked"):
        res = train_model(
            sport,
            mtype,
            source,
            output_dir,
            n_splits=n_splits,
            seed=seed,
            feature_config=feature_config,
            cv_strategy=cv_strategy,
        )
        results[mtype] = res
        summary[mtype] = {
            "model_path": res["model_path"],
            "temperature": res["bundle"]["temperature"],
            "cv_metrics": res["cv_metrics"],
        }

    comp_path = Path(output_dir) / f"{sport.strip().lower()}_model_comparison.json"
    comp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results
