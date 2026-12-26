from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.base import clone
from ml.supervised_ml.model_factory import classification_models, regression_models

def _clean_frame(df):
    df = df.copy()
    # Keep feature values as strings only for non-numeric columns.
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].where(df[col].notna(), "")
    return df

def _detect_task(y):
    if not pd.api.types.is_numeric_dtype(y):
        return "classification"
    unique = y.nunique(dropna=True)
    # Numeric low-cardinality targets are likely classification, but user can override.
    if unique <= 15:
        return "classification"
    return "regression"

def _build_preprocessor(X, text_columns, ordinal_columns, ordinal_orders,
                        categorical_encoding, text_vectorizer):
    text_columns = list(dict.fromkeys(text_columns))
    ordinal_columns = list(dict.fromkeys(ordinal_columns))
    missing = (set(text_columns) | set(ordinal_columns)) - set(X.columns)
    if missing:
        raise ValueError(f"Unknown selected feature columns: {sorted(missing)}")
    if set(text_columns) & set(ordinal_columns):
        raise ValueError("A column cannot be both text and ordinal.")

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns
                        if c not in numeric_cols and c not in text_columns]
    categorical_cols = [c for c in categorical_cols if c not in ordinal_columns]

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols))

    if categorical_cols:
        if categorical_encoding == "onehot":
            cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        else:
            cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", cat_encoder)
        ]), categorical_cols))

    if ordinal_columns:
        categories = []
        for col in ordinal_columns:
            order = ordinal_orders.get(col)
            if not order:
                raise ValueError(f"Please provide an explicit category order for ordinal column '{col}'.")
            categories.append([str(v) for v in order])
        transformers.append(("ordinal", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(
                categories=categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ]), ordinal_columns))

    vectorizer_cls = TfidfVectorizer if text_vectorizer == "tfidf" else CountVectorizer
    for index, col in enumerate(text_columns):
        # ColumnTransformer passes a scalar-selected column as a 1-D sequence.
        # _clean_frame already replaces missing object values with empty strings.
        # Keep the text column 1-D for CountVectorizer / TfidfVectorizer.
        transformers.append((f"text_{index}", vectorizer_cls(
            max_features=3000, ngram_range=(1, 2)
        ), col))

    if not transformers:
        raise ValueError("No usable feature columns remain after preprocessing selection.")
    return ColumnTransformer(transformers=transformers, remainder="drop")

def train_dataset(csv_path, dataset_id, target, task, text_columns, ordinal_columns,
                  ordinal_orders, categorical_encoding, text_vectorizer, artifact_dir):
    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' does not exist.")
    df = df.dropna(subset=[target]).copy()
    if len(df) < 10:
        raise ValueError("At least 10 rows with a non-empty target are required.")
    if df[target].nunique() < 2:
        raise ValueError("Target must contain at least two distinct values.")

    y_raw = df[target]
    X = _clean_frame(df.drop(columns=[target]))
    if not len(X.columns):
        raise ValueError("No feature columns found.")
    actual_task = _detect_task(y_raw) if task == "auto" else task
    if actual_task not in ("classification", "regression"):
        raise ValueError("Task must be auto, classification, or regression.")

    label_encoder = None
    if actual_task == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if len(y) < 10:
            raise ValueError("Regression target must contain at least 10 numeric rows.")

    stratify = y if actual_task == "classification" and pd.Series(y).value_counts().min() >= 2 else None
    test_size = 0.2 if len(X) >= 10 else 0.25
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    preprocessor = _build_preprocessor(
        X_train, text_columns, ordinal_columns, ordinal_orders,
        categorical_encoding, text_vectorizer
    )
    models = classification_models() if actual_task == "classification" else regression_models()
    scoring = "f1_weighted" if actual_task == "classification" else "r2"
    rows, errors, fitted = [], [], []
    cv = min(5, int(pd.Series(y_train).value_counts().min())) if actual_task == "classification" else min(5, len(y_train))
    cv = max(2, cv)

    for name, estimator in models.items():
        pipe = Pipeline([("preprocessor", clone(preprocessor)), ("model", estimator)])
        try:
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            if actual_task == "classification":
                metrics = {
                    "accuracy": float(accuracy_score(y_test, pred)),
                    "precision_weighted": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
                    "recall_weighted": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
                    "f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
                }
                primary = metrics["f1_weighted"]
            else:
                metrics = {
                    "mae": float(mean_absolute_error(y_test, pred)),
                    "mse": float(mean_squared_error(y_test, pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                    "r2": float(r2_score(y_test, pred)),
                }
                primary = metrics["r2"]
            try:
                cv_score = float(np.mean(cross_val_score(
                    Pipeline([("preprocessor", clone(preprocessor)), ("model", clone(estimator))]),
                    X_train, y_train, cv=cv, scoring=scoring
                )))
            except Exception as exc:
                cv_score = None
                errors.append({"model": name, "stage": "cross_validation", "error": str(exc)})
            rows.append({"model": name, **metrics, "cv_score": cv_score})
            fitted.append((name, primary, pipe))
        except Exception as exc:
            errors.append({"model": name, "stage": "training", "error": str(exc)})

    if not fitted:
        raise ValueError("All models failed. Check data types, target values and selected encoders.")
    best_name, best_score, best_model = max(fitted, key=lambda item: item[1])
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "dataset_id": dataset_id, "task": actual_task, "target": target,
        "model_name": best_name, "model": best_model,
        "feature_names": X.columns.tolist(), "label_encoder": label_encoder,
        "text_columns": text_columns, "ordinal_columns": ordinal_columns,
        "categorical_encoding": categorical_encoding, "text_vectorizer": text_vectorizer,
        "classes": label_encoder.classes_.tolist() if label_encoder else None,
    }
    import joblib
    joblib.dump(bundle, artifact_dir / f"{dataset_id}_bundle.joblib")
    rows.sort(key=lambda r: r["f1_weighted"] if actual_task == "classification" else r["r2"], reverse=True)
    evaluation = {
        "dataset_id": dataset_id, "task": actual_task, "target": target,
        "best_model": best_name, "selection_metric": "test_f1_weighted" if actual_task == "classification" else "test_r2",
        "results": rows, "errors": errors,
        "feature_columns": X.columns.tolist(),
        "encoding": {"categorical": categorical_encoding, "text": text_vectorizer,
                     "text_columns": text_columns, "ordinal_columns": ordinal_columns}
    }
    (artifact_dir / f"{dataset_id}_evaluation.json").write_text(json.dumps(evaluation, indent=2))
    return evaluation

def predict_record(bundle, features):
    expected = bundle["feature_names"]
    missing = [c for c in expected if c not in features]
    if missing:
        raise ValueError(f"Missing required feature values: {missing}")
    X = pd.DataFrame([{c: features[c] for c in expected}], columns=expected)
    pred = bundle["model"].predict(X)[0]
    if bundle["task"] == "classification":
        label = bundle["label_encoder"].inverse_transform([int(pred)])[0]
        result = {"prediction": str(label)}
        model = bundle["model"].named_steps["model"]
        if hasattr(model, "predict_proba"):
            probs = bundle["model"].predict_proba(X)[0]
            result["probabilities"] = {
                str(bundle["label_encoder"].inverse_transform([int(cls)])[0]): float(prob)
                for cls, prob in zip(model.classes_, probs)
            }
        return result
    return {"prediction": float(pred)}
