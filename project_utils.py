import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

"""TensorFlow/Keras imports with compatibility for Keras 3.

We prefer TensorFlow's bundled Keras when available (TF<=2.15 typically),
and fall back to standalone Keras (Keras 3) when TF's keras shim is missing
or not exposed (e.g., TF>=2.16 + Keras 3).
"""
try:
    import tensorflow as tf  # type: ignore
    from tensorflow import keras  # type: ignore
    from tensorflow.keras import layers  # type: ignore
except Exception:
    import tensorflow as tf  # type: ignore
    import keras  # type: ignore
    from keras import layers  # type: ignore


# ------------------------------
# Data loading and preprocessing
# ------------------------------
def load_dataset(csv_path: str = os.path.join("data", "heart.csv")) -> pd.DataFrame:
    """Load the UCI Heart Disease dataset from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.
    """
    df = pd.read_csv(csv_path)
    return df


def get_feature_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split into features X and target y."""
    X = df.drop(columns=["HeartDisease"])  # target column name per dataset
    y = df["HeartDisease"].astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Create a preprocessing pipeline for numeric and categorical features.

    Returns the ColumnTransformer and lists of feature names.
    """
    categorical_cols = [
        "Sex",
        "ChestPainType",
        "RestingECG",
        "ExerciseAngina",
        "ST_Slope",
    ]

    numeric_cols = [
        "Age",
        "RestingBP",
        "Cholesterol",
        "FastingBS",
        "MaxHR",
        "Oldpeak",
    ]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_cols, categorical_cols


def fit_transform(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    """Fit the preprocessor and transform X."""
    return preprocessor.fit_transform(X)


def transform(preprocessor: ColumnTransformer, X: pd.DataFrame) -> np.ndarray:
    """Transform X using an already-fitted preprocessor."""
    return preprocessor.transform(X)


def get_feature_names(preprocessor: ColumnTransformer, categorical_cols: List[str]) -> List[str]:
    """Recover output feature names after preprocessing (numeric + one-hot expanded)."""
    feature_names: List[str] = []

    # Numeric passthrough via scaler does not change names
    num_names = preprocessor.transformers_[0][2]
    feature_names.extend(list(num_names))

    # Categorical OneHotEncoder expands names
    ohe: OneHotEncoder = preprocessor.transformers_[1][1]
    cat_feature_names = []
    for col, cats in zip(categorical_cols, ohe.categories_):
        cat_feature_names.extend([f"{col}={c}" for c in cats])
    feature_names.extend(cat_feature_names)

    return feature_names


# ------------------------------
# Model
# ------------------------------
def build_dnn_model(input_dim: int) -> keras.Model:
    """Build a simple but strong DNN for tabular data."""
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    outputs = layers.Dense(1, activation="sigmoid", name="probability")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="heart_dnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ------------------------------
# Training and evaluation
# ------------------------------
def train_model(
    csv_path: str = os.path.join("data", "heart.csv"),
    model_dir: str = "models",
    outputs_dir: str = "outputs",
    test_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 32,
    epochs: int = 100,
) -> Dict[str, str]:
    """Train the DNN, evaluate, save artifacts and plots.

    Returns paths to saved artifacts.
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    df = load_dataset(csv_path)
    X, y = get_feature_target(df)

    preprocessor, num_cols, cat_cols = build_preprocessor(X)
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = fit_transform(preprocessor, X_train_df)
    X_test = transform(preprocessor, X_test_df)

    feature_names = get_feature_names(preprocessor, cat_cols)
    input_dim = X_train.shape[1]
    model = build_dnn_model(input_dim)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, "heart_dnn.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluation
    y_proba = model.predict(X_test).ravel()
    y_pred = (y_proba >= 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred)
    try:
        roc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc = float("nan")

    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Save evaluation outputs
    eval_txt = os.path.join(outputs_dir, "evaluation.txt")
    with open(eval_txt, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"ROC-AUC: {roc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm))

    # Training plots
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.legend()
    plt.tight_layout()
    curves_path = os.path.join(outputs_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=150)
    plt.close()

    # Confusion matrix heatmap
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    cm_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Save artifacts: model (best already checkpointed), preprocessor, feature names
    preproc_path = os.path.join(model_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preproc_path)

    feat_path = os.path.join(model_dir, "feature_names.json")
    with open(feat_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f)

    meta_path = os.path.join(model_dir, "metrics.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc, "roc_auc": roc}, f)

    return {
        "model": os.path.join(model_dir, "heart_dnn.keras"),
        "preprocessor": preproc_path,
        "feature_names": feat_path,
        "evaluation": eval_txt,
        "curves": curves_path,
        "confusion_matrix": cm_path,
    }


# ------------------------------
# Explainability
# ------------------------------
def generate_shap(
    sample_size: int = 200,
    model_dir: str = "models",
    csv_path: str = os.path.join("data", "heart.csv"),
    outputs_dir: str = "outputs",
) -> Dict[str, str]:
    """Generate SHAP summary and force plot HTML.

    Returns paths to saved artifacts.
    """
    import shap
    import matplotlib.pyplot as plt

    os.makedirs(outputs_dir, exist_ok=True)

    model = keras.models.load_model(os.path.join(model_dir, "heart_dnn.keras"))
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))

    df = load_dataset(csv_path)
    X, y = get_feature_target(df)
    X_transformed = transform(preprocessor, X)

    # Background for explainer
    if sample_size > X_transformed.shape[0]:
        sample_size = X_transformed.shape[0]
    background = shap.sample(X_transformed, sample_size)

    explainer = shap.Explainer(model, background)
    shap_values = explainer(X_transformed)

    # Summary plot
    summary_path = os.path.join(outputs_dir, "shap_summary.png")
    plt.figure()
    shap.summary_plot(shap_values, X_transformed, show=False)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Force plot for a single instance
    force_idx = 0
    force = shap.force_plot(explainer.expected_value, shap_values.values[force_idx, :], X_transformed[force_idx, :])
    force_path = os.path.join(outputs_dir, "shap_force.html")
    shap.save_html(force_path, force)

    return {"shap_summary": summary_path, "shap_force_html": force_path}


def generate_lime(
    model_dir: str = "models",
    csv_path: str = os.path.join("data", "heart.csv"),
    outputs_dir: str = "outputs",
) -> str:
    """Generate a LIME explanation HTML for a single instance and save it."""
    from lime.lime_tabular import LimeTabularExplainer
    import matplotlib.pyplot as plt  # noqa: F401 (ensures backend availability in some envs)

    os.makedirs(outputs_dir, exist_ok=True)

    model = keras.models.load_model(os.path.join(model_dir, "heart_dnn.keras"))
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))

    df = load_dataset(csv_path)
    X, y = get_feature_target(df)

    # Build explainer on original features; provide training data in numpy after preprocessing
    X_proc = transform(preprocessor, X)
    feature_names = json.load(open(os.path.join(model_dir, "feature_names.json"), "r", encoding="utf-8"))

    explainer = LimeTabularExplainer(
        training_data=X_proc,
        feature_names=feature_names,
        class_names=["No Disease", "Disease"],
        mode="classification",
        discretize_continuous=True,
    )

    def predict_fn(x: np.ndarray) -> np.ndarray:
        proba = model.predict(x, verbose=0).ravel()
        # Return two-class probabilities for LIME
        proba2 = np.vstack([1 - proba, proba]).T
        return proba2

    instance_idx = 0
    exp = explainer.explain_instance(X_proc[instance_idx], predict_fn, num_features=10, top_labels=1)
    html_path = os.path.join(outputs_dir, "lime_explanation.html")
    exp.save_to_file(html_path)

    # Create simplified, easy-to-read outputs
    label = exp.top_labels[0] if getattr(exp, "top_labels", None) else 1
    pairs = exp.as_list(label=label)
    simple = [{"feature": k, "weight": float(v)} for k, v in pairs]

    # Save JSON
    json_path = os.path.join(outputs_dir, "lime_top_features.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(simple, f, indent=2)

    # Save a bar chart
    import matplotlib.pyplot as plt
    import seaborn as sns
    names = [s["feature"] for s in simple][::-1]
    vals = [s["weight"] for s in simple][::-1]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
    plt.figure(figsize=(8, 4.5))
    plt.barh(range(len(vals)), vals, color=colors)
    plt.yticks(range(len(vals)), names)
    plt.xlabel("Contribution to predicted class")
    plt.title("LIME Top Feature Contributions")
    plt.tight_layout()
    bar_path = os.path.join(outputs_dir, "lime_bar.png")
    plt.savefig(bar_path, dpi=150)
    plt.close()

    return html_path


# ------------------------------
# Streamlit helpers
# ------------------------------
def load_artifacts(model_dir: str = "models"):
    model = keras.models.load_model(os.path.join(model_dir, "heart_dnn.keras"))
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    with open(os.path.join(model_dir, "feature_names.json"), "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    return model, preprocessor, feature_names


def predict_from_dataframe(model: keras.Model, preprocessor: ColumnTransformer, df_input: pd.DataFrame) -> np.ndarray:
    Xp = transform(preprocessor, df_input)
    proba = model.predict(Xp, verbose=0).ravel()
    return proba


# ------------------------------
# Model comparison (scikit-learn baselines)
# ------------------------------
def compare_models(
    csv_path: str = os.path.join("data", "heart.csv"),
    outputs_dir: str = "outputs",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, float]:
    """Train a few baseline models and plot their test accuracy as a bar chart.

    Returns a mapping of model name to accuracy. Chart saved to outputs/model_comparison.png.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = load_dataset(csv_path)
    X, y = get_feature_target(df)
    preprocessor, _, cat_cols = build_preprocessor(X)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train = fit_transform(preprocessor, X_train_df)
    X_test = transform(preprocessor, X_test_df)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=200, n_jobs=None),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=random_state),
        "SVC (RBF)": SVC(kernel="rbf", probability=True, random_state=random_state),
    }

    results: Dict[str, float] = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = float(acc)

    # DNN on the same split
    dnn = build_dnn_model(input_dim=X_train.shape[1])
    dnn_callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ]
    dnn.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=60,
        batch_size=32,
        callbacks=dnn_callbacks,
        verbose=0,
    )
    dnn_preds = (dnn.predict(X_test, verbose=0).ravel() >= 0.5).astype(int)
    results["DNN"] = float(accuracy_score(y_test, dnn_preds))

    # Plot
    names = list(results.keys())
    accs = [results[n] for n in names]
    plt.figure(figsize=(6, 4))
    sns.barplot(x=names, y=accs, palette="Blues_d")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Model Comparison (Test Accuracy)")
    plt.xticks(rotation=20, ha="right")
    out_path = os.path.join(outputs_dir, "model_comparison.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    # Save raw results
    with open(os.path.join(outputs_dir, "model_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


