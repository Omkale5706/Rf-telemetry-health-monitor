from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GroupShuffleSplit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "RF_Telemetry_10000_Synthetic_ML_Dataset.xlsx"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "rf_telemetry_model.joblib"

TARGET = "Fault_Type"

# The model is deliberately restricted to these four R&S ZVH measurements.
FEATURE_COLUMNS = [
    "VSWR",
    "Return_Loss_dB",
    "Insertion_Loss_dB",
    "DTF_Peak_Distance_m",
]

# Never use labels, identifiers, timestamps, partition labels, or fault location
# as model inputs. The fixed FEATURE_COLUMNS allowlist is the definitive control.
IDENTIFIER_AND_TARGET_COLUMNS = [
    "Sample_ID",
    "Session_ID",
    "Timestamp",
    "Dataset_Split",
    "Fault_Type",
    "Fault_Location",
]
UNAVAILABLE_SPECTRUM_COLUMNS = [
    "Dominant_Frequency_MHz",
    "Bandwidth_MHz",
]


def load_data(path=DATA_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name="Dataset")
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Dataset must be an Excel (.xlsx/.xls) or CSV (.csv) file.")

    # Preserve compatibility with datasets that used the older column name.
    if "Cable_Loss_dB" in df.columns and "Insertion_Loss_dB" not in df.columns:
        df = df.rename(columns={"Cable_Loss_dB": "Insertion_Loss_dB"})

    required = [TARGET, *FEATURE_COLUMNS]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing)
            + ". Required model inputs are exactly: "
            + ", ".join(FEATURE_COLUMNS)
        )

    df[TARGET] = df[TARGET].astype("string").str.strip()
    df = df.dropna(subset=[TARGET]).copy()
    df = df[df[TARGET].ne("")].copy()

    # These four measurements are numerical inputs. Invalid strings become
    # missing values and are handled by the training pipeline's median imputer.
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.empty:
        raise ValueError("No usable dataset rows remain after removing missing fault labels.")

    if df[TARGET].nunique() < 2:
        raise ValueError("At least two different Fault_Type classes are required.")

    return df


def get_feature_columns(df=None):
    """Return the fixed four-feature allowlist; never infer features from all columns."""
    if df is not None:
        missing = [column for column in FEATURE_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError("Missing required features: " + ", ".join(missing))
    return FEATURE_COLUMNS.copy()


def split_data(df):
    # Prefer the dataset's preassigned session-based partitions.
    if "Dataset_Split" in df.columns:
        split = df["Dataset_Split"].astype("string").str.upper().str.strip()
        train = df.loc[split.eq("TRAIN")].copy()
        val = df.loc[split.eq("VALIDATION")].copy()
        test = df.loc[split.eq("TEST")].copy()
        if len(train) and len(val) and len(test):
            return train, val, test

    # Fallback: keep all rows from a session in the same partition.
    if "Session_ID" not in df.columns:
        raise ValueError(
            "Dataset_Split does not contain non-empty TRAIN, VALIDATION and TEST "
            "partitions, and Session_ID is unavailable for a leakage-safe split."
        )

    if df["Session_ID"].nunique() < 3:
        raise ValueError("At least three distinct Session_ID groups are required for train/validation/test splitting.")

    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, hold_idx = next(outer.split(df, groups=df["Session_ID"]))
    train = df.iloc[train_idx].copy()
    hold = df.iloc[hold_idx].copy()

    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=43)
    val_idx, test_idx = next(inner.split(hold, groups=hold["Session_ID"]))
    return train, hold.iloc[val_idx].copy(), hold.iloc[test_idx].copy()


def make_pipeline(X):
    numeric = X.columns.tolist()
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ]), numeric),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=22,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("model", model),
    ])


def train_model(data_path=DATA_PATH):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    train, val, test = split_data(df)
    feature_columns = get_feature_columns(df)

    X_train = train.loc[:, feature_columns]
    X_val = val.loc[:, feature_columns]
    X_test = test.loc[:, feature_columns]

    y_train = train[TARGET].astype(str)
    y_val = val[TARGET].astype(str)
    y_test = test[TARGET].astype(str)

    # Every fault class evaluated must be represented in the training partition.
    missing_train_classes = sorted(set(df[TARGET].astype(str)) - set(y_train.unique()))
    if missing_train_classes:
        raise ValueError(
            "The training partition does not contain these fault classes: "
            + ", ".join(missing_train_classes)
            + ". Review the session-based dataset split before training."
        )

    pipeline = make_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    classes = sorted(df[TARGET].astype(str).unique().tolist())

    def evaluate(X, y):
        predictions = pipeline.predict(X)
        return {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "report": classification_report(
                y,
                predictions,
                labels=classes,
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                y,
                predictions,
                labels=classes,
            ).tolist(),
        }

    val_metrics = evaluate(X_val, y_val)
    test_metrics = evaluate(X_test, y_test)

    feature_types = {column: "numeric" for column in feature_columns}

    # Feature importance is limited to the four original input measurements.
    try:
        importances = pipeline.named_steps["model"].feature_importances_
        top_features = sorted(
            [
                {"name": name, "importance": float(value)}
                for name, value in zip(feature_columns, importances)
            ],
            key=lambda item: item["importance"],
            reverse=True,
        )
    except Exception:
        top_features = []

    metrics = {
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "total_rows": int(len(df)),
        "class_count": int(len(classes)),
        "classes": classes,
        "feature_columns": feature_columns,
        "validation": val_metrics,
        "test": test_metrics,
        "note": (
            "Scores are on the supplied dataset. If the dataset is synthetic, "
            "these scores do not establish real-world accuracy."
        ),
    }

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    ).plot(
        ax=ax,
        xticks_rotation=45,
        colorbar=False,
        values_format="d",
    )
    ax.set_title("RF Telemetry Fault Classification — Test Set")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    pd.DataFrame(top_features).to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    artifact = {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "feature_types": feature_types,
        # Retained for compatibility with the existing Flask app.
        "excluded_input_columns": (
            IDENTIFIER_AND_TARGET_COLUMNS + UNAVAILABLE_SPECTRUM_COLUMNS
        ),
        "classes": classes,
        "metrics": metrics,
        "top_features": top_features,
    }

    joblib.dump(artifact, MODEL_PATH)

    print(f"Model saved: {MODEL_PATH}")
    print(f"Training features: {', '.join(feature_columns)}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")

    return artifact


if __name__ == "__main__":
    train_model()
