import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt

DATA_PATH = Path("DataCoSupplyChainDataset.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "Late_delivery_risk"
FEATURES = [
    "Days for shipment (scheduled)",
    "Shipping Mode",
    "Market",
    "Order Region",
    "Customer Segment",
    "Department Name",
    "Category Name",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "Sales",
    "Order Item Profit Ratio",
    "Type",
]

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset file not found. Put DataCoSupplyChainDataset.csv "
        "in the same folder as train_model.py."
    )

df = pd.read_csv(DATA_PATH, encoding="latin1", low_memory=False)
df.columns = df.columns.str.strip()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"These expected columns are missing: {missing}")

df = df[FEATURES + [TARGET]].copy()
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)
df = df[df[TARGET].isin([0, 1])].drop_duplicates()

X = df[FEATURES]
y = df[TARGET]

categorical = X.select_dtypes(include=["object"]).columns.tolist()
numerical = [c for c in FEATURES if c not in categorical]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numerical),
    ("cat", categorical_pipe, categorical),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

candidates = {
    "Logistic Regression": LogisticRegression(
        max_iter=1200, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=180, max_depth=18, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=180, max_depth=18, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    ),
}

results = []
fitted = {}

for name, estimator in candidates.items():
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", estimator),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    score = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
    }
    results.append(score)
    fitted[name] = pipe
    print(f"\n{name}")
    print(classification_report(y_test, pred, zero_division=0))

results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["model"]
best_model = fitted[best_name]
joblib.dump(best_model, MODEL_DIR / "shipment_delay_model.joblib")

# Store feature defaults and dropdown choices for the Streamlit app.
form_config = {"features": FEATURES, "categorical": {}, "numeric_defaults": {}}
for col in categorical:
    values = X[col].dropna().astype(str).value_counts().head(100).index.tolist()
    form_config["categorical"][col] = values
for col in numerical:
    form_config["numeric_defaults"][col] = float(pd.to_numeric(X[col], errors="coerce").median())

with open(MODEL_DIR / "form_config.json", "w", encoding="utf-8") as f:
    json.dump(form_config, f, indent=2)

results_df.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

# Save confusion matrix for the selected model.
best_pred = best_model.predict(X_test)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, best_pred, display_labels=["On Time", "Delayed"], ax=ax
)
ax.set_title(f"Confusion Matrix - {best_name}")
fig.tight_layout()
fig.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

print(f"\nBest model: {best_name}")
print("Saved model and app configuration in the models/ folder.")
print("Note: model metrics are estimates on a random hold-out test set.")
