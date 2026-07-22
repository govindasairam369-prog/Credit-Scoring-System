import joblib
from src.utils import save_metrics
from src.data_loader import load_data
from src.trainer import split_data
from src.model_builder import build_models
from src.evaluator import evaluate_models
from src.model_tuning import tune_random_forest
from src.visualization import (
    save_confusion_matrix,
    save_roc_curve
)

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = load_data()

print(df.columns.tolist())
exit()

# -----------------------------
# Split Dataset
# -----------------------------

X_train, X_test, y_train, y_test = split_data(df)

# -----------------------------
# Build Models
# -----------------------------

models = build_models(df)

# -----------------------------
# Train & Evaluate
# -----------------------------

results, best_model = evaluate_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test
)

print("\n")

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results)

print("\n")

print("=" * 60)
print("BEST MODEL")
print("=" * 60)

print(best_model)
save_metrics(results, best_model)

# -----------------------------
# Hyperparameter Tuning
# -----------------------------

print("\n")

print("=" * 60)
print("HYPERPARAMETER TUNING")
print("=" * 60)

best_pipeline = models["Random Forest"]

best_pipeline, best_params, best_score = tune_random_forest(
    best_pipeline,
    X_train,
    y_train
)

print("\nBest Parameters")

print(best_params)

print("\nCross Validation Accuracy")

print(round(best_score, 4))

# -----------------------------
# Save Final Model
# -----------------------------

joblib.dump(best_pipeline, "model/pipeline.pkl")

print("\nPipeline Saved Successfully!")

# -----------------------------
# Generate Graphs
# -----------------------------

save_confusion_matrix(
    best_pipeline,
    X_test,
    y_test
)

save_roc_curve(
    best_pipeline,
    X_test,
    y_test
)

print("\nGraphs Saved Successfully!")

print("\n")

print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)