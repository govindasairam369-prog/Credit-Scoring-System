import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def evaluate_models(models, X_train, X_test, y_train, y_test):

    results = []

    best_model = None

    best_accuracy = 0

    best_name = ""

    for name, pipeline in models.items():

        print(f"\nTraining {name}...")

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            pos_label="good"
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label="good"
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label="good"
        )

        if hasattr(pipeline, "predict_proba"):

            probabilities = pipeline.predict_proba(X_test)[:, 1]

            roc_auc = roc_auc_score(
                (y_test == "good"),
                probabilities
            )

        else:

            roc_auc = 0

        results.append({

            "Model": name,

            "Accuracy": round(accuracy,4),

            "Precision": round(precision,4),

            "Recall": round(recall,4),

            "F1 Score": round(f1,4),

            "ROC AUC": round(roc_auc,4)

        })

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_model = pipeline

            best_name = name

    results_df = pd.DataFrame(results)

    joblib.dump(best_model, "model/pipeline.pkl")

    return results_df, best_name