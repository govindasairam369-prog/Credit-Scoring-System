import os

import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

os.makedirs("reports/plots", exist_ok=True)


def save_confusion_matrix(model, X_test, y_test):

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.title("Confusion Matrix")

    plt.savefig(
        "reports/plots/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def save_roc_curve(model, X_test, y_test):

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.title("ROC Curve")

    plt.savefig(
        "reports/plots/roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()