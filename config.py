import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "CreditWorthiness.csv")

MODEL_FOLDER = os.path.join(BASE_DIR, "model")

REPORT_FOLDER = os.path.join(BASE_DIR, "reports")

PLOT_FOLDER = os.path.join(REPORT_FOLDER, "plots")

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)