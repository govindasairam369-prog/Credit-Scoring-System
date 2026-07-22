import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------
# Project Paths
# ----------------------------------

DATASET_PATH = "dataset/CreditWorthiness.csv"
OUTPUT_FOLDER = "reports/plots"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ----------------------------------
# Load Dataset
# ----------------------------------

df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("Dataset Loaded Successfully")
print("=" * 60)

print(df.head())

print("\nShape:", df.shape)

# ----------------------------------
# Target Distribution
# ----------------------------------

plt.figure(figsize=(6,5))

sns.countplot(data=df, x="creditScore")

plt.title("Credit Score Distribution")

plt.tight_layout()

plt.savefig(f"{OUTPUT_FOLDER}/credit_score_distribution.png")

plt.close()

# ----------------------------------
# Age Distribution
# ----------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["age"], bins=20, kde=True)

plt.title("Age Distribution")

plt.tight_layout()

plt.savefig(f"{OUTPUT_FOLDER}/age_distribution.png")

plt.close()

# ----------------------------------
# Credit Amount Distribution
# ----------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["Camt"], bins=20, kde=True)

plt.title("Credit Amount Distribution")

plt.tight_layout()

plt.savefig(f"{OUTPUT_FOLDER}/credit_amount_distribution.png")

plt.close()

# ----------------------------------
# Credit Duration
# ----------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["Cdur"], bins=20, kde=True)

plt.title("Credit Duration")

plt.tight_layout()

plt.savefig(f"{OUTPUT_FOLDER}/credit_duration_distribution.png")

plt.close()

print("\nBasic graphs generated successfully.")