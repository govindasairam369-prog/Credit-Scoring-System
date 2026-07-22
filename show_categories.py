import pandas as pd

df = pd.read_csv("dataset/CreditWorthiness.csv")

categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    if column != "creditScore":
        print(f"\n{column}")
        print(sorted(df[column].unique()))