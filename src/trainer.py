from sklearn.model_selection import train_test_split


def split_data(df):

    X = df.drop("creditScore", axis=1)

    y = df["creditScore"]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )