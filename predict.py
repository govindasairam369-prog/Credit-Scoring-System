import joblib

pipeline = joblib.load("model/pipeline.pkl")


def predict_credit(data):

    prediction = pipeline.predict(data)[0]

    probability = pipeline.predict_proba(data).max()

    return prediction, probability