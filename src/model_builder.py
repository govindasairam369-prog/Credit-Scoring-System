from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier


def build_models(df):

    X = df.drop("creditScore", axis=1)

    numerical = X.select_dtypes(include=["int64"]).columns

    categorical = X.select_dtypes(include=["object"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical
            )
        ]
    )

    models = {

        "Logistic Regression":

        Pipeline([

            ("preprocessor", preprocessor),

            ("classifier",
             LogisticRegression(
                 max_iter=5000,
                 random_state=42
             ))
        ]),

        "Decision Tree":

        Pipeline([

            ("preprocessor", preprocessor),

            ("classifier",
             DecisionTreeClassifier(
                 random_state=42
             ))
        ]),

        "Random Forest":

        Pipeline([

            ("preprocessor", preprocessor),

            ("classifier",
             RandomForestClassifier(
                 random_state=42
             ))
        ]),

        "Gradient Boosting":

        Pipeline([

            ("preprocessor", preprocessor),

            ("classifier",
             GradientBoostingClassifier(
                 random_state=42
             ))
        ])

    }

    return models