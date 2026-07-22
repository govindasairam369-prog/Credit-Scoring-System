import json


def save_metrics(results_df, best_model_name):

    metrics = {
        "best_model": best_model_name,
        "results": results_df.to_dict(orient="records")
    }

    with open("model/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\nMetrics saved successfully!")