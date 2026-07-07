from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .features import ID_COLUMN, MODEL_FEATURES


def predict(model_path: Path, input_path: Path) -> pd.DataFrame:
    model = joblib.load(model_path)
    customers = pd.read_csv(input_path)

    probabilities = model.predict_proba(customers[MODEL_FEATURES])[:, 1]
    predictions = ["churn" if probability >= 0.5 else "stay" for probability in probabilities]

    result = pd.DataFrame(
        {
            ID_COLUMN: customers[ID_COLUMN],
            "churn_probability": probabilities.round(3),
            "prediction": predictions,
        }
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict churn for new customers.")
    parser.add_argument("--model", type=Path, default=Path("models/churn_model.joblib"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict(model_path=args.model, input_path=args.input)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Saved predictions to {args.output}")
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
