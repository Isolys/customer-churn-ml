from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_customer_churn_data(rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic customer churn dataset."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{idx:05d}" for idx in range(1, rows + 1)]
    age = rng.integers(18, 75, size=rows)
    gender = rng.choice(["female", "male"], size=rows)
    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=rows,
        p=[0.55, 0.28, 0.17],
    )
    tenure_months = rng.integers(1, 73, size=rows)
    monthly_charges = np.round(rng.normal(68, 23, size=rows).clip(20, 130), 2)
    total_charges = np.round(monthly_charges * tenure_months, 2)
    support_tickets = rng.poisson(1.4, size=rows).clip(0, 8)
    last_login_days = rng.integers(0, 45, size=rows)
    uses_mobile_app = rng.binomial(1, 0.68, size=rows)
    auto_payment = rng.binomial(1, 0.58, size=rows)

    contract_risk = np.select(
        [
            contract_type == "month-to-month",
            contract_type == "one-year",
            contract_type == "two-year",
        ],
        [1.0, -0.35, -0.85],
    )

    churn_score = (
        -2.0
        + contract_risk
        + 0.028 * (monthly_charges - 65)
        - 0.025 * tenure_months
        + 0.24 * support_tickets
        + 0.035 * last_login_days
        - 0.55 * uses_mobile_app
        - 0.42 * auto_payment
        + rng.normal(0, 0.6, size=rows)
    )
    churn_probability = 1 / (1 + np.exp(-churn_score))
    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "age": age,
            "gender": gender,
            "contract_type": contract_type,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "last_login_days": last_login_days,
            "uses_mobile_app": uses_mobile_app,
            "auto_payment": auto_payment,
            "churn": churn,
        }
    )


def save_dataset(output: Path, rows: int, seed: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_customer_churn_data(rows=rows, seed=seed)
    dataset.to_csv(output, index=False)
    churn_rate = dataset["churn"].mean()
    print(f"Saved {len(dataset)} rows to {output}")
    print(f"Churn rate: {churn_rate:.1%}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic customer churn data.")
    parser.add_argument("--output", type=Path, default=Path("data/customer_churn.csv"))
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_dataset(output=args.output, rows=args.rows, seed=args.seed)


if __name__ == "__main__":
    main()
