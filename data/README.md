# Data

The training dataset is generated locally with:

```bash
python -m src.churn_prediction.data --output data/customer_churn.csv --rows 3000
```

The generated CSV is ignored by Git because it can be recreated at any time.
