from src.churn_prediction.features import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


def test_model_features_are_unique() -> None:
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))


def test_feature_groups_match_model_features() -> None:
    assert set(MODEL_FEATURES) == set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
