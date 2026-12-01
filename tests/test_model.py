import numpy as np

from titanic.evaluate import holdout_metrics
from titanic.model import GenderBaseline, candidate_models


def test_gender_baseline_predicts_women_survive(dataset):
    X, _ = dataset
    pred = GenderBaseline().fit(X).predict(X)
    assert (pred == (X["sex"] == "female")).all()


def test_every_candidate_trains_and_gives_probabilities(train_test):
    X_train, X_test, y_train, _ = train_test
    for model in candidate_models().values():
        proba = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        assert proba.shape == (len(X_test),)
        assert np.all((proba >= 0) & (proba <= 1))


def test_models_beat_the_gender_baseline(train_test):
    X_train, X_test, y_train, y_test = train_test
    models = candidate_models()
    baseline_auc = holdout_metrics(models.pop("Gender baseline").fit(X_train, y_train), X_test, y_test)["roc_auc"]
    for model in models.values():
        auc = holdout_metrics(model.fit(X_train, y_train), X_test, y_test)["roc_auc"]
        assert auc > baseline_auc + 0.05
