import joblib
import pytest
from fastapi.testclient import TestClient

from titanic.api import app
from titanic.model import candidate_models


@pytest.fixture(scope="module")
def client(train_test, tmp_path_factory):
    # Save a freshly trained model to a temporary file so the tests don't depend on models/
    X_train, _, y_train, _ = train_test
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(candidate_models()["Logistic Regression"].fit(X_train, y_train), path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TITANIC_MODEL_PATH", str(path))
        with TestClient(app) as test_client:
            yield test_client


ROSE = {"pclass": 1, "sex": "female", "age": 17, "parch": 1, "fare": 100.0, "embarked": "S",
        "name": "DeWitt Bukater, Miss. Rose", "cabin": "B52"}
JACK = {"pclass": 3, "sex": "male", "age": 20, "fare": 7.0, "embarked": "S", "name": "Dawson, Mr. Jack"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_first_class_girl_more_likely_to_survive_than_third_class_man(client):
    rose = client.post("/predict", json=ROSE).json()
    jack = client.post("/predict", json=JACK).json()
    assert rose["survived"] is True
    assert jack["survived"] is False
    assert rose["survival_probability"] > jack["survival_probability"]


def test_minimal_input_works(client):
    response = client.post("/predict", json={"pclass": 2, "sex": "female"})
    assert response.status_code == 200
    assert 0 <= response.json()["survival_probability"] <= 1


def test_batch(client):
    response = client.post("/predict/batch", json=[ROSE, JACK])
    assert response.status_code == 200
    assert len(response.json()) == 2


@pytest.mark.parametrize("bad", [{"pclass": 4, "sex": "female"}, {"pclass": 1, "sex": "unknown"}, {"pclass": 1}])
def test_invalid_input_is_rejected(client, bad):
    assert client.post("/predict", json=bad).status_code == 422
