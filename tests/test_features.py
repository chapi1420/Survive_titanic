import numpy as np
import pandas as pd
import pytest

from titanic.features import OUTPUT_COLUMNS, TitanicFeatures, extract_deck, extract_title


def passengers(**overrides):
    base = {
        "pclass": [1, 3, 3, 2],
        "name": ["Allen, Miss. Elisabeth", "Smith, Mr. John", "Smith, Master. Tom", "Brown, Dr. Ann"],
        "sex": ["female", "male", "male", "female"],
        "age": [29.0, 40.0, np.nan, 50.0],
        "sibsp": [0, 1, 1, 0],
        "parch": [0, 1, 1, 0],
        "ticket": ["A1", "B2", "B2", "C3"],
        "fare": [200.0, 30.0, 30.0, 13.0],
        "cabin": ["B5", np.nan, np.nan, "T"],
        "embarked": ["S", "S", "S", "C"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


@pytest.mark.parametrize(
    "name, title",
    [
        ("Allen, Miss. Elisabeth Walton", "Miss"),
        ("Futrelle, Mrs. Jacques Heath", "Mrs"),
        ("Aubart, Mme. Leontine", "Mrs"),
        ("Sagesser, Mlle. Emma", "Miss"),
        ("Palsson, Master. Gosta", "Master"),
        ("Rothes, the Countess. of (Lucy)", "Rare"),
        ("Byles, Rev. Thomas", "Rare"),
    ],
)
def test_extract_title(name, title):
    assert extract_title(pd.Series([name])).iloc[0] == title


def test_extract_deck():
    decks = extract_deck(pd.Series(["C85", None, "T", "B57 B59"]))
    assert decks.tolist() == ["C", "U", "U", "B"]


def test_output_columns_and_no_missing_values():
    X = passengers()
    out = TitanicFeatures().fit_transform(X)
    assert list(out.columns) == OUTPUT_COLUMNS
    assert out[["age", "family_size", "ticket_group_size", "fare_per_person"]].notna().all().all()


def test_family_and_ticket_features():
    out = TitanicFeatures().fit_transform(passengers())
    assert out["family_size"].tolist() == [1, 3, 3, 1]
    assert out["is_alone"].tolist() == [1, 0, 0, 1]
    assert out["ticket_group_size"].tolist() == [1, 2, 2, 1]
    assert out["fare_per_person"].tolist() == [200.0, 15.0, 15.0, 13.0]


def test_missing_age_uses_title_median_from_training_data():
    train = passengers(name=["A, Master. X", "B, Master. Y", "C, Mr. Z", "D, Mrs. W"], age=[4.0, 6.0, 40.0, 50.0])
    features = TitanicFeatures().fit(train)
    test = passengers(name=["E, Master. New"] * 4, age=[np.nan] * 4)
    assert features.transform(test)["age"].tolist() == [5.0] * 4


def test_ticket_counts_come_only_from_training_data():
    features = TitanicFeatures().fit(passengers())
    unseen = passengers(ticket=["NEW1", "NEW1", "NEW2", "B2"])
    assert features.transform(unseen)["ticket_group_size"].tolist() == [1, 1, 1, 2]
