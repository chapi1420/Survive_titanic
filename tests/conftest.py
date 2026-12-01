import pytest

from titanic.data import load_dataset, split


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def train_test(dataset):
    return split(*dataset)
