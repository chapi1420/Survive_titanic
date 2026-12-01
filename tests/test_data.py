from titanic.data import FEATURE_COLUMNS, LEAKY_COLUMNS, load_raw


def test_raw_file_has_every_passenger():
    assert len(load_raw()) == 1309


def test_leaky_columns_are_removed(dataset):
    X, _ = dataset
    for column in LEAKY_COLUMNS:
        assert column not in X.columns
    assert list(X.columns) == FEATURE_COLUMNS


def test_target_is_binary(dataset):
    _, y = dataset
    assert set(y.unique()) == {0, 1}


def test_split_is_stratified_and_disjoint(train_test):
    X_train, X_test, y_train, y_test = train_test
    assert len(X_train) + len(X_test) == 1309
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
