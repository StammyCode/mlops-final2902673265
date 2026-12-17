from sklearn.metrics import f1_score

from train import load_data, split_data, train_model


def test_data_shape():
    X, y = load_data()
    assert X.shape == (10000, 5)


def test_no_missing_values():
    X, y = load_data()
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_predictions_valid():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(preds).issubset({0, 1})


def test_f1_at_least_070():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    assert f1_score(y_test, preds) >= 0.70
