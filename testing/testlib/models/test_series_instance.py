import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

import dtreeviz

FEATURES = ["f0", "f1", "f2"]


def _features(columns):
    rng = np.random.RandomState(0)
    return pd.DataFrame(rng.uniform(size=(60, 3)), columns=columns)


def _viz_model(X):
    y = 10 * X.iloc[:, 0] + 5 * X.iloc[:, 1] + X.iloc[:, 2]
    tree_model = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X.to_numpy(), y)
    return dtreeviz.model(tree_model, X_train=X, y_train=y, feature_names=FEATURES, target_name="y")


# [1, 2, 0] holds every valid position, so a lookup by label silently reads another feature.
@pytest.fixture(params=[["a", "b", "c"], [1, 2, 3], [1, 2, 0]], ids=str)
def X(request):
    return _features(request.param)


def test_prediction_for_series(X):
    viz_model = _viz_model(X)
    shadow_tree = viz_model.shadow_tree
    expected = shadow_tree.tree_model.predict(X.to_numpy())
    for i in range(len(X)):
        assert shadow_tree.predict(X.iloc[i]) == pytest.approx(expected[i])
        path = [node.id for node in shadow_tree.predict_path(X.iloc[i])]
        assert path == [node.id for node in shadow_tree.predict_path(X.iloc[i].to_numpy())]


def test_explain_prediction_path_for_series(X):
    viz_model = _viz_model(X)
    for i in range(10):
        assert viz_model.explain_prediction_path(X.iloc[i]) == \
               viz_model.explain_prediction_path(X.iloc[i].to_numpy())


@pytest.mark.parametrize("max_X_features_LR", [10, 2])
def test_view_for_series(X, max_X_features_LR):
    viz_model = _viz_model(X)
    kwargs = dict(fancy=False, orientation="LR", max_X_features_LR=max_X_features_LR)
    assert viz_model.view(x=X.iloc[0], **kwargs).dot == viz_model.view(x=X.iloc[0].to_numpy(), **kwargs).dot
