import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import dtreeviz

NUMERIC = pd.DataFrame({"f0": [10, 2, 5, 7, 1, 8], "f1": [1, 1, 4, 3, 2, 4]})


@pytest.mark.parametrize("X", [
    NUMERIC.astype({"f1": str}),
    NUMERIC.astype(object),
    NUMERIC.astype(str).to_numpy(dtype=object),
    NUMERIC.astype(str).to_numpy(dtype=str),
], ids=["string column", "object columns", "object array", "string array"])
@pytest.mark.parametrize("fancy", [True, False])
@pytest.mark.parametrize("tree,y", [
    (DecisionTreeClassifier(random_state=0), np.array([0, 0, 1, 1, 0, 1])),
    (DecisionTreeRegressor(random_state=0, max_depth=2), np.array([0.5, 1, 4, 3, 2, 5])),
], ids=["classifier", "regressor"])
def test_view_matches_numeric_features(X, fancy, tree, y):
    tree.fit(X, y)

    viz_model = dtreeviz.model(tree, X_train=X, y_train=y, feature_names=["f0", "f1"], target_name="y")
    expected = dtreeviz.model(tree, X_train=NUMERIC, y_train=y, feature_names=["f0", "f1"], target_name="y")

    np.testing.assert_array_equal(viz_model.shadow_tree.X_train, expected.shadow_tree.X_train)
    heights = viz_model.shadow_tree.get_split_node_heights(viz_model.shadow_tree.X_train, y, nbins=10)
    assert heights == expected.shadow_tree.get_split_node_heights(expected.shadow_tree.X_train, y, nbins=10)
    viz_model.view(fancy=fancy)
