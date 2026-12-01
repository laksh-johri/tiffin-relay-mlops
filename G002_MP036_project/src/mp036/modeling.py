"""Feature preprocessing and regression model helpers."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

from .data import FEATURES, NUMERIC

CATEGORICAL = ["transport", "route_zone"]


def make_model(kind: str = "random_forest", *, n_estimators: int = 300, max_depth: int | None = None, min_samples_leaf: int = 2, random_state: int = 42) -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])
    if kind == "extra_trees":
        regressor = ExtraTreesRegressor(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1)
    elif kind == "gradient_boosting":
        regressor = GradientBoostingRegressor(n_estimators=min(n_estimators, 250), max_depth=max_depth or 3, min_samples_leaf=min_samples_leaf, random_state=random_state)
    else:
        regressor = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1)
    return Pipeline([("preprocess", prep), ("regressor", regressor)])
