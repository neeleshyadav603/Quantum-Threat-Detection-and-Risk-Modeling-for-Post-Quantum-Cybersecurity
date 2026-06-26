from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # Compatibility for older sklearn versions.
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass
class PreprocessingConfig:
    select_k_features: int = 120
    use_smote: bool = True
    random_state: int = 42


class ResearchPreprocessor:
    """
    End-to-end feature pipeline:
    - imputes missing values
    - one-hot encodes categorical attributes
    - normalizes numeric attributes
    - performs mutual-information feature selection
    - optionally applies SMOTE for class balancing
    """

    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.preprocessor: ColumnTransformer | None = None
        self.selector: SelectKBest | None = None
        self.feature_names_: list[str] = []
        self.selected_feature_names_: list[str] = []
        self.smote_available = False
        self.smote_used = False

    @staticmethod
    def _infer_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
        categorical_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        numeric_cols = [c for c in df.columns if c not in categorical_cols]
        return numeric_cols, categorical_cols

    def fit_transform_train(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        numeric_cols, categorical_cols = self._infer_feature_columns(x_train)
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", _make_one_hot_encoder()),
            ]
        )
        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, numeric_cols),
                ("cat", categorical_pipeline, categorical_cols),
            ],
            remainder="drop",
        )

        x_processed = self.preprocessor.fit_transform(x_train)
        self.feature_names_ = self.preprocessor.get_feature_names_out().tolist()

        k = min(self.config.select_k_features, x_processed.shape[1])
        self.selector = SelectKBest(score_func=mutual_info_classif, k=k)
        x_selected = self.selector.fit_transform(x_processed, y_train)
        support_mask = self.selector.get_support()
        self.selected_feature_names_ = np.array(self.feature_names_)[support_mask].tolist()

        if not self.config.use_smote:
            return x_selected, y_train.to_numpy()

        try:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=self.config.random_state)
            x_balanced, y_balanced = smote.fit_resample(x_selected, y_train)
            self.smote_available = True
            self.smote_used = True
            return x_balanced, y_balanced
        except Exception as ex:  # pragma: no cover - fallback branch by environment.
            warnings.warn(
                f"SMOTE not applied ({type(ex).__name__}: {ex}). "
                "Continuing without synthetic balancing.",
                RuntimeWarning,
            )
            return x_selected, y_train.to_numpy()

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is None or self.selector is None:
            raise RuntimeError("Preprocessor is not fitted yet. Call fit_transform_train first.")
        x_processed = self.preprocessor.transform(x)
        return self.selector.transform(x_processed)
