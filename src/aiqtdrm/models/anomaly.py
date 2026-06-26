from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler


def train_isolation_forest(x_train_normal: np.ndarray, random_state: int = 42) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination=0.10,
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(x_train_normal)
    return model


def train_lof(x_train_normal: np.ndarray) -> LocalOutlierFactor:
    # novelty=True allows scoring unseen samples.
    model = LocalOutlierFactor(n_neighbors=35, contamination=0.10, novelty=True)
    model.fit(x_train_normal)
    return model


def raw_anomaly_score(model, x: np.ndarray) -> np.ndarray:
    """
    Produces raw anomaly scores where higher means more suspicious.
    """
    if hasattr(model, "decision_function"):
        return np.asarray(-model.decision_function(x)).ravel()
    elif hasattr(model, "score_samples"):
        return np.asarray(-model.score_samples(x)).ravel()
    else:
        raise ValueError("Model does not expose decision_function or score_samples.")


def _scale_scores(raw: np.ndarray, reference_scores: np.ndarray | None = None) -> np.ndarray:
    reference = np.asarray(reference_scores if reference_scores is not None else raw).reshape(-1, 1)
    scaler = MinMaxScaler()
    scaler.fit(reference)
    scaled = scaler.transform(np.asarray(raw).reshape(-1, 1)).ravel()
    return np.clip(scaled, 0.0, 1.0)


def normalized_anomaly_score(
    model,
    x: np.ndarray,
    reference_scores: np.ndarray | None = None,
) -> np.ndarray:
    """
    Produces anomaly scores in [0, 1], where higher means more suspicious.

    If reference_scores are supplied, scaling is fitted on that reference
    distribution so train, test, and live scores remain comparable.
    """
    raw = raw_anomaly_score(model, x)
    return _scale_scores(raw, reference_scores=reference_scores)


class SklearnAutoencoder:
    """
    Feed-forward autoencoder-style anomaly model based on MLPRegressor.

    The model learns to reconstruct normal traffic vectors. Reconstruction
    error is later used as the anomaly score.
    """

    def __init__(
        self,
        latent_dim: int = 16,
        max_iter: int = 35,
        random_state: int = 42,
    ):
        self.latent_dim = latent_dim
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = MLPRegressor(
            hidden_layer_sizes=(64, latent_dim, 64),
            activation="relu",
            solver="adam",
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=max_iter,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=random_state,
        )

    def fit(self, x: np.ndarray) -> "SklearnAutoencoder":
        self.model.fit(x, x)
        return self

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        return self.model.predict(x)


def maybe_train_autoencoder(
    x_train_normal: np.ndarray,
    latent_dim: int = 16,
    epochs: int = 12,
    batch_size: int = 512,
):
    """
    Optional deep anomaly model.

    TensorFlow/Keras is used when available. Otherwise, a scikit-learn
    autoencoder-style MLPRegressor fallback is trained so autoencoder
    evaluation remains available in lightweight environments.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import Dense, Input

        n_features = x_train_normal.shape[1]
        model = Sequential(
            [
                Input(shape=(n_features,)),
                Dense(128, activation="relu"),
                Dense(latent_dim, activation="relu"),
                Dense(128, activation="relu"),
                Dense(n_features, activation="linear"),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(
            x_train_normal,
            x_train_normal,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=0,
        )
        return model
    except Exception:
        max_rows = min(len(x_train_normal), 30000)
        x_fit = x_train_normal[:max_rows]
        model = SklearnAutoencoder(
            latent_dim=latent_dim,
            max_iter=max(20, epochs * 3),
            random_state=42,
        )
        return model.fit(x_fit)


def autoencoder_reconstruction_error(autoencoder_model, x: np.ndarray) -> np.ndarray:
    if autoencoder_model is None:
        raise ValueError("autoencoder_model is None.")
    x_hat = autoencoder_model.predict(x, verbose=0)
    return np.mean((x - x_hat) ** 2, axis=1)


def autoencoder_anomaly_score(
    autoencoder_model,
    x: np.ndarray,
    reference_errors: np.ndarray | None = None,
) -> np.ndarray:
    mse = autoencoder_reconstruction_error(autoencoder_model, x)
    return _scale_scores(mse, reference_scores=reference_errors)
