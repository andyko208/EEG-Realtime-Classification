"""Load classifiers with a known feature order and state mapping."""
import hashlib
import json
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np

from .filter import CLASS_NAMES
from ..dataset import sha256


def schema_hash(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


# Fingerprint of the ordered non-label header in minecraft-state-final.csv.
LEGACY_SCHEMA = "77f25ccead061d3cf4b1fee4fcec9b1a89483c42713f3ce8d249bd985145ed6f"
XGB_SHA256 = "d99d6a2ef1a80ab8623930b277e191f32771723d05e69177e0a6b2a6678d693f"
XGB_BYTES = 322120
LEGACY_MODELS = {
    "their-lstm_256_dense_16_100.h5": "6b87d5d2e915936983e2ed5b75826781090a68ca2174c2ad4170403a3de5eed4",
    "their-gru_dense_50.h5": "5f98ce77331a6fca2e5ac1451c6464aacc5e46e93875d8a89fc7c09eaceff615",
    "their-gru_1024_dense_256_200.h5": "f6ace9b90ce8a7a10bf8e592ccf077b1ea799c7a1073f7bd0369749e3c466179",
    "final-gru_1024_dense_256_200.h5": "5a76e1e78c6b250d6db3a712f6016d2545f64d2bed4f3e828013c7a997ff4f8a",
    "both-gru_1024_dense_64_200.h5": "6c9a8b4fb4aa45bf935e0bf051dba8f543dcc99e8d2d2ce4116f6c3ef22cc037",
    "minecraft-state-c-gru.h5": "5f642a9b0785ac639ad2d99f86314694c8b6322cc7b1ad351151a76580439238",
    "gru_dense_100.h5": "dd31fe6ba96fe15f07286725f8928ed8f771731bd8488d581a79f457b308975e",
}


class Classifier:
    def __init__(self, predict_probabilities, feature_schema, class_names):
        self.predict_probabilities = predict_probabilities
        self.feature_schema = feature_schema
        self.class_names = tuple(class_names)

    def predict(self, features, names):
        if features.ndim != 2 or features.shape[1] != len(names) or schema_hash(names) != self.feature_schema:
            raise ValueError("Feature columns differ from the model's ordered schema")
        if not np.isfinite(features).all():
            raise ValueError("Non-finite EEG features in model input")
        if len(features) == 0:
            return np.empty((0, len(self.class_names)), dtype=np.float32)
        probabilities = np.asarray(self.predict_probabilities(features))
        if (probabilities.shape != (len(features), len(self.class_names))
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Model did not return a probability distribution for each row")
        return probabilities


def _load_legacy_xgb(path):
    # Deserialize exactly the bytes whose fingerprint was checked.
    with path.open("rb") as stream:
        contents = stream.read(XGB_BYTES + 1)
    if hashlib.sha256(contents).hexdigest() != XGB_SHA256:
        raise ValueError("Only the original saved_models/xgb.joblib artifact is supported")
    import joblib

    model = joblib.load(BytesIO(contents))
    if model.get_booster().num_features() != 988 or not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError("XGBoost feature width or class order differs from the reference")
    return Classifier(model.predict_proba, LEGACY_SCHEMA, CLASS_NAMES[:3])


def load_model(path):
    """Load a repository classifier or a Keras model with a training sidecar."""
    path = Path(path)
    if path.suffix.lower() == ".joblib":
        return _load_legacy_xgb(path)
    if path.suffix.lower() not in {".h5", ".keras"}:
        raise ValueError(f"Unsupported model format: {path.suffix}")
    digest = sha256(path)
    if digest in LEGACY_MODELS.values():
        feature_schema, width, class_names = LEGACY_SCHEMA, 988, CLASS_NAMES[:3]
    else:
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            raise ValueError(f"Model requires a training manifest: {sidecar}")
        metadata = json.loads(sidecar.read_text())
        if metadata["model_sha256"] != digest:
            raise ValueError("Model file does not match its training manifest")
        names = metadata["feature_names"]
        class_names = tuple(metadata["class_names"])
        if class_names not in (CLASS_NAMES[:3], CLASS_NAMES):
            raise ValueError("Unrecognized class order in model manifest")
        feature_schema, width = schema_hash(names), len(names)

    import tensorflow as tf

    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape != (None, width) or model.output_shape != (None, len(class_names)):
        raise ValueError(f"Model shapes disagree with schema: {model.input_shape}, {model.output_shape}")
    return Classifier(partial(model.predict, verbose=0), feature_schema, class_names)
