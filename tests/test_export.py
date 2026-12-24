import json

import numpy as np
import torch
from conftest import synthetic_ecg

from ecgmi.config import PROD_EXPERIMENT
from ecgmi.deploy.predict import MIDetector
from ecgmi.models import build_model


def test_e00_export_matches_its_training_pipeline(e00_onnx):
    model = build_model("Inception").eval()
    model.load_state_dict(
        torch.load(PROD_EXPERIMENT / "checkpoints" / "Inception.pt", map_location="cpu", weights_only=True)
    )
    rng = np.random.default_rng(1)
    raw = np.stack([synthetic_ecg(k, rng) + 0.3 for k in ("MI", "NORM", "STTC")]).astype(np.float32)
    # E00's z-score, written out independently of Normalize.
    z = (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + 1e-8)
    cal = json.loads(MIDetector(e00_onnx)._session.get_modelmeta().custom_metadata_map["calibration"])
    with torch.no_grad():
        logit = model(torch.from_numpy(z.transpose(0, 2, 1)))[:, 0]
        want = torch.sigmoid(logit * cal["scale"][0] + cal["bias"][0]).numpy()
    np.testing.assert_allclose(MIDetector(e00_onnx).probabilities(raw.transpose(0, 2, 1)), want, atol=1e-5)


def test_e00_val_predictions_reproduce_from_the_checkpoint_head():
    """The saved head turns saved val embeddings into the saved val probabilities."""
    import pandas as pd

    model = build_model("Inception").eval()
    model.load_state_dict(
        torch.load(PROD_EXPERIMENT / "checkpoints" / "Inception.pt", map_location="cpu", weights_only=True)
    )
    emb = torch.from_numpy(np.load(PROD_EXPERIMENT / "embeddings" / "inception_val.npy"))
    with torch.no_grad():
        p = torch.sigmoid(model.head(emb))[:, 0].numpy()
    saved = pd.read_csv(PROD_EXPERIMENT / "predictions" / "val_predictions.csv")["p_Inception"].to_numpy()
    np.testing.assert_allclose(p, saved, atol=1e-6)


def test_amplitude_reaches_the_model_only_without_zscore():
    from ecgmi.deploy.export import Deployable

    model = build_model("SimpleCNN").eval()
    x = torch.from_numpy(np.stack([synthetic_ecg("MI", np.random.default_rng(7)).T]).astype(np.float32))
    for zscore in (True, False):
        net = Deployable(model, zscore, np.ones(1), np.zeros(1)).eval()
        with torch.no_grad():
            changed = (net(x * 3) - net(x)).abs().max().item()
        assert (changed > 1e-4) == (not zscore)
