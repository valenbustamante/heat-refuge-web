"""Prediction code for the Heat Refuge Lab web app (inference only, no training).

Two pathways, each with a hard-label model (one class) and a separately trained
soft-label model (estimated share of five raters choosing each class):

* photo         any photo → frozen ResNet50 → Distilled ResNet50 + Soft spatial Ridge
* measurements  12 visual fractions → Balanced random forest + Soft visual Ridge

The models in models/ were trained with the heat-refuge-model repository
(heat_refuge/train_*.py). This file mirrors its encoder and prediction code.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.preprocessing import normalize
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms.functional import normalize as normalize_image, pil_to_tensor

MODELS = Path(__file__).resolve().parent / 'models'
LABELS = ('Poor/Limited', 'Moderate', 'Good/Excellent')
VISUAL_FEATURES = ['frac_tree', 'frac_vegetation', 'frac_open_sky', 'frac_street',
                   'frac_sidewalk', 'frac_building', 'frac_vehicle', 'frac_urban_furniture',
                   'frac_shade_structure', 'frac_water', 'sky_blue', 'ground_shadow']


# ---------------------------------------------------------------- frozen ResNet50 encoder
def _appearance(image):
    """Illumination and colour statistics for the top, middle and bottom thirds of the photo."""
    rgb = np.asarray(image.resize((96, 96), Image.Resampling.BILINEAR), dtype=float) / 255
    result = []
    for tile in np.split(rgb, 3, axis=0):
        r, g, b = tile.transpose(2, 0, 1)
        brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
        for signal, limits in ((brightness, (0, 1)), (g - (r + b) / 2, (-1, 1)),
                               (b - r, (-1, 1)), (tile.max(2) - tile.min(2), (0, 1))):
            result.extend(np.histogram(signal, bins=12, range=limits)[0] / signal.size)
            result.extend(np.quantile(signal, (0.1, 0.5, 0.9)))
    return result


class Encoder:
    """ImageNet ResNet50, never fine-tuned; features pooled in top / middle / bottom bands."""

    def __init__(self):
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval()

    @torch.inference_mode()
    def encode(self, image):
        image = ImageOps.exif_transpose(image).convert('RGB')
        appearance = np.asarray([_appearance(image)])
        # Pad instead of cropping so the foreground and the canopy both stay visible.
        image = ImageOps.pad(image, (320, 320), method=Image.Resampling.BICUBIC, color=(124, 116, 104))
        x = normalize_image(pil_to_tensor(image).float() / 255,
                            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))[None]
        m = self.model
        stage3 = m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))
        stage4 = m.layer4(stage3)
        return {
            'full': stage4.mean((2, 3)).numpy(),
            'layout': F.adaptive_avg_pool2d(stage4, (3, 1)).flatten(1).numpy(),
            'texture': F.adaptive_avg_pool2d(stage3, (3, 1)).flatten(1).numpy(),
            'appearance': appearance,
        }


def _stack_views(blocks, views):
    """L2-normalise each block, then concatenate with equal total weight per block."""
    return np.hstack([normalize(blocks[name].astype(float)) for name in views]) / np.sqrt(len(views))


def _normalise(pred):
    pred = np.clip(np.asarray(pred, dtype=float), 1e-8, None)
    return pred / pred.sum(axis=1, keepdims=True)


def _result(label, soft, scores_name, scores):
    soft = [float(v) for v in soft]
    return {
        'label': label,
        # Estimated share of five raters choosing each class (soft-label model).
        'soft_distribution': dict(zip(LABELS, (round(v, 4) for v in soft))),
        # Share of a five-person panel the soft model expects to agree with the predicted class.
        'expected_agreement': round(soft[LABELS.index(label)], 4),
        scores_name: dict(zip(LABELS, (round(float(v), 4) for v in scores))),
    }


# ---------------------------------------------------------------- predictor
class HeatRefugePredictor:
    def __init__(self, models_dir=MODELS):
        # joblib files are pickles: only load artifacts from a source you trust.
        self.forest = joblib.load(models_dir / 'balanced_rf.joblib')
        self.soft_visual = joblib.load(models_dir / 'soft_visual.joblib')
        self.distilled = joblib.load(models_dir / 'resnet_distilled.joblib')
        self.soft_spatial = joblib.load(models_dir / 'soft_spatial.joblib')
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = Encoder()
        return self._encoder

    def from_photo(self, image):
        """One PIL image → Distilled ResNet50 label (raw ridge scores) + soft spatial distribution."""
        blocks = self.encoder.encode(image)
        head = self.distilled
        sim = (_stack_views(blocks, head['views']) @ head['ref'].T).clip(-1, 1)
        k = sim if head['kernel'] == 'cosine' else np.exp(-3 * (1 - sim))
        raw = (k @ head['coef'] + head['intercept'])[0]
        soft_head = self.soft_spatial
        soft = _normalise(soft_head['ridge'].predict(
            soft_head['scaler'].transform(_stack_views(blocks, soft_head['views']))))[0]
        return _result(LABELS[int(raw.argmax())], soft, 'raw_scores', raw)

    def from_measurements(self, values):
        """Dict of the 12 visual fractions (missing ones are imputed) → forest label + soft visual distribution."""
        frame = pd.DataFrame([values]).reindex(columns=VISUAL_FEATURES).astype(float)
        proba = self.forest.predict_proba(frame)[0]
        soft = _normalise(self.soft_visual['pipeline'].predict(frame[self.soft_visual['features']]))[0]
        return _result(LABELS[int(proba.argmax())], soft, 'class_scores', proba)
