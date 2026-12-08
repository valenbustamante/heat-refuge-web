"""Prediction code for the Heat Refuge Project web app (inference only, no training).

Two pathways, each with its own hard-label model (one class):

* photo         any photo → frozen ResNet50 → Distilled ResNet50
* measurements  12 visual fractions → Balanced random forest
                For an uploaded photo, UperNet-ConvNeXt segmentation measures the
                12 fractions first (photo → Segmenter → measurements pathway).

The soft label (estimated share of five raters choosing each class) always comes
from one separately trained model, Soft visual Ridge on the 12 measurements, so
the same photo gets the same split in both pathways.

The models in models/ were trained with the heat-refuge-model repository
(heat_refuge/train_*.py). This file mirrors its encoder, its segmentation
(heat_refuge/measure.py) and its prediction code.

    python inference.py              self-check of the measurement logic (no weights needed)
    python inference.py photo.jpg    measure a photo and run the forest on it
"""
import math
import sys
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


# ---------------------------------------------------------------- segmentation → 12 measurements
# Port of heat_refuge/measure.py (model repo); keep the two identical, the forest was trained on these values.
SEG_MODEL = 'openmmlab/upernet-convnext-small'
# 576 px instead of the default 512: the stride-32 feature map (18x18) must divide by the
# pyramid pool sizes (1, 2, 3, 6). Changing it changes the measurements.
SEG_SIZE = 576
# frac_<group> -> ADE20K classes whose pixel shares are summed.
GROUPS = {
    'tree': ['tree', 'palm'],
    'vegetation': ['grass', 'plant', 'flower', 'field'],
    'open_sky': ['sky'],
    'street': ['road'],
    'sidewalk': ['sidewalk', 'path'],
    'building': ['building', 'house', 'skyscraper', 'wall'],
    'vehicle': ['car', 'bus', 'truck', 'van', 'minibike', 'bicycle'],
    'urban_furniture': ['bench', 'chair', 'seat', 'table', 'streetlight', 'ashcan', 'booth'],
    'shade_structure': ['awning', 'canopy', 'tent'],
    'water': ['water', 'fountain', 'swimming pool', 'river', 'lake', 'sea'],
}
GROUND = ['road', 'sidewalk', 'path', 'earth', 'floor']


def pixel_stats(rgb, mask, sky_ids, ground_ids):
    """rgb: HxWx3 floats in [0, 1] aligned with the class mask. Returns (sky_blue, ground_shadow),
    each NaN when its region covers too little of the image to measure."""
    sky, ground = np.isin(mask, sky_ids), np.isin(mask, ground_ids)
    sky_blue = float((rgb[sky, 2] - rgb[sky, 0]).mean()) if sky.mean() >= .02 else math.nan
    # Shadowed ground is much darker than sunlit ground of the same material.
    lum = rgb[ground].max(axis=1)
    ground_shadow = float((lum < .5 * np.percentile(lum, 90)).mean()) if ground.mean() >= .03 else math.nan
    return sky_blue, ground_shadow


def measurements(class_frac, sky_blue, ground_shadow):
    """class_frac: {ADE20K class: pixel share}. Returns the 12 values, rounded as in the dataset."""
    row = {f'frac_{g}': round(sum(class_frac.get(c, 0.0) for c in classes), 4) for g, classes in GROUPS.items()}
    row['sky_blue'], row['ground_shadow'] = round(sky_blue, 3), round(ground_shadow, 3)
    return {name: row[name] for name in VISUAL_FEATURES}


class Segmenter:
    """UperNet-ConvNeXt trained on ADE20K (MIT licence), on CPU. Peaks at ~3.3 GiB RAM per photo."""

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.processor = AutoImageProcessor.from_pretrained(SEG_MODEL, size={'height': SEG_SIZE, 'width': SEG_SIZE})
        self.model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).eval()
        self.names = [self.model.config.id2label[i].strip() for i in range(self.model.config.num_labels)]
        self.sky_ids = [self.names.index('sky')]
        self.ground_ids = [self.names.index(c) for c in GROUND]

    @torch.inference_mode()
    def measure(self, image):
        """One PIL image → dict of the 12 values (sky_blue / ground_shadow may be NaN)."""
        image = ImageOps.exif_transpose(image).convert('RGB')
        mask = self.model(**self.processor(images=[image], return_tensors='pt')).logits.argmax(1)[0]
        counts = torch.bincount(mask.flatten(), minlength=len(self.names)) / mask.numel()
        rgb = np.asarray(image.resize((SEG_SIZE, SEG_SIZE)), dtype=np.float32) / 255
        return measurements(dict(zip(self.names, counts.tolist())),
                            *pixel_stats(rgb, mask.numpy(), self.sky_ids, self.ground_ids))


# ---------------------------------------------------------------- predictor
class HeatRefugePredictor:
    def __init__(self, models_dir=MODELS):
        # joblib files are pickles: only load artifacts from a source you trust.
        self.forest = joblib.load(models_dir / 'balanced_rf.joblib')
        self.soft_visual = joblib.load(models_dir / 'soft_visual.joblib')
        self.distilled = joblib.load(models_dir / 'resnet_distilled.joblib')
        self._encoder = None
        self._segmenter = None

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = Encoder()
        return self._encoder

    @property
    def segmenter(self):
        if self._segmenter is None:
            self._segmenter = Segmenter()
        return self._segmenter

    def split(self, values):
        """Dict of the 12 visual fractions → Soft visual Ridge distribution, shared by both pathways."""
        frame = pd.DataFrame([values]).reindex(columns=VISUAL_FEATURES).astype(float)
        return _normalise(self.soft_visual['pipeline'].predict(frame[self.soft_visual['features']]))[0]

    def from_photo(self, image):
        """One PIL image → Distilled ResNet50 label (raw ridge scores) + the shared soft visual split,
        computed from the photo's measured fractions."""
        blocks = self.encoder.encode(image)
        head = self.distilled
        sim = (_stack_views(blocks, head['views']) @ head['ref'].T).clip(-1, 1)
        k = sim if head['kernel'] == 'cosine' else np.exp(-3 * (1 - sim))
        raw = (k @ head['coef'] + head['intercept'])[0]
        values = self.segmenter.measure(image)
        return {'measurements': {k: None if math.isnan(v) else v for k, v in values.items()},
                **_result(LABELS[int(raw.argmax())], self.split(values), 'raw_scores', raw)}

    def from_measurements(self, values):
        """Dict of the 12 visual fractions (missing ones are imputed) → forest label + soft visual distribution."""
        frame = pd.DataFrame([values]).reindex(columns=VISUAL_FEATURES).astype(float)
        proba = self.forest.predict_proba(frame)[0]
        return _result(LABELS[int(proba.argmax())], self.split(values), 'class_scores', proba)

    def measure_photo(self, image):
        """One PIL image → its 12 measurements (NaN as None) + forest label + soft visual distribution."""
        values = self.segmenter.measure(image)
        return {'measurements': {k: None if math.isnan(v) else v for k, v in values.items()},
                **self.from_measurements(values)}


def _self_check():
    """Blue sky over a grey road whose bottom 2 of 5 rows are in shadow (from the model repo's check_measure)."""
    mask = np.zeros((10, 10), int)
    mask[5:] = 1
    rgb = np.zeros((10, 10, 3), np.float32)
    rgb[:5] = [.3, .5, .9]
    rgb[5:] = .6
    rgb[8:] = .2
    sky_blue, ground_shadow = pixel_stats(rgb, mask, [0], [1])
    assert sky_blue > .5 and abs(ground_shadow - .4) < 1e-6, (sky_blue, ground_shadow)
    assert math.isnan(pixel_stats(rgb, np.ones((10, 10), int), [0], [1])[0])  # no sky visible
    row = measurements({'tree': .2, 'palm': .05, 'road': .3, 'car': .05}, sky_blue, ground_shadow)
    assert list(row) == VISUAL_FEATURES and row['frac_tree'] == .25 and row['frac_water'] == 0, row
    print('ok')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        import json
        with Image.open(sys.argv[1]) as photo:
            print(json.dumps(HeatRefugePredictor().measure_photo(photo), indent=1))
    else:
        _self_check()
