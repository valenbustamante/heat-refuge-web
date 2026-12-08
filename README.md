# Heat Refuge Project

**ARI 410/510 Machine Learning** · Suleman Saddet, David Vargas, Valentina Bustamante

**Live app:** <https://heat-refuge-lab-971780511727.us-central1.run.app>

Data, models and training code: [heat-refuge-model](https://github.com/valenbustamante/heat-refuge-model), with the
[dataset card](https://github.com/valenbustamante/heat-refuge-model/blob/main/DATASET_CARD.md), the
[model card](https://github.com/valenbustamante/heat-refuge-model/blob/main/MODEL_CARD.md) and
[every model we tried](https://github.com/valenbustamante/heat-refuge-model/blob/main/exploratory/README.md).

---

## Introduction

During heat waves, people look for places to cool down: a shaded plaza, a park
under trees, a covered bench. Heat Refuge Project asks how well a street-level photo
alone tells us whether a place *looks* like a good refuge from extreme heat.

We collected 451 photos of streets, plazas and parks in 33 cities. Five people
rated each one with the question *“Based only on what is visually observable,
how suitable does this place appear as a refuge from extreme heat?”* (Poor,
Limited, Moderate, Good, Excellent). People often disagree, so the system gives
two answers for every photo:

- **One class** (the *hard label*): Poor/Limited, Moderate or Good/Excellent.
- **The expected split of opinions** (the *soft label*): what share of five
  people would pick each class.

The website lets you rate a photo yourself and compare with the five raters,
try both models on our photos or on your own, and read the main results. It
estimates **perceived** suitability. It does not measure temperature or safety.

## Usage

### In the browser

Open the live app. It has three pages:

1. **The Study:** rate a photo, see what the five people said, and see how
   their ratings become the two training targets.
2. **Experiment:** pick one of 36 example photos or upload your own, choose
   *Measurements* or *Pixels*, and press **Run the models**. Both options give
   their own single class but the same expected split. For example photos,
   **Compare with what people said** shows the real ratings.
3. **Results:** agreement between raters, model scores and limitations.

### Run it yourself

With Python 3.11, from this folder:

```bash
pip install -r requirements.txt
uvicorn server:app --port 8000
```

Then open <http://localhost:8000>. The first photo prediction downloads the
ResNet50 weights (~100 MB) once, and the first upload (in either option)
downloads the UperNet-ConvNeXt segmentation weights (~330 MB) once.

With Docker:

```bash
docker build -t heat-refuge-lab .
docker run -p 8080:8080 heat-refuge-lab
```

Then open <http://localhost:8080>.

### Deploy (Google Cloud Run)

```bash
gcloud auth login
gcloud config set project <your-project-id>   # billing must be enabled
./deploy.sh
```

`deploy.sh` enables the needed APIs, prepares Artifact Registry and the build
permissions, deploys, and prints the live URL. Running it again ships a new
revision. Docker is not needed locally. Cloud Run builds the `Dockerfile`, which
bakes in the ResNet50 and segmentation weights. The service runs with 1 vCPU and
4 GiB of RAM, because segmenting one photo peaks at about 3.3 GiB; segmentations
run one at a time, and Cloud Run adds instances (up to 3) when more than 4
requests arrive at once. With `--min-instances 0`, nothing runs while nobody is
using the app. No API keys or secrets are needed.

The page, script, style and data files are sent with `Cache-Control: no-cache`,
so browsers pick up a new deployment on the next visit; photos are cached for a
day.

The live app runs in the Google Cloud project `website-heat` (region
`us-central1`) as the Cloud Run service `heat-refuge-lab`.

### API

| Endpoint | Input | Models |
| --- | --- | --- |
| `POST /api/predict` | multipart field `file`: a JPG, PNG or WebP photo (≤ 15 MB) | Distilled ResNet50 (class) + segmentation → Soft visual Ridge (split) |
| `POST /api/predict/measure` | same upload as `/api/predict` | UperNet-ConvNeXt segmentation → 12 visual fractions → Balanced random forest + Soft visual Ridge |
| `POST /api/predict/measurements` | JSON with any of the 12 visual fractions (0–1) | Balanced random forest + Soft visual Ridge |
| `GET /api/health` | — | — |

Interactive documentation is served at `/api/docs`.

```python
import requests

URL = 'http://localhost:8000'   # or the live app URL

with open('street.jpg', 'rb') as photo:
    print(requests.post(f'{URL}/api/predict', files={'file': photo}).json())

print(requests.post(f'{URL}/api/predict/measurements',
                    json={'frac_tree': 0.31, 'frac_open_sky': 0.05, 'frac_street': 0.03}).json())
```

Example response for a photo:

```json
{
  "pathway": "photo",
  "measurements": {"frac_tree": 0.1174, "frac_open_sky": 0.1797, "frac_building": 0.5504, "...": "12 values"},
  "label": "Poor/Limited",
  "soft_distribution": {"Poor/Limited": 0.6711, "Moderate": 0.2159, "Good/Excellent": 0.113},
  "expected_agreement": 0.6711,
  "raw_scores": {"Poor/Limited": 0.5304, "Moderate": 0.439, "Good/Excellent": 0.0306},
  "elapsed_ms": 14050
}
```

**How to read it.** `label` is the single class. `soft_distribution` is the
expected share of five raters per class. `expected_agreement` is that share for
the predicted class, and it is the confidence score: 0.8 means about four in
five people would agree with the label, and 0.3 means the photo is likely to
divide people. The example above is the porch photo on The Study page: both
outputs say Poor/Limited, but the real five raters split 2 · 2 · 1, a reminder
that the split is an estimate. `/api/predict` and `/api/predict/measure` return
the same `soft_distribution` for the same photo; only `label` can differ.
`raw_scores` (photo) and `class_scores` (measurements) are the class model's
own per-class scores, and `measurements` are the 12 fractions measured from
the photo.

Bad input gets a clear message and an HTTP error code, never a crash. This
covers no file, an empty file, a file that isn't an image, an unsupported
format, a file over 15 MB, a tiny image, unknown measurement names, and values
outside 0–1.

### Example inputs

The Experiment page includes 36 example photos with the five real ratings,
among them:

- **Lakeside park:** all five raters say Good/Excellent, and so do both models.
- **Heritage Square porch:** a 2 · 2 · 1 split. The hard label comes from the
  tie rule; the forest says Moderate and the image model Poor/Limited.
- **Street with parked cars:** a split between Poor/Limited and Good/Excellent
  that the tie rule resolves to Moderate.

The Results page shows four test photos the models never trained on: a clear
case, a tie, a rare Good/Excellent scene that both models miss, and a boundary
case.

### Speed

Every uploaded photo is measured by the segmentation network, because both
pathways use the measured fractions for the split. On a laptop CPU that takes
about 3.5 s per photo, plus about 1.5 s to load the segmentation model on the
first request. Measurement requests run one at a time to stay within memory.
Predictions from the 12 values alone (`/api/predict/measurements`) take about
35–70 ms.

Measured on the deployed app (Cloud Run, 1 vCPU, 4 GiB): about 13–14 s per
uploaded photo in either pathway, and about 45 s for the first upload after the
app has been idle (start-up plus loading both networks). Example photos on the
Experiment page are precomputed and show instantly.

## Documentation

### How a request becomes an answer

```mermaid
flowchart LR
    A[Photo upload] --> B[Rotate, pad to 320x320]
    B --> C[Frozen ResNet50<br/>layout, texture, colour features]
    C --> D[Distilled ResNet50 head]
    A --> S[UperNet-ConvNeXt<br/>segmentation, 576x576]
    S --> M
    M[12 visual fractions] --> F[Balanced random forest]
    M --> G[Soft visual Ridge]
    D --> H[One class]
    F --> H
    G --> I[Expected split of opinions]
```

- **Pixels pathway** (works for any photo). The photo goes through
  torchvision's ImageNet ResNet50, which is never retrained. Its features are
  pooled by top, middle and bottom bands, plus colour summaries. A distilled
  kernel ridge head picks one class. During training it learned from the hard
  labels, the vote shares and the random forest's predictions. The split of
  opinions comes from the same Soft visual Ridge as the Measurements pathway,
  so the photo is also segmented (see below).
- **Measurements pathway** (any photo, or values you supply). Twelve
  fractions describe how much of the image is tree canopy, vegetation, sky,
  street, sidewalk, buildings, vehicles, street furniture, shade structures and
  water, plus blue-sky and ground-shadow scores. They are saved for dataset
  photos; for an uploaded photo, UperNet-ConvNeXt (ADE20K, MIT licence) labels
  every pixel and each fraction is the share of a group of its classes
  (`heat_refuge/measure.py` in the model repository, mirrored in
  `inference.py`). `sky_blue` and `ground_shadow` are null when too little sky
  or ground is visible; the forest fills them with the training median. A
  class-balanced random forest (300 trees) picks one class, and a ridge
  regression (Soft visual Ridge) estimates the split. On the 86 test photos that can still be
  downloaded, re-measured features give accuracy 0.756 and macro-F1 0.589,
  against 0.744 and 0.583 with the saved ones.
- **One split model.** Only the single class depends on the pathway. The
  expected split always comes from Soft visual Ridge, the soft model with the
  lowest test divergence (table below), so the same photo shows the same split
  in both pathways. It is trained separately from the class models and is not
  their confidence, so the class and the split can point to different classes.
  Soft spatial Ridge (ResNet50 features) is kept in `models/` for reference
  but is not used by the app.
- **Example photos:** their predictions and ratings are precomputed in
  `static/data/site.json` by `heat_refuge/export_web.py` (model repository) with
  the same saved models. The page shows the saved Soft visual Ridge split in
  both options. Uploads and API calls run live.
- **Frameworks:** FastAPI + Uvicorn (server), PyTorch / torchvision (ResNet50),
  Hugging Face Transformers (segmentation),
  scikit-learn (forest, ridge models), plain HTML/CSS/JavaScript (interface).

### Test results (91 photos)

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Always “Poor/Limited” (baseline) | 0.681 | 0.270 |
| Balanced random forest | **0.747** | **0.573** |
| Distilled ResNet50 | **0.747** | 0.515 |

| Soft-label model | Jensen–Shannon divergence ↓ |
| --- | ---: |
| Same average split for every photo (baseline) | 0.149 |
| Soft visual Ridge | **0.114** |
| Soft spatial Ridge (not used by the app) | 0.127 |

### Choosing the approach

| Candidate | Test macro-F1 | Test accuracy | Time per prediction (CPU) | Size | Input |
| --- | ---: | ---: | --- | ---: | --- |
| **Balanced random forest** (Mohammad Hassan) | **0.573** | **0.747** | ~35 ms | 2.3 MB | 12 measurements |
| **Distilled ResNet50** | 0.515 | **0.747** | ~100 ms + model load | 16 MB + ResNet50 | any photo |
| Logistic regression on pixels | 0.529 | 0.615 | ~10 ms | < 1 MB | any photo |
| MLP on colour histograms | 0.369 | 0.670 | ~5 ms | < 1 MB | any photo |
| LLM pilot (ChatGPT) | — | 0.538 (13 photos) | seconds | paid API | any photo |

The balanced random forest, which won the class competition (private
macro-F1 0.671), has the best macro-F1 and is tiny, free and fast on a CPU.
Because it needs the 12 measurements, the system adds the distilled ResNet50
head so anyone can try their own photo. That head learned from the forest, needs
only the pixels, matches the forest's accuracy and runs on a free CPU instance.
The full leaderboard and comparison are in the
[model card](https://github.com/valenbustamante/heat-refuge-model/blob/main/MODEL_CARD.md).

### Files

```
server.py         FastAPI app: static site + /api endpoints, input validation, caching
inference.py      ResNet50 encoder, segmentation (12 measurements) and the
                  prediction code for both pathways
models/           the trained models (from heat-refuge-model); soft_spatial.joblib
                  is kept for reference and not loaded
static/           the website: index.html, assets/app.js, assets/site.css,
                  data/site.json (example data), photos/ (resized example photos)
Dockerfile        container for Cloud Run or any Docker host
deploy.sh         one-command deploy to Google Cloud Run
requirements.txt  pinned Python packages
```

## Contributions

- **Our team** (Suleman Saddet, David Vargas, Valentina Bustamante): task
  definition, photo selection, annotation set-up in Label Studio and
  collection of 2,255 ratings, agreement analysis and ground-truth rule, the
  Kaggle competition, the image models (ResNet50 features, distilled head, soft
  heads), the evaluation, this web app and the documentation.
- **Mohammad Hassan** (classmate): the balanced random forest approach (his
  Phase 2b competition entry), used as the measurements model and as the
  teacher for the distilled ResNet50 head.
- **Annotators:** everyone who rated photos in Label Studio.
- **Existing tools:** torchvision's pretrained ResNet50, UperNet-ConvNeXt
  (ADE20K, via Hugging Face Transformers), scikit-learn, PyTorch, FastAPI,
  Google Cloud Run; photos from Wikimedia Commons, KartaView and Panoramax contributors
  (credited per photo in the app footer).
- Parts of the code and documentation were written with the help of AI coding
  assistants and reviewed by the team.

## Limitations

- **It judges appearance, not heat.** The answers describe how a place looks to
  people. They say nothing about temperature, heat exposure, thermal comfort or
  safety. Do not use the app for heat-safety or emergency decisions.
- **Contested scenes are the hardest.** Test photos the forest gets wrong have a
  mean rating disagreement (entropy) of 0.72, against 0.43 for those it gets
  right. Of the 17 test photos both models miss, 13 are Moderate. On scenes like
  these, the five raters split too, so check the expected split, not only the
  class.
- **Favourable places are under-predicted.** The most common error is calling a
  Moderate place Poor/Limited (14 of 23 forest errors). Only 29 of 451 photos
  are Good/Excellent, so the models find 2 (forest) and 1 (distilled) of the 6
  in the test split.
- **Photos like the dataset work best.** Daytime, outdoor, street-level photos
  of streets, plazas and parks. Indoor, aerial, night-time or heavily edited
  photos are outside what the models learned, and the app cannot tell when a
  photo is out of scope.
- **Uploads have no human reference.** Nobody has rated your photo, so the
  output is the models' estimate only.
- **Uploads are measured automatically, not by hand.** Dataset photos use their
  saved 12 fractions; uploads are measured by the segmentation network, whose
  values can differ a little from the saved ones (test accuracy 0.756 vs 0.744,
  see above). Segmentation errors carry
  into both the forest's class and the split.
- **Uploads are slow on the live app.** Every upload is segmented, which takes
  about 13–14 s on its single CPU, and about 45 s after the app has been idle.

## Licences

Code and models: MIT (see [LICENSE](LICENSE)). Ratings and labels: CC BY 4.0.
Each photo keeps its own licence and attribution, listed in the app footer
(*Photo credits*) and in `static/data/site.json`.
