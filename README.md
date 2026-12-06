# KisanSathi AI 🌾 — Crop-Leaf Disease Diagnosis with Urdu Voice Advice

**AI2002 Artificial Intelligence · Semester Project · Path A (Software-based ML + Streamlit)**

A farmer takes a photo of a crop leaf. A convolutional neural network that **we trained and evaluated
ourselves** identifies the disease among 38 crop-disease/healthy classes. The app then speaks the
diagnosis, urgency and treatment in **Urdu** (or English). If the photo is not a leaf or the model is
not confident enough, the app says so instead of guessing.

---

## 1. Problem and users
Smallholder farmers lose yield to diseases such as late blight, early blight and leaf-curl virus because
the diseases are recognised late or misdiagnosed. Existing tools answer in English text with technical
names, which excludes farmers who mainly understand spoken Urdu.

* **Users:** smallholder farmers, agriculture extension workers, agri-input dealers.
* **Input:** one RGB photo of a leaf (camera or upload).
* **Output:** disease class + confidence, top-3 alternatives, severity, treatment and prevention steps,
  Urdu/English voice advisory, Grad-CAM heat-map. *Not a leaf* and *uncertain* are explicit outcomes.

## 2. ML approach
Supervised transfer learning: an ImageNet-pretrained CNN is fine-tuned on labelled leaf photos.

| Stage | Details (deployed model E7) |
|---|---|
| Model | **ConvNeXt-Tiny** (timm `convnext_tiny.fb_in22k_ft_in1k`, pretrained on ImageNet-21k), new 39-way head (38 PlantVillage classes + `Not_a_leaf`), 288 px input |
| Training | AdamW + OneCycle LR, label smoothing 0.1, mixed precision; stage A (10 epochs, 50 % field photos per batch) then a field-focused stage B (3 epochs, 70 % field, lr/5); best epoch chosen on 0.35·lab + 0.65·field validation accuracy |
| Field recipe | PlantVillage leaves are **cut out and pasted onto real field backgrounds** (from PlantDoc training photos), photos are degraded like phone pictures (JPEG, low resolution, blur), field crops are sampled class-balanced |
| Validation | PlantDoc training photos split 85/15 **per photo**, so validation leaves never share a photo with training leaves |
| Rejection | `Not_a_leaf` class (Imagenette photos) + confidence threshold (70 %) chosen on field validation data |
| Test-time | average of 4 views: centre crop, its mirror image, whole image, its mirror image |
| Explainability | Grad-CAM on the last convolutional stage |

### Experiments (same label space, same test sets)
| ID | Model |
|---|---|
| E1 | Classical baseline: HSV colour histograms + colour moments + gradient-orientation histograms → Random Forest |
| E2 | EfficientNet-B0, frozen backbone, only the head trained |
| E3 | EfficientNet-B0, full fine-tuning + strong augmentation |
| E4 | E3 + fine-tuning with real field leaves (PlantDoc train split) |
| E5 | E4 + test-time augmentation (flip averaging) |
| **E7** | **ConvNeXt-Tiny + field recipe** (`ml/train_v2.py`), test-time views chosen on validation (**deployed**) |

E6 (EfficientNet-B0 with the same field recipe) and E8 (E6 + E7 ensemble) are supported by `ml/evaluate_v2.py`;
they are added to the results when the E6 training run is available.

## 3. Datasets
| Dataset | Use | Link |
|---|---|---|
| PlantVillage (54,305 images, 38 classes, 14 crops) | train / validation / **lab test** | https://huggingface.co/datasets/BrandonFors/Plant-Diseases-PlantVillage-Dataset · paper https://arxiv.org/abs/1511.08060 |
| PlantDoc (2,578 real field photos with leaf boxes) | leaves cropped → field fine-tuning + **field test** | https://huggingface.co/datasets/agyaatcoder/PlantDoc · paper https://doi.org/10.1145/3371158.3371196 |
| Imagenette (everyday objects) | `Not_a_leaf` class | https://huggingface.co/datasets/johnowhitaker/imagenette2-320 |

Splits: PlantVillage train → 90 % train / 10 % validation (stratified, seed 42); PlantDoc train → 85 % / 15 %
per photo (E7); the official PlantVillage test split and the PlantDoc test split are used **only** for the final evaluation.

## 4. Results
Deployed model: **E7** (ConvNeXt-Tiny + field recipe, 4-view test-time augmentation), trained on a Kaggle T4 GPU in
50 min. E1–E5 (EfficientNet-B0, `ml/train.py`) took 35.4 min for the whole pipeline.

| Experiment | Test set | n | Accuracy | Precision | Recall | F1 (macro) | Top-3 |
|---|---|---|---|---|---|---|---|
| E1 RF baseline | Lab | 11649 | 0.9096 | 0.8863 | 0.8965 | 0.8872 | 0.9791 |
| E1 RF baseline | Field | 435 | 0.0161 | 0.0451 | 0.0249 | 0.0267 | 0.1103 |
| E2 frozen CNN | Lab | 11649 | 0.9680 | 0.9647 | 0.9491 | 0.9555 | 0.9972 |
| E2 frozen CNN | Field | 435 | 0.2207 | 0.2409 | 0.2496 | 0.2151 | 0.4368 |
| E3 fine-tuned CNN | Lab | 11649 | 0.9969 | 0.9947 | 0.9935 | 0.9939 | 1.0000 |
| E3 fine-tuned CNN | Field | 435 | 0.2874 | 0.3741 | 0.2890 | 0.2869 | 0.5149 |
| E4 + field data | Lab | 11649 | 0.9963 | 0.9940 | 0.9942 | 0.9940 | 1.0000 |
| E4 + field data | Field | 435 | 0.6529 | 0.6584 | 0.6533 | 0.6385 | 0.8828 |
| E5 E4 + TTA | Lab | 11649 | 0.9967 | 0.9944 | 0.9943 | 0.9943 | 1.0000 |
| E5 E4 + TTA | Field | 435 | 0.6621 | 0.6638 | 0.6604 | 0.6473 | 0.8782 |
| **E7 ConvNeXt + field recipe** | Lab | 11649 | **0.9940** | 0.9914 | 0.9919 | **0.9916** | 1.0000 |
| **E7 ConvNeXt + field recipe** | Field | 435 | **0.7333** | 0.7208 | 0.7305 | **0.7148** | **0.9103** |

* **Lab test set** = 10,849 PlantVillage test images + 800 non-leaf images. **Field test set** = 435 leaves cropped from
  real farm photos (PlantDoc test split): different photographers, backgrounds and lighting from the training data.
* **Improvement story:** the classical baseline collapses on field photos (1.6 %). A CNN trained on lab images alone (E3) reaches 99.7 %
  in the lab but only 28.7 % in the field (domain shift). Field adaptation (E4) raises field accuracy to 65.3 % (+36.6 pts)
  with no loss in the lab, and TTA (E5) adds a little more (66.2 %, top-3 87.8 %). The field recipe with a stronger
  ConvNeXt backbone (E7) lifts field accuracy to **73.3 %** (+7.1 pts over E5, macro F1 0.647 → 0.715, top-3 91.0 %)
  for a 0.3-pt drop on lab photos (99.7 % → 99.4 %).
* **Safe answers:** with the deployed confidence threshold of 70 % (chosen on validation), the app answers 74.3 % of
  field photos and is right on **84.2 %** of those; the rest get "not sure, retake the photo". (E5: 64.1 % answered,
  80.6 % right.)
* **Non-leaf rejection:** precision 100.0%, recall 100.0% on 800 unseen non-leaf photos.
* Local CPU check (E7): 1.2 s median inference per photo (4 views); 78/78 lab and 47/54 field held-out sample images
  correct (E5: 77/78 and 40/54).

![model comparison](reports/figures/model_comparison.png)


All figures are in [`reports/figures/`](reports/figures), the full table is in
[`reports/results_table.md`](reports/results_table.md), and every number (per-class metrics, confusion
matrices, training history) is in [`reports/metrics.json`](reports/metrics.json). The app's
**Model Performance** page shows the same data interactively.

## 5. Project structure
```
app.py                     entry point: sign-in gate, dark sidebar navigation, top bar (search, language, bell, account)
views/
  login.py                 sign in / create account with mobile number + 4-digit PIN, Farmer or Agri-expert role, demo
  home.py                  dashboard from the user's own scans: stats, 3-step scan card, today's tasks, recent scans, charts
  scan.py                  photo → prediction → traffic-light result, "how sure", voice, treatment, Grad-CAM,
                           re-spray reminder, "was this correct?" feedback, before/after per field
  my_scans.py              full scan history with photos, filters, CSV export, delete
  library.py               all 38 classes with a real test photo, urgency, treatment and voice
  performance.py           (expert view) metrics, experiment comparison, confusion matrix, per-class table, curves
  about.py                 (expert view) problem, pipeline diagram, datasets, algorithm justification, limitations
  settings.py              profile, role, language, voice, change PIN, delete account
utils/
  disease_detector.py      loads the trained model, preprocessing, top-k prediction, threshold, Grad-CAM
  db.py                    SQLite accounts + scans (salted scrypt PIN hashes, lock-out, per-user queries)
  farm.py                  traffic-light levels, "how sure" wording, tasks, notifications, stats, trends
  session.py               signed-in user, language helper, page paths
  knowledge.py             disease knowledge base access (Urdu + English)
  tts_engine.py            neural TTS (edge-tts) with offline pre-generated audio
  i18n.py                  UI strings in English and Urdu
  ui.py                    theme CSS and HTML components
ml/
  train.py                 full data → training → evaluation pipeline (E1–E5)
  train_v2.py              field recipe training for EfficientNet-B0 / ConvNeXt-Tiny (E6, E7)
  evaluate_v2.py           E6/E7/E8 evaluation, validation-based model choice, --deploy installs the winner
  build_kernel.py          packages train_v2 as a single Kaggle script kernel
  make_figures.py          report/slide figures + markdown results table from metrics.json
  generate_voice.py        pre-generates the voice advisory for every class
data/remedies_urdu.json    38 diseases + Not_a_leaf: names, severity, treatment, prevention (ur/en)
models/                    trained weights + model_config.json (class names, preprocessing, threshold)
reports/                   metrics.json, results_table.md, figures/
assets/voice/              pre-generated Urdu/English advisories (works offline)
assets/test_samples/       held-out test images (never used in training) for the demo
tests/                     pytest suite (model, knowledge base, accounts, scans, tasks)
poster/                    A4 exhibition poster: poster.html → KisanSathi_poster.png (300 dpi) + .pdf (python poster/render.py)
```

## 6. How to run
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501, create an account (mobile number + 4-digit PIN) or press **Try the demo**,
then **Scan a Leaf** → camera / upload / *Try a sample*.

Accounts and scans are stored in `data/kisansathi.db` (SQLite, git-ignored). PINs are stored only as salted
scrypt hashes, and 5 wrong PINs lock an account for 5 minutes. Set `KISANSATHI_DB` to use another file.

### Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (the deployed 56 MB ConvNeXt model is included; GitHub's limit is 100 MB).
2. On https://share.streamlit.io choose **Create app → Deploy a public app from GitHub**,
   pick the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings** choose Python **3.12**, then **Deploy**. The first build takes a few minutes
   (`requirements.txt` installs the CPU-only PyTorch build).

Note: Streamlit Cloud's disk is temporary, so accounts and scans are reset when the app restarts or sleeps.
That is fine for a demo; for permanent storage, point `utils/db.py` at a hosted Postgres (e.g. Supabase).

Run the tests:
```bash
python -m pip install pytest scikit-learn pyarrow
python -m pytest -q
```

## 7. How to re-train
Training needs a GPU (about 40 minutes on a Kaggle/Colab T4). The script downloads all datasets itself.
```bash
python -m pip install -r ml/requirements-train.txt
python ml/train.py --smoke      # 5-minute end-to-end check on tiny subsets
python ml/train.py --out outputs
# copy outputs/models/* → models/, outputs/reports/metrics.json → reports/, outputs/samples/* → assets/test_samples/
python ml/make_figures.py
```
On Kaggle the script can be uploaded unchanged as a *script* kernel with GPU and Internet enabled; it
writes to `/kaggle/working`.

Field recipe models (E6/E7) and deployment of the best one:
```bash
python ml/build_kernel.py convnext_tiny kernels/convnext     # or efficientnet_b0; add --smoke for a quick check
kaggle kernels push -p kernels/convnext                      # ~50 min on a T4
kaggle kernels output <user>/kisansathi-v2-convnext -p runs/convnext
python ml/evaluate_v2.py runs/convnext [runs/b0]             # dry run: prints E6/E7/E8 test results
python ml/evaluate_v2.py runs/convnext [runs/b0] --deploy    # installs the model chosen on validation
python ml/make_figures.py
```
`--deploy` refuses to install a model whose lab validation accuracy is below 99 %.

## 8. Limitations
* Field photos are much harder than lab photos (clutter, several leaves, shadows, some noisy PlantDoc labels),
  so field accuracy is clearly lower than lab accuracy. Low-confidence results are shown as *uncertain*.
* Only the 14 PlantVillage crops are covered; wheat, rice, cotton and sugarcane are not yet included.
* E1–E5 used a PlantDoc *validation* split made per leaf crop (crops of one photo could be in both train and
  validation), which made their field-validation accuracy optimistic. E7 fixes this with a per-photo split; the
  PlantDoc *test* split was always separate photos, so all reported test metrics are unaffected.
* About 1 in 4 field photos is answered with "not sure, retake the photo" at the 70 % threshold; that is the price of
  84 % accuracy on the answers it gives.
* One disease per photo; nutrient deficiencies and mixed infections are not modelled.
* Treatment advice is general guidance; dosages must be checked on the product label or with an extension officer.

## 9. Troubleshooting
* **Streamlit fails to start with a `starlette` import/ASGI error:** `python -m pip install "starlette>=0.48,<0.50"`.
* **No voice:** pre-generated audio is in `assets/voice/`; live synthesis for new text needs the internet.
