# Train and Install the Uniform YOLO Model

This is the standalone procedure for taking a Roboflow dataset, training a YOLO detector,
validating it, and installing it into the attendance application.

The two models have separate jobs:

- Face recognition identifies the student and controls attendance.
- YOLO detects uniform items only. YOLO must never decide identity.

Until an approved weight is installed at `models/uniform/uniform_best.pt`, face attendance
continues and the Uniform Compliance page reports `model_unavailable`.

## 1. Confirm the Roboflow classes

Your project must be an **Object Detection** project with these exact names:

```text
black_shoes
college_logo_badge
department_year_badge
tie
uniform_pants
uniform_shirt
```

Do not add `face`, student names, `without_shoes`, or missing-item classes. Identity is
handled by the face engine; missing and out-of-frame states are handled by the application.

Roboflow assigns class IDs in its own order — alphabetically for this project, which is why
`datasets/uniform/data.yaml` numbers `black_shoes` as 0 and `uniform_shirt` as 5. That order
may differ in a new export and that is fine: the runtime maps IDs to names, so only the
names themselves must match exactly, including underscores and spelling.

Meaning of the labels:

- `black_shoes`: visible black shoe(s).
- `college_logo_badge`: college logo badge.
- `department_year_badge`: department/year badge. The Mechatronics badge is yellow; colour
  is grading metadata, not a separate class.
- `tie`: visible tie.
- `uniform_pants`: visible uniform trousers.
- `uniform_shirt`: visible uniform shirt.

## 2. Review annotations before export

In Roboflow, inspect a sample from every class:

1. Open images from different students, views and lighting conditions.
2. Confirm every visible item has a tight box around it.
3. Confirm shirt and badges have separate boxes.
4. Confirm the two badges are not confused with one another.
5. Do not draw a box for an item outside the image.
6. Do not label a face.
7. Correct wrong boxes; remove duplicates and unusable images.

A model learns the labels it receives. Wrong annotations reduce accuracy even when training
completes successfully — and they also poison `scripts/check_uniform_rules.py`, which grades
the colour rules against these same boxes.

## 3. Generate and export a dataset version

In Roboflow:

1. Generate a version after the annotation review.
2. Use about 80% training and 20% validation images.
3. Avoid placing near-identical frames in both splits. Keep all images of one student in one
   split where practical, so validation measures generalisation to unseen people.
4. Use conservative augmentation for the first version. Horizontal flip and mild brightness
   shifts help; vertical flips and heavy hue shifts make the uniform unrealistic and fight
   the colour grader.
5. Choose **YOLOv8** / **Ultralytics YOLO** as the export format. That is the label format;
   the model trained below is YOLO11 nano.
6. Download the ZIP and extract it under `datasets/uniform/`. Keep the original archive as
   `datasets/uniform_roboflow_export.zip` so the export can be reproduced.

A typical export looks like:

```text
datasets/uniform/
  data.yaml
  train/images/  train/labels/
  valid/images/  valid/labels/
  test/images/   test/labels/   # optional
```

Roboflow's folder names and YAML paths vary between versions. `scripts/prepare_dataset.py`
normalises a fresh export into the layout above; read its `--help` before doing it by hand.

## 4. Check the exported `data.yaml`

Open `datasets/uniform/data.yaml`. Confirm:

- `train` points at the training images, `val` at the validation images;
- `names` lists all six exact classes;
- no `face` class exists.

The shipped file has **no `path:` key on purpose** — Ultralytics then resolves the splits
relative to the YAML itself, so the dataset keeps working when the project folder moves or
is copied to another machine:

```yaml
train: train/images
val: valid/images
test: test/images

nc: 6
names: [black_shoes, college_logo_badge, department_year_badge, tie, uniform_pants, uniform_shirt]
```

Roboflow commonly exports relative paths such as `train: ../train/images`, sometimes with a
`path:` pointing at an absolute folder. If training reports images not found, correct `path`,
`train` and `val` to match where the ZIP was extracted — and prefer removing `path:` once the
layout is right. `training/data.yaml.example` is the template.

### If Colab reports `/content/train/images exists=False`

The ZIP was extracted into `/content/uniform_dataset` while Roboflow's relative paths assume
the splits sit directly under `/content`. Find the real split folders and write a corrected
Colab YAML without editing the original export:

```python
from pathlib import Path
import os
import yaml

dataset_dir = Path("/content/uniform_dataset")
source_yaml = next(dataset_dir.rglob("data.yaml"), None)
assert source_yaml is not None, "data.yaml was not found under /content/uniform_dataset"
config = yaml.safe_load(source_yaml.read_text())

image_dirs = [
  path for path in dataset_dir.rglob("images")
  if path.is_dir() and path.parent.name.lower() in {"train", "valid", "val", "test"}
]
train_dir = next((path for path in image_dirs if path.parent.name.lower() == "train"), None)
val_dir = next((path for path in image_dirs if path.parent.name.lower() in {"valid", "val"}), None)
assert train_dir is not None and val_dir is not None, f"Could not find train/valid images. Found: {image_dirs}"

common = Path(os.path.commonpath([str(train_dir), str(val_dir)]))
config["path"] = str(common)
config["train"] = str(train_dir.relative_to(common))
config["val"] = str(val_dir.relative_to(common))
test_dir = next((path for path in image_dirs if path.parent.name.lower() == "test"), None)
if test_dir is not None:
  config["test"] = str(test_dir.relative_to(common))

fixed_yaml = Path("/content/uniform_data_colab.yaml")
fixed_yaml.write_text(yaml.safe_dump(config, sort_keys=False))
print(fixed_yaml.read_text())
print("train images:", sum(1 for _ in train_dir.iterdir()))
print("validation images:", sum(1 for _ in val_dir.iterdir()))
```

Use `/content/uniform_data_colab.yaml` in the training command. The six names stay unchanged.

## 5. Choose where to train

The laptop runs attendance inference and YOLO prediction fine; a 2 GB GPU is tight for
training. Recommended plan:

- train in Google Colab with an available GPU;
- download the resulting candidate `.pt`;
- validate and run it locally;
- if Colab is unavailable, train on CPU with a small batch and expect it to take much longer.

Do not train inside the running attendance server — training and runtime are separate tasks,
and a training process competing for CPU is the single most common cause of the live view
falling behind.

## 6. Train in Google Colab

1. Open a Colab notebook.
2. **Runtime → Change runtime type → T4 GPU** if available. CPU works but is slow.
3. Upload the Roboflow ZIP with the Files pane, or use the cell below. Colab's temporary
   files vanish when the runtime resets, so re-upload after a reset. The ZIP name does not
   have to be `uniform_dataset.zip`.

This lists ZIPs already under `/content`, opens the upload picker if none exist, and extracts
into a dedicated folder without overwriting `/content/data.yaml`:

```python
from pathlib import Path
import zipfile

zip_files = list(Path("/content").glob("*.zip"))
if not zip_files:
  from google.colab import files
  uploaded = files.upload()
  zip_files = [Path("/content") / filename for filename in uploaded if filename.lower().endswith(".zip")]

print("ZIP files found:")
for index, path in enumerate(zip_files):
  print(index, repr(str(path)))

assert zip_files, "No ZIP uploaded. Use the Colab Files pane upload button and rerun this cell."
zip_path = next((path for path in zip_files if "Student Violation System" in path.name), zip_files[0])
dataset_dir = Path("/content/uniform_dataset")
dataset_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path) as archive:
  archive.extractall(dataset_dir)

print("Extracted", zip_path.name, "to", dataset_dir)
print("YAML files:", [str(path) for path in dataset_dir.rglob("*.yaml")])
```

4. Install Ultralytics:

```python
!pip install -q ultralytics
```

5. Inspect the dataset and YAML paths:

```python
!ls /content/uniform_dataset
!cat /content/uniform_dataset/data.yaml
```

6. Run the path-normalisation cell in section 4 if the Roboflow paths do not resolve. It
   creates `/content/uniform_data_colab.yaml` without modifying the export.

7. Train a baseline from the normalised YAML:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="/content/uniform_data_colab.yaml",
    epochs=80,
    imgsz=640,
    batch=8,
    device=0,
    project="/content/runs/uniform",
    name="candidate_01",
)
```

On a GPU memory error, reduce `batch` to `4`, then `2`. Without a GPU use `device="cpu"` and
expect a much longer run.

8. Output is saved under:

```text
/content/runs/uniform/candidate_01/weights/best.pt
```

9. Download `best.pt`. Do not install it yet — validate first.

## 7. Optional local CPU training

From the project root, in a separate environment so runtime dependencies stay clean:

```powershell
py -3.12 -m venv .training-venv
.\.training-venv\Scripts\python.exe -m pip install --upgrade pip
.\.training-venv\Scripts\python.exe -m pip install ultralytics
```

Then train a candidate:

```powershell
.\.training-venv\Scripts\python.exe training\train_uniform.py --epochs 60 --imgsz 512 --batch 2 --device cpu
```

`--data` already defaults to `datasets/uniform/data.yaml`; pass it only if your YAML lives
elsewhere. The script writes the run under `training/runs/uniform/` and copies
`best.pt` to `models/uniform/candidates/uniform_candidate_<timestamp>.pt`. It does not
replace the active model.

## 8. Understand and diagnose training results

A run produces:

```text
weights/best.pt
weights/last.pt
results.csv
results.png
confusion_matrix.png
PR_curve.png
F1_curve.png
```

- **Precision**: of the boxes predicted, how many were correct.
- **Recall**: of the boxes labelled, how many were found.
- **mAP50**: average precision at the forgiving IoU 0.50 threshold.
- **mAP50-95**: the same averaged over stricter overlaps — the harder measure.
- **Confusion matrix**: which classes the model mixes up.

Review per class. A good aggregate hides a dead badge class. Weak classes need more
well-annotated examples; extra epochs will not repair bad labels.

### Reading an early result

One earlier run reported:

```text
Validation images: 6
Instances: 28
Precision: 0.865
Recall: 0.812
mAP50: 0.920
mAP50-95: 0.605
```

That is not a "92% accurate" guarantee. `mAP50=0.920` only says the boxes scored well at the
loose IoU 0.50 criterion; the stricter `mAP50-95=0.605` is much lower, and per-class recall
put `black_shoes` at 0.44 with tie precision at 0.645. Most importantly six validation
images cannot support a deployment decision. Check the path the run printed, make sure
`val` points where you intend, and aim for 100-200 diverse held-out validation images with
real coverage of every class, split by person or capture session to avoid leakage.

The deployed weight currently scores **mAP@50 0.751** on a 15-image, 69-instance split at
416 px — small, so read the trend rather than the decimals. Every candidate must be measured
on the *same* split as the incumbent before it can be compared at all.

## 9. Validate the candidate before activation

Use images never seen in training. Test at least:

- full-body views;
- the upper-body framing a laptop camera actually gives;
- shoes and trousers both in and out of frame;
- college and department/year badges, visible and occluded;
- ties at different angles, plus varied backgrounds and lighting;
- students absent from the training set.

Check that detections are not routinely assigned to the wrong class. The model detects
visible items; it cannot infer one hidden outside the frame, and such an item should stay
`not_detected` rather than be guessed as missing.

Run `scripts\evaluate_uniform.py` to benchmark the candidate against the active weight at
several input sizes, and `scripts\check_uniform_rules.py` if the dataset changed so the
colour rules still match the fabric. Do not activate an unstable candidate or one with
frequent false detections; keep the current model until a candidate passes both the
validation set and real-camera checks.

## 10. Install and activate the candidate, with rollback

Put the downloaded weight somewhere identifiable — by convention:

```text
models/uniform/candidates/uniform_candidate_01.pt
```

Then either let the benchmark decide:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_uniform.py --promote
```

or activate the exact file you name:

```powershell
.\.venv\Scripts\python.exe training\activate_model.py models\uniform\candidates\uniform_candidate_01.pt
```

Both copy it to `models/uniform/uniform_best.pt` and archive the weight being replaced into
`models/uniform/legacy/uniform_replaced_<timestamp>.pt`. Restart the app:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Confirm Ultralytics is installed in the runtime environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check status and diagnostics:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/status | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/api/diagnostics | ConvertTo-Json -Depth 5
```

A healthy result reports `recognition_available: true`, `uniform_available: true` and
`"uniform": "uniform_best.pt"` under `engines`. If `uniform_available` is false, read
`models.uniform.error` in diagnostics — it says whether Ultralytics is missing, the file is
absent, the checkpoint failed to load, or the class names do not match.

## 11. Roll back a bad model

Stop the server. List the archived weights:

```powershell
Get-ChildItem models\uniform\legacy\*.pt | Sort-Object LastWriteTime -Descending
```

Copy the known-good one back over the active path:

```powershell
Copy-Item models\uniform\legacy\uniform_replaced_YYYYMMDD_HHMMSS.pt models\uniform\uniform_best.pt -Force
```

Restart and re-check `/api/status` and the Uniform Compliance page.

## 12. Common errors and fixes

### Dataset YAML or images not found

The `--data` path is wrong or the YAML paths do not match the extracted folders. Open the
YAML, check `path`, `train` and `val`, confirm those folders exist, and run from the project
root or pass the full YAML path.

### No labels found

Re-export YOLO object-detection labels from Roboflow. Image and `.txt` files must stay
together in the matching split folder.

### Class index out of range

A label references an ID not defined under `names`. Only the six IDs in your exported YAML
are valid; never renumber without remapping every label file.

### Low badge accuracy

Badges are small. Collect sharp close and normal-distance images, annotate tight boxes, and
cover rotations, lighting and shirt positions. Make sure a badge is never labelled as a shirt.

### Low trousers or shoe accuracy

The item may be outside the laptop frame. Collect full-body views for those classes; no model
detects shoes the camera cannot see.

### CUDA out of memory

Reduce batch to `4`, `2` or `1`, use a Colab with more memory, or train on CPU. A smaller
`imgsz` such as 512 also reduces memory but can hurt small-badge detection.

### Candidate fails the runtime class check

The checkpoint must carry all six exact class names. Runtime maps IDs by name, so order may
differ. Fix the names in Roboflow and retrain/export; do not patch names into the checkpoint
by hand.

### Model loads but predictions are poor

Check annotations and validation images first. Confirm the Roboflow version trained is the
one you think it is, and test the same framing the kiosk uses. Collect better images and
retrain; keep the active model until the new one validates.

### The colour check complains about correct uniform

Either the detector found an item whose fabric genuinely differs, or the grader no longer
matches the training data. Run `scripts\measure_uniform_palette.py` to see what the labelled
boxes actually look like and `scripts\check_uniform_rules.py` to grade each rule against its
own class. See [README.md → Uniform colours](../README.md#uniform-colours).

### Application still says `model_unavailable`

Confirm all of these:

```text
models/uniform/uniform_best.pt exists
ultralytics is installed in .venv
the server restarted after the weight changed
/api/diagnostics reports models.uniform.available true
```

If diagnostics includes a `models.uniform.error`, follow that message first.

## 13. Evidence, corrections and future training

Evidence capture is opt-in in Settings. Annotated images are saved under `data/evidence/`,
served authenticated at `/evidence/{name}`, pruned after `FRS_EVIDENCE_DAYS` (30 by default)
at startup, and deletable sooner from the Uniform Compliance page.

Do not train automatically on predictions or corrections. Verify the student's identity and
the labels, annotate the image, add it to a reviewed dataset, train a candidate, validate it,
then activate with rollback. A wrong correction treated as truth makes the model worse.

**Improve accuracy** on the Students page adds encrypted face embeddings for that student. It
widens face-matching coverage immediately and does not retrain YOLO or the face engine.

## 14. Improve accuracy later using the same Roboflow project

Keep the same Roboflow project and notebook across rounds. Do not overwrite or delete an
earlier dataset version or candidate.

### Collect useful additions

Run the current model on real camera frames and note the failures, then add images that
address exactly those gaps:

- shoes missed: clear feet-visible full-body images at varied distances and lighting;
- badges confused: sharp close and normal-distance images with each badge boxed separately;
- tie missed: ties at different angles, partly covered and clearly visible;
- false detections: representative backgrounds and hard negatives, labelled with no box where
  no target item is present.

Do not pad the count with near-identical frames. Varied, correct examples are worth more.

### Create a new Roboflow version

1. Upload the new images to the same project.
2. Annotate them with the unchanged six names.
3. Review every new annotation, small badges especially.
4. Generate a **new version**; keep the earlier one for comparison.
5. Keep a stable validation set. Never let near-duplicates from one capture session appear in
   both train and validation; prefer adding held-out validation images over replacing the old
   ones, so scores stay comparable across rounds.
6. Export in YOLOv8/Ultralytics format.
7. In the same Colab notebook, swap the ZIP, rerun the path normalisation, and give the run a
   new name such as `candidate_02`.

### Compare two training starts

For a fair comparison both candidates must use the **same dataset and same validation split**:

1. Baseline: start from `yolo11n.pt`.
2. Fine-tuned: start from your last validated `best.pt`.

Upload the previous checkpoint and use it as the starting model:

```python
model = YOLO("/content/previous_validated_best.pt")
```

Then call `model.train(...)` with the new YAML. Fine-tuning can help, but it can also overfit
or forget earlier conditions. Compare against the baseline and keep whichever scores better
on the fixed validation set and on real camera frames. Newer is not automatically better.

Keep distinct run names (`candidate_02_from_pretrained`, `candidate_02_finetuned`), download
both if the comparison is close, and activate only the winner.

### Decide whether the model improved

Compare on the same validation images, class by class:

- Do precision and recall hold or improve for every class?
- Did `black_shoes` recall improve without inventing shoe false positives?
- Did tie precision improve?
- Are the two badges still distinguished from each other?
- Does it work on new frames from the actual camera?
- Is local inference speed still acceptable?

If one class improves while another regresses, collect examples for the weaker class and
repeat. Keep the old active model until the whole review passes. An actual example of why this
matters: a 60-epoch retrain on an augmented dataset lost on every metric (mAP@50 0.683
against the deployed 0.751 at the same input size) and was rejected.

### Update cadence

Do not retrain continuously or after every attendance scan. Collect reviewed examples for a
while, cut a deliberate dataset version, train a candidate, compare it, then activate or
reject it. A model must never treat its own unverified predictions as ground truth.

## Final checklist

```text
[ ] Roboflow object-detection project uses the six exact class names.
[ ] Dataset extracted under datasets/uniform/ and data.yaml paths resolve.
[ ] Train and validation splits are separate and representative.
[ ] Labels were visually reviewed.
[ ] Training completed and best.pt was downloaded.
[ ] Candidate passed unseen-image and real-camera checks.
[ ] evaluate_uniform.py shows it beating the incumbent, or an admin approved it anyway.
[ ] check_uniform_rules.py still passes if the dataset changed.
[ ] Activated with rollback; models/uniform/uniform_best.pt is the new weight.
[ ] /api/status reports recognition_available true and uniform_available true.
[ ] Uniform Compliance shows detections, not model_unavailable.
[ ] Face attendance still works correctly.
```
