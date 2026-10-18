# Uniform YOLO Training Workflow

For the complete beginner-to-production procedure, read [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md).

This folder defines the controlled training workflow for the uniform detector. It is
intentionally separate from the attendance runtime: face recognition is the identity system,
YOLO only detects uniform items and reports what it sees.

## Classes

Use exactly these class names. The **numeric IDs below are the ones the shipped labels and
the deployed weight use**, taken from `datasets/uniform/data.yaml`:

```text
0 black_shoes
1 college_logo_badge
2 department_year_badge
3 tie
4 uniform_pants
5 uniform_shirt
```

`app/uniform.py` keys everything off the names, and the Roboflow export above happens to
number them alphabetically. Roboflow may assign IDs in a different order for a new version;
that is fine as long as each ID stays attached to the same name, because the runtime maps
by name. What must never change is the set of six names, and reordering `names:` in a
`data.yaml` without renumbering the label files relabels every box.

Do not train a `face` class in this model. The face engine handles identity.

## Colour expectations

The detector is paired with a colour grader in `app/uniform.py` that reads the pixels inside
each box and compares them with the college uniform the model was trained on:

| Item | Expected colour |
| --- | --- |
| `uniform_shirt` | blue |
| `uniform_pants` | black |
| `black_shoes` | black |
| `tie` | red (it sits at hue 167, the crimson end of the red family) |
| `college_logo_badge` | blue |
| `department_year_badge` | yellow |

An item found in the wrong colour is reported as `wrong_colour` and the frame as
`colour_violation`. That means training data and colour rules are coupled: if you retrain
against a dataset where the shirt is a different colour, or ship a new uniform, re-measure
the thresholds before promoting the weight.

```powershell
.\.venv\Scripts\python.exe scripts\measure_uniform_palette.py   # what the labelled boxes actually look like
.\.venv\Scripts\python.exe scripts\check_uniform_rules.py       # does each rule accept its own class?
```

`check_uniform_rules.py` grades every rule against the labelled boxes of its own class and
fails if any rule accepts less than 85%. Run it after every dataset change; see
[README.md → Uniform colours](../README.md#uniform-colours) for the current measured numbers.

## Dataset layout

The labelled split lives at `datasets/uniform/`:

```text
datasets/uniform/
  data.yaml
  train/images/  train/labels/
  valid/images/  valid/labels/
  test/images/   test/labels/
```

Raw, unlabelled source photographs are kept beside it in `datasets/raw_photos/`, and the
original Roboflow archive is `datasets/uniform_roboflow_export.zip`. Each image has a
matching YOLO label file; each label line is:

```text
class_id center_x center_y width height
```

Coordinates are normalized from 0 to 1. `scripts/prepare_dataset.py` normalises a fresh
Roboflow export into this shape.

## Annotation rules

- Draw a tight box around every visible uniform item.
- Label only items that are visibly present.
- Do not label an item outside the camera frame.
- Keep the image even if shoes or pants are not visible; the runtime reports `not_detected`
  for those items rather than treating them as violations.
- Label both badges separately when both are visible.
- Keep yellow Mechatronics department/year badges in `department_year_badge`. Colour is
  grading metadata handled by the runtime, not a separate class.
- Include different lighting, distances, poses, camera angles, partial-body views and
  crowded backgrounds.
- Never add an image to training without confirming the student's consent and the label
  correctness.

## Training

Your laptop runs inference, dataset review and small CPU experiments comfortably; use
Google Colab or a stronger GPU machine for real training runs.

```powershell
.\.venv\Scripts\python.exe training\train_uniform.py --epochs 60 --imgsz 512 --batch 8 --device cpu
```

The script needs no arguments for the normal case: it defaults to `datasets/uniform/data.yaml`,
starts from `models/pretrained/yolo11n.pt`, writes its run under `training/runs/uniform/`, and
copies the winning epoch to `models/uniform/candidates/uniform_candidate_<timestamp>.pt`. **It
never touches the active weight.** Put training in a separate virtual environment if you do
not want `ultralytics` dependencies in the runtime environment.

## Validation gate

Never replace the active model immediately after training. For every candidate:

1. Keep the previous model unchanged.
2. Evaluate on the validation split: `scripts\evaluate_uniform.py` scores the active weight
   plus everything in `models/uniform/candidates/` and `models/uniform/legacy/` at several
   input sizes.
3. Check per-class precision, recall and mAP — a good aggregate can hide a dead badge class.
4. Test real camera frames: full body, upper body, badges, partial views.
5. Run `scripts\check_uniform_rules.py` if the dataset changed, so the colour grader still
   matches the fabric the new model was shown.
6. Confirm the candidate does not reduce face-attendance reliability or frame rate.
7. Activate only after an administrator approves it.
8. Keep the replaced weight as rollback.

`evaluate_uniform.py --promote` does steps 2 and 7 together: it benchmarks every candidate,
and only when a candidate beats the active weight does it copy it to `models/uniform/uniform_best.pt`
and archive the replaced file to `models/uniform/legacy/uniform_replaced_<timestamp>.pt`. To
activate a specific file regardless of the benchmark, name it instead:

```powershell
.\.venv\Scripts\python.exe training\activate_model.py models\uniform\candidates\uniform_candidate_20261015_234446.pt
```

The application must never retrain automatically after every student. Approved evidence and
corrections can become future training data, but a human has to approve the labels and the
candidate.

Face accuracy samples captured by **Improve accuracy** are encrypted matching examples, not
retraining data — they widen a student's matching coverage immediately. Retraining the face
engine is a separate, reviewed process and is not what that button does.

## Evidence and corrections

Runtime evidence is stored under `data/evidence/` only when enabled in Settings, is served
authenticated at `/evidence/{name}`, and is pruned after `FRS_EVIDENCE_DAYS` (30) at startup.
Administrators can delete it sooner from the Uniform Compliance page.

Evidence images are not automatically training data. Before adding one to `datasets/uniform/`:

- verify the student's identity;
- verify the uniform labels;
- annotate the bounding boxes;
- record the source model version;
- keep the original and corrected label separate;
- include the sample in a reviewed train/validation split.

A manual correction must carry confirmation that it may be used as future training data. A
correction alone is not enough to retrain on, because it may itself be wrong.

## Model placement for runtime

The active weight is:

```text
models/uniform/uniform_best.pt
```

`app/config.py` resolves `FRS_UNIFORM_MODEL` relative to `models/`, so
`FRS_UNIFORM_MODEL=uniform/uniform_candidate_20261015_234446.pt` runs a candidate without
moving any files. Restart the server after changing it. If the weight or the optional
`ultralytics` package is missing, face attendance continues and the uniform page reports
`model_unavailable`. See [models/README.md](../models/README.md) for the whole weight tree.
