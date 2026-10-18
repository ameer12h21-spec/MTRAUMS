# Model weights

Everything here is a downloaded or trained weight. The application only reads this
folder; it never writes to it. `scripts/download_models.py` fills the face and
pretrained weights, `training/train_uniform.py` produces uniform candidates.

```
models/
  face/
    face_detection_yunet_2023mar.onnx          YuNet face detector (OpenCV Zoo)
    face_embedding_arcface_w600k_mbf.onnx      ArcFace 512-d recognizer (InsightFace buffalo_sc)
  pretrained/
    yolo11n.pt                                 COCO backbone that training starts from
  uniform/
    uniform_best.pt                            THE ACTIVE uniform detector
    candidates/                                trained checkpoints awaiting evaluation
    legacy/                                    weights that were replaced
```

`uniform/uniform_best.pt` is what the running system uses. The path is
`config.UNIFORM_MODEL`, overridable with `FRS_UNIFORM_MODEL` in `.env` (relative to
`models/`).

## Changing the uniform detector

```
.venv\Scripts\python.exe scripts\evaluate_uniform.py            # benchmark all copies
.venv\Scripts\python.exe scripts\evaluate_uniform.py --promote  # install the winner
```

Promotion copies the chosen checkpoint over `uniform/uniform_best.pt` and archives the
one it replaced in `uniform/legacy/`, so rolling back is a file copy. Restart the
server afterwards and check `/api/status`.

The two face weights must stay a matched pair: `app/face_engine.py` aligns YuNet's
five landmarks into the ArcFace 112x112 template with an ordering that was verified
by `scripts/verify_face_engine.py`. Swapping either one alone can silently cost
accuracy.
