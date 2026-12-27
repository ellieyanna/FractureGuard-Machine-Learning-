# Model weights

`scripts/train.py` saves the trained YOLOv8 model here as `fractureguard.pt`. Weights are ignored by Git.

A general-purpose YOLO file such as `yolov8m.pt` will not work here: it has no fracture class, and the app refuses to load it.
