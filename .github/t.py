# Runs detection (built-in models), tracking video and Re-ID inside the environment the exe installed.
import sys, pathlib
sys.path.insert(0, ".")
import cv2, numpy as np, yaml, torch, ultralytics
from src.layer6_app import pipeline as pl, models as m
from src.layer6_app.ui import App
print("torch", torch.__version__)
cfg = yaml.safe_load(open("configs/app.yaml", encoding="utf-8"))
app = App(cfg)
img = cv2.imread(str(pathlib.Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
for k, e in app.models.items():
    if e.enhance and not pl.WIDERPERSON_ENHANCE_PARAMS.exists():
        print("skip", k); continue
    r = pl.analyze(app.store, e, img); print(k, int((r.dets[:, 4] >= e.threshold).sum()), round(r.ms))
v = cv2.VideoWriter("v.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
for i in range(12): v.write(cv2.resize(img[i * 4:], (640, 480)))
v.release()
e = app.models[m.best_of(app.models, "m4_yolo26m")]
run = pl.VideoRun(app.store, e, e.threshold, "v.mp4", cfg, app.tracker_cfg, pl.Path("reports/app"))
for s in run.steps(): pass
print("video", s.frame_no, s.n_total, run.has_video, run.out_path.stat().st_size)
a = pl.find_people(app.store, e, img, e.threshold); print("reid", app.embed("default", *a).shape)
assert sum(e.checkpoint is not None for e in app.models.values()) == 3 and pl.WIDERPERSON_ENHANCE_PARAMS.exists(), "missing published models"
