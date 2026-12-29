"""Giao diện app demo (Gradio): menu trái và 6 trang. Phần xử lý nằm ở pipeline.py, phần vẽ ở visuals.py."""
import csv
import logging
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import yaml
from ultralytics.utils import LOGGER

from src.layer4_postprocess.counting import count_above, filter_above
from src.layer4_postprocess.reid import build_embedder, crop_boxes, search
from src.layer6_app import pipeline as pl
from src.layer6_app import visuals as vs
from src.layer6_app.models import ModelEntry, ModelStore, best_of, list_models
from src.utils.paths import (BENCHMARK_DETECTION_DIR, BENCHMARK_REID_DIR, BENCHMARK_TRACKING_DIR, CONFIGS_DIR,
                             OSNET_WEIGHTS, REPORTS_APP_DIR)

STYLE_FILE = Path(__file__).with_name("style.css")
PAGES = ["Phân tích ảnh", "Từng bước xử lý", "Video / Webcam", "Re-ID", "So sánh mô hình", "Kết quả benchmark"]
P_IMAGE, P_STEPS, P_VIDEO, P_REID, P_COMPARE, P_BENCH = range(len(PAGES))
STEPS = ["1. Ảnh gốc", "2. Enhance", "3. Ảnh vào mô hình", "4. Box trước ngưỡng", "5. Kết quả"]
SRC_FILE, SRC_CAM = "File video", "Webcam"
EMBEDDERS = {"default": "Mặc định (MobileNetV2)", "market": "OSNet, train trên Market-1501",
             "msmt17": "OSNet, train trên MSMT17"}
# Giao diện chỉ có bảng màu sáng: bỏ lớp "dark" mà Gradio tự thêm khi Windows đang ở chế độ tối
FORCE_LIGHT = "() => document.body.classList.remove('dark')"
VIDEO_KPI_EMPTY = [(k, "-", "") for k in ("Đang có", "Tổng số ID", "FPS", "Khung hình")]
UPLOAD_HINT = "Kéo ảnh vào đây hoặc bấm để chọn file"


def warn(text: str, n_outputs: int):
    """Thiếu đầu vào: hiện thông báo vàng và giữ nguyên mọi ô kết quả."""
    gr.Warning(text)
    return (gr.skip(),) * n_outputs


def failure(err: Exception) -> gr.Error:
    """Lỗi đọc file, webcam đã có câu giải thích sẵn; lỗi khác kèm tên lỗi để tra cứu."""
    known = isinstance(err, OSError)
    return gr.Error(str(err) if known else f"{type(err).__name__}: {err}", print_exception=not known)


def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


class App:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.models = list_models(cfg)
        self.store = ModelStore(cfg["models_in_memory"])
        self.tracker_cfg = yaml.safe_load((CONFIGS_DIR / "deepsort.yaml").read_text(encoding="utf-8"))
        self.embedders: dict[str, object] = {}
        self.runs: dict[str, pl.VideoRun] = {}      # lần chạy video đang mở của mỗi tab trình duyệt
        self.last_frame: dict[str, np.ndarray] = {}

    # -------------------------------------------------------------- dùng chung
    def choices(self) -> list[tuple[str, str]]:
        return [(e.label, k) for k, e in self.models.items()]

    def slider_max(self, e: ModelEntry) -> float:
        return self.cfg["slider_max_hog"] if e.is_hog else self.cfg["slider_max_deep"]

    def slider(self, key: str) -> dict:
        e = self.models[key]
        info = "Mặc định lấy từ benchmark (F1 cao nhất trên tập val)" if e.has_benchmark else \
            "Mô hình này chưa có ngưỡng từ benchmark, đang dùng giá trị tạm trong configs/app.yaml"
        return dict(value=round(e.threshold, 2), minimum=0, maximum=self.slider_max(e), info=info)

    def guard(self, fn, *args):
        """Chạy một bước xử lý, đổi lỗi thành thông báo đỏ có nội dung trên giao diện."""
        try:
            return fn(*args)
        except Exception as err:
            raise failure(err) from err

    def draw(self, r: pl.ImageResult, thr: float) -> np.ndarray:
        kept = filter_above(r.dets, thr)
        return vs.draw_dets(r.work, kept, labels=len(kept) <= self.cfg["label_max_people"])

    # -------------------------------------------------------------- trang ảnh
    def image_outputs(self, r: pl.ImageResult, thr: float):
        e, kept = r.entry, filter_above(r.dets, thr)
        kept = kept[np.argsort(-kept[:, 4])]
        n = count_above(r.dets, thr)
        light = ("không kiểm tra, mô hình dùng ảnh gốc" if r.dark_threshold is None else
                 "ảnh tối, đã enhance" if r.enhanced else "đủ sáng, giữ nguyên ảnh")
        kpi = vs.kpis([
            ("Số người", str(n), "trong ảnh hiện tại"),
            ("Điểm trung bình", vs.vn(float(kept[:, 4].mean()), 2) if n else "-", f"ngưỡng {vs.vn(thr, 2)}"),
            ("Thời gian", f"{r.ms:.0f} ms", "enhance và phát hiện" if e.enhance else "phát hiện"),
            ("Độ sáng", f"{r.brightness:.0f}", light)])
        people = vs.bars([(f"Người {i + 1}", float(d[4]), vs.vn(float(d[4]), 2)) for i, d in enumerate(kept)],
                         self.slider_max(e)) if n else vs.note("Không có box nào đạt ngưỡng.")
        strip = [(rgb(im), cap) for im, cap in zip(self.step_images(r, thr), STEPS)]
        return rgb(self.draw(r, thr)), kpi, people, gr.update(value=strip, selected_index=None)

    def run_image(self, img, key, thr):
        if img is None:
            return warn("Chưa có ảnh. Nạp ảnh hoặc chụp bằng camera trước.", 5)
        r = self.guard(pl.analyze, self.store, self.models[key], bgr(img))
        return (*self.image_outputs(r, thr), r)

    def refilter(self, r, thr):
        """Kéo ngưỡng: chỉ lọc lại box đã có, không chạy lại mô hình."""
        return self.image_outputs(r, thr) if r is not None else (gr.skip(),) * 4

    def model_changed(self, img, key, r):
        """Đổi mô hình: đặt lại ngưỡng; nếu đang có kết quả thì chạy lại luôn để hình không lệch với mô hình."""
        thr = gr.update(**self.slider(key))
        if r is None or img is None:
            return (thr, *(gr.skip(),) * 5)
        return (thr, *self.run_image(img, key, round(self.models[key].threshold, 2)))

    # -------------------------------------------------------------- trang từng bước
    def step_images(self, r: pl.ImageResult, thr: float) -> list[np.ndarray]:
        return [r.original, r.work, r.model_input, vs.draw_before_threshold(r.work, r.dets, thr),
                self.draw(r, thr)]

    def show_step(self, r, thr, step):
        """(tiêu đề ảnh trái, ảnh trái, tiêu đề ảnh phải, ảnh phải, histogram, lời giải thích)"""
        if r is None:
            return (gr.update(value=None, label="Trước"), gr.update(value=None, label="Sau"), "",
                    vs.note("Chưa có kết quả. Vào trang Phân tích ảnh, nạp ảnh rồi bấm Chạy."))
        i, e = STEPS.index(step), r.entry
        ims = self.step_images(r, thr)
        h, w = r.original.shape[:2]
        mh, mw = r.model_input.shape[:2]
        n = count_above(r.dets, thr)
        hist = ""
        if i == 0:
            left, right = ("Ảnh gốc", ims[0]), None
            hist = vs.histogram(r.original, "Histogram kênh L của ảnh gốc", r.dark_threshold)
            text = f"Ảnh vào rộng {w}, cao {h} pixel, 3 kênh màu. Độ sáng trung bình (kênh L) là {vs.vn(r.brightness, 1)}."
        elif i == 1:
            left, right = ("Trước enhance", ims[0]), ("Sau enhance", ims[1])
            hist = '<div class="two">' + vs.histogram(r.original, "Trước: histogram kênh L", r.dark_threshold) + \
                vs.histogram(r.work, "Sau: histogram kênh L", r.dark_threshold) + "</div>"
            if r.dark_threshold is None:
                text = "Mô hình này train trên ảnh gốc nên bỏ qua bước enhance, ảnh giữ nguyên. Muốn xem CLAHE, chọn một mô hình có chữ \"enhance\"."
            elif r.enhanced:
                text = (f"Độ sáng {vs.vn(r.brightness, 1)} không vượt ngưỡng {vs.vn(r.dark_threshold, 1)}, ảnh được coi là tối. "
                        "CLAHE cân bằng histogram kênh L theo từng ô nhỏ, giữ nguyên hai kênh màu a, b.")
            else:
                text = f"Độ sáng {vs.vn(r.brightness, 1)} cao hơn ngưỡng {vs.vn(r.dark_threshold, 1)}, ảnh đủ sáng nên giữ nguyên."
        elif i == 2:
            left, right = ("Ảnh sau bước 2", ims[1]), ("Đầu vào của mô hình", ims[2])
            if e.is_hog:
                text = ("Mô hình HOG không nhìn màu mà nhìn hướng cạnh. Mỗi ô 8x8 pixel vẽ các nét theo hướng cạnh trong ô đó, "
                        "nét càng sáng thì cạnh càng rõ. Hình này tính ở một cỡ ảnh; khi chạy, mô hình quét qua nhiều cỡ để bắt người to nhỏ khác nhau.")
            elif e.family == "m3_rtdetr":
                text = f"RT-DETR kéo giãn ảnh {w}x{h} thành hình vuông {mw}x{mh}, không giữ tỉ lệ. Box được đổi ngược về cỡ gốc sau khi dự đoán."
            else:
                text = f"YOLO đổi ảnh {w}x{h} thành {mw}x{mh}, giữ tỉ lệ và đệm viền xám cho hai cạnh chia hết cho 32."
        elif i == 3:
            left, right = ("Ảnh sau bước 2", ims[1]), ("Mọi box mô hình trả về", ims[3])
            text = f"Mô hình trả về {len(r.dets)} box. {n} box xanh đạt ngưỡng {vs.vn(thr, 2)}, {len(r.dets) - n} box đỏ sẽ bị loại."
        else:
            left, right = ("Trước ngưỡng", ims[3]), ("Kết quả", ims[4])
            text = f"Giữ lại box có điểm từ {vs.vn(thr, 2)} trở lên. Số box còn lại chính là số người đếm được: {n}."
        return (gr.update(value=rgb(left[1]), label=left[0]),
                gr.update(value=rgb(right[1]) if right else None, label=right[0] if right else "(bước này chỉ có một ảnh)",
                          visible=right is not None), hist, vs.note(text))

    # -------------------------------------------------------------- trang video
    def run_video(self, source, path, key, thr, request: gr.Request):
        if source == SRC_FILE and not path:
            yield warn("Chưa có file video.", 4)
            return
        sid = request.session_hash
        run = pl.VideoRun(self.store, self.models[key], thr, path if source == SRC_FILE else self.cfg["camera_index"],
                          self.cfg, self.tracker_cfg, REPORTS_APP_DIR)
        self.runs[sid] = run
        yield None, vs.note("Đang nạp mô hình..."), "", gr.update(value=None, visible=False)
        s = None
        try:
            for s in run.steps():
                self.last_frame[sid] = s.raw
                if s.frame_no == 1 or s.frame_no % self.cfg["video_preview_every"] == 0:
                    yield rgb(s.drawn), self.video_kpis(s), vs.count_chart(run.counts), gr.skip()
        except Exception as err:
            yield gr.skip(), vs.kpis(VIDEO_KPI_EMPTY), gr.skip(), gr.skip()
            raise failure(err) from err
        if s is None:
            yield gr.skip(), vs.kpis(VIDEO_KPI_EMPTY), gr.skip(), gr.skip()
            if not run.stopped:
                raise gr.Error("Không đọc được khung hình nào từ nguồn này.")
            return
        yield (rgb(s.drawn), self.video_kpis(s), vs.count_chart(run.counts),
               gr.update(value=str(run.out_path), visible=True) if run.has_video else gr.skip())

    @staticmethod
    def video_kpis(s: pl.VideoStep) -> str:
        return vs.kpis([("Đang có", str(s.n_now), "người trong khung hình"),
                        ("Tổng số ID", str(s.n_total), "người khác nhau đã xuất hiện"),
                        ("FPS", vs.vn(s.fps, 1), "phát hiện và tracking"),
                        ("Khung hình", str(s.frame_no), "đã xử lý")])

    def stop_video(self, request: gr.Request):
        run = self.runs.get(request.session_hash)
        if run:
            run.stop()

    def frame_to_steps(self, key, thr, request: gr.Request):
        """Đưa khung hình mới nhất của video sang trang ảnh để xem 5 bước."""
        frame = self.last_frame.get(request.session_hash)
        if frame is None:
            raise gr.Error("Chưa có khung hình nào. Chạy video hoặc webcam trước.", print_exception=False)
        img = rgb(frame)
        return (img, gr.update(value=key), gr.update(**{**self.slider(key), "value": thr}),
                *self.run_image(img, key, thr), STEPS[-1])

    def close_session(self, request: gr.Request):
        self.stop_video(request)
        self.runs.pop(request.session_hash, None)
        self.last_frame.pop(request.session_hash, None)

    # -------------------------------------------------------------- trang Re-ID
    def embedder_choices(self) -> list[tuple[str, str]]:
        return [(EMBEDDERS["default"], "default")] + [(EMBEDDERS[k], k) for k, p in OSNET_WEIGHTS.items() if p.exists()]

    def embed(self, kind: str, img: np.ndarray, dets: np.ndarray) -> np.ndarray:
        if kind not in self.embedders:
            self.embedders[kind] = build_embedder({
                "reid_embedder": "default" if kind == "default" else "osnet", "osnet_weights": kind,
                "batch_size": self.cfg["reid_batch_size"], "gpu": self.cfg["reid_gpu"], "half": self.cfg["reid_half"]})
        return self.embedders[kind].embed(crop_boxes(img, dets))

    def reid_detect(self, img_a, img_b, key):
        if img_a is None or img_b is None:
            return warn("Cần đủ hai ảnh A và B.", 5)
        e = self.models[key]
        a = self.guard(pl.find_people, self.store, e, bgr(img_a), e.threshold)
        b = self.guard(pl.find_people, self.store, e, bgr(img_b), e.threshold)
        if not len(a[1]) or not len(b[1]):
            return warn(f"Tìm thấy {len(a[1])} người ở ảnh A và {len(b[1])} người ở ảnh B, cần ít nhất 1 người mỗi ảnh.", 5)
        text = f"Ảnh A có {len(a[1])} người, ảnh B có {len(b[1])} người. Bấm vào một người trong ảnh A để tìm người đó ở ảnh B."
        return rgb(vs.draw_dets(*a, labels=False)), rgb(vs.draw_dets(*b, labels=False)), vs.note(text), [], {"a": a, "b": b, "q": None}

    def reid_pick(self, st, kind, evt: gr.SelectData):
        if not st:
            return (gr.skip(),) * 5
        f = vs.view_scale(st["a"][0])  # ảnh hiển thị có thể đã phóng to
        q = pl.box_at(st["a"][1], evt.index[0] / f, evt.index[1] / f)
        if q is None:
            return warn("Chỗ vừa bấm không nằm trong box nào.", 5)
        return self.reid_search({**st, "q": q}, kind)

    def reid_search(self, st, kind):
        if not st or st["q"] is None:
            return (gr.skip(),) * 5
        (img_a, det_a), (img_b, det_b), q = st["a"], st["b"], st["q"]
        qf = self.guard(self.embed, kind, img_a, det_a[q:q + 1])
        gf = self.guard(self.embed, kind, img_b, det_b)
        order, sims = search(qf[0], gf)
        k = min(self.cfg["reid_top_k"], len(order))
        crops_b = crop_boxes(img_b, det_b)
        gallery = [(rgb(crop_boxes(img_a, det_a[q:q + 1])[0]), "Người cần tìm")] + \
            [(rgb(crops_b[order[i]]), f"#{i + 1} · {vs.vn(float(sims[i]), 3)}") for i in range(k)]
        ranks = {int(order[i]): f"#{i + 1}" for i in range(k)}
        text = (f"Giống nhất là #1 với độ giống cosine {vs.vn(float(sims[0]), 3)} (1 là giống hệt). Hệ thống luôn xếp hạng, "
                "kể cả khi người đó không có trong ảnh B, nên cần nhìn cả khoảng cách giữa #1 và #2.")
        return (rgb(vs.draw_ranked(img_a, det_a, {q: "Query"}, q)), rgb(vs.draw_ranked(img_b, det_b, ranks, int(order[0]))),
                vs.note(text), gallery, st)

    # -------------------------------------------------------------- trang so sánh
    def compare(self, img, keys):
        n = self.cfg["compare_columns"]
        problem = "Chưa có ảnh." if img is None else "Chọn ít nhất một mô hình." if not keys else \
            f"Chọn tối đa {n} mô hình." if len(keys) > n else ""
        if problem:
            yield warn(problem, 3 * n)
            return
        cols = [gr.update(visible=i < len(keys)) for i in range(n)]
        pics = [gr.update(value=None, label=self.models[keys[i]].label if i < len(keys) else "") for i in range(n)]
        texts = [vs.note("Đang chờ...") if i < len(keys) else "" for i in range(n)]
        yield (*cols, *pics, *texts)
        for i, k in enumerate(keys):
            e = self.models[k]
            r = self.guard(pl.analyze, self.store, e, bgr(img))
            kept = filter_above(r.dets, e.threshold)
            pics[i] = gr.update(value=rgb(self.draw(r, e.threshold)), label=e.label)
            src = "" if e.has_benchmark else " (tạm, chưa có benchmark)"
            texts[i] = (f'<div class="kpi big"><strong>{len(kept)}</strong><span>người</span></div>'
                        + vs.note(f"Ngưỡng {vs.vn(e.threshold, 2)}{src} · {r.ms:.0f} ms")
                        + (vs.bars([("AP50", e.ap50, vs.vn(e.ap50, 3))], 1.0) if e.ap50 is not None
                           else vs.note("AP50: chưa có kết quả trên máy này.")))
            yield (*cols, *pics, *texts)

    def compare_default(self) -> list[str]:
        """Mỗi họ mô hình lấy bản AP50 cao nhất."""
        fams = list(dict.fromkeys(e.family for e in self.models.values()))
        return [best_of(self.models, f) for f in sorted(fams)][: self.cfg["compare_columns"]]

    # -------------------------------------------------------------- trang benchmark
    def benchmark_html(self) -> str:
        path = BENCHMARK_DETECTION_DIR / "summary.csv"
        if not path.exists():
            return vs.note("Chưa có benchmarks/detection/summary.csv.")
        with path.open(encoding="utf-8", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: -float(r["AP50"]))
        if not self.cfg["benchmark_show_enhance"]:
            rows = [r for r in rows if r["enhance"] != "True"]
        if not rows:
            return vs.note("benchmarks/detection/summary.csv chưa có dòng nào để hiển thị.")
        name = {r["run_name"]: self.models[r["run_name"]].label if r["run_name"] in self.models else r["run_name"] for r in rows}
        fps_top = max(float(r["fps"]) for r in rows)

        def card(title, hint, body):
            return f'<section class="card"><h3>{title}</h3>{vs.note(hint)}{body}</section>'

        ap = vs.bars([(name[r["run_name"]], float(r["AP50"]), vs.vn(float(r["AP50"]), 3)) for r in rows], 1.0)
        fps = vs.bars([(name[r["run_name"]], float(r["fps"]), vs.vn(float(r["fps"]), 1)) for r in rows], fps_top)
        kaggle = {r["on_kaggle"] for r in rows}
        where = {"True": "Đo trên Kaggle.", "False": "Đo trên máy này."}[kaggle.pop()] if len(kaggle) == 1 else \
            "Có dòng đo trên Kaggle, có dòng đo trên máy này, không so tốc độ giữa hai nhóm."
        cols = [("AP50", "AP50", 3), ("AP50_95", "AP50-95", 3), ("recall", "Recall", 3), ("MR2", "MR⁻² (thấp hơn là tốt)", 3),
                ("AP50_dark", "AP50 ảnh tối", 3), ("AP50_occluded", "AP50 che khuất", 3), ("AP50_small", "AP50 người nhỏ", 3),
                ("count_MAE", "Sai số đếm (người/ảnh)", 2)]
        table = '<div class="scroll"><table><thead><tr><th>Mô hình</th>' + "".join(f"<th>{t}</th>" for _, t, _ in cols) + \
            "</tr></thead><tbody>" + "".join(
                f"<tr><td>{name[r['run_name']]}</td>" + "".join(
                    f"<td>{vs.vn(float(r[c]), d) if r.get(c) else '-'}</td>" for c, _, d in cols) + "</tr>" for r in rows) + \
            "</tbody></table></div>"
        families = {r["run_name"].rsplit("_", 1)[0] if r["run_name"].startswith("m1") else r["model"] for r in rows}
        missing = [label for fam, label in (("m1_hog_opencv", "M1"), ("m2_hog_svm", "M2")) if fam not in families]
        gaps = [f"kết quả detection của {', '.join(missing)}"] if missing else []
        gaps += [t for d, t in ((BENCHMARK_TRACKING_DIR, "kết quả tracking"), (BENCHMARK_REID_DIR, "kết quả Re-ID"))
                 if not (d / "summary.csv").exists()]
        extra = vs.note(f"Trên máy này chưa có file: {'; '.join(gaps)}.") if gaps else ""
        return ('<div class="two">' + card("AP50 trên tập test", "Càng cao càng tốt, tối đa 1.", ap)
                + card("Tốc độ (FPS)", f"{where} Chỉ tính bước phát hiện.", fps) + "</div>"
                + card("Bảng đầy đủ", "Tập test WiderPerson, 1000 ảnh.", table) + extra)

    # -------------------------------------------------------------- dựng giao diện
    def build(self) -> gr.Blocks:
        cfg, choices = self.cfg, self.choices()
        img_key, vid_key = best_of(self.models, cfg["default_image_model"]), best_of(self.models, cfg["default_video_model"])
        with gr.Blocks(title="Person Lab", fill_width=True, analytics_enabled=False) as demo:
            result = gr.State(None)
            reid_state = gr.State(None)
            with gr.Row(elem_id="shell", equal_height=False):
                with gr.Column(elem_id="side", scale=0, min_width=220):
                    gr.HTML('<div class="brand">Person Lab</div>')
                    nav = [gr.Button(p, elem_classes="nav", variant="primary" if i == 0 else "secondary")
                           for i, p in enumerate(PAGES)]
                with gr.Column(elem_id="main", scale=1, min_width=320):
                    pages = [gr.Column(visible=i == 0, elem_classes="page") for i in range(len(PAGES))]

            with pages[P_IMAGE]:
                with gr.Row(elem_classes="top"):
                    gr.HTML("<h1>Phân tích ảnh</h1>")
                    i_model = gr.Dropdown(choices, value=img_key, label="Mô hình", elem_classes="pick")
                    i_run = gr.Button("Chạy", variant="primary", elem_classes="go")
                i_kpi = gr.HTML(vs.kpis([(k, "-", "") for k in ("Số người", "Điểm trung bình", "Thời gian", "Độ sáng")]))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=420):
                        i_out = gr.Image(label="Kết quả phát hiện", interactive=False, height=520, format="png",
                                         buttons=["download", "fullscreen"])
                        i_strip = gr.Gallery(label="Ảnh trung gian từng bước (bấm để phóng to)", columns=5, height=190,
                                             object_fit="contain", interactive=False, elem_id="strip", format="jpeg", buttons=["fullscreen"])
                        i_steps = gr.Button("Xem chi tiết từng bước")
                    with gr.Column(scale=1, min_width=300):
                        i_img = gr.Image(label="Ảnh đầu vào", sources=["upload", "webcam", "clipboard"], placeholder=UPLOAD_HINT, height=240)
                        i_thr = gr.Slider(label="Ngưỡng điểm", step=0.01, **self.slider(img_key))
                        with gr.Column(elem_classes="card people"):
                            gr.HTML("<h3>Điểm từng người</h3>")
                            i_people = gr.HTML(vs.note("Nạp ảnh rồi bấm Chạy."))

            with pages[P_STEPS]:
                gr.HTML("<h1>Từng bước xử lý</h1>")
                s_step = gr.Radio(STEPS, value=STEPS[0], show_label=False, elem_id="steps", container=False)
                s_text = gr.HTML()
                with gr.Row():
                    s_left = gr.Image(label="Trước", interactive=False, height=440, format="png", buttons=["download", "fullscreen"])
                    s_right = gr.Image(label="Sau", interactive=False, height=440, format="png", buttons=["download", "fullscreen"])
                s_hist = gr.HTML()

            with pages[P_VIDEO]:
                with gr.Row(elem_classes="top"):
                    gr.HTML("<h1>Video / Webcam</h1>")
                    v_model = gr.Dropdown(choices, value=vid_key, label="Mô hình", elem_classes="pick")
                    v_run = gr.Button("Bắt đầu", variant="primary", elem_classes="go")
                    v_stop = gr.Button("Dừng", variant="stop", elem_classes="go")
                v_kpi = gr.HTML(vs.kpis(VIDEO_KPI_EMPTY))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=420):
                        v_out = gr.Image(label="Khung hình có box và ID", elem_id="live", interactive=False, height=520, format="jpeg",
                                         buttons=["fullscreen"])
                        v_chart = gr.HTML()
                    with gr.Column(scale=1, min_width=300):
                        v_src = gr.Radio([SRC_FILE, SRC_CAM], value=SRC_FILE, label="Nguồn")
                        v_file = gr.Video(label="File video", sources=["upload"], height=240)
                        v_thr = gr.Slider(label="Ngưỡng điểm (áp dụng từ lần Bắt đầu kế tiếp)", step=0.01, **self.slider(vid_key))
                        v_steps = gr.Button("Xem 5 bước của khung hiện tại")
                        v_saved = gr.Video(label="Video kết quả", interactive=False, visible=False)

            with pages[P_REID]:
                with gr.Row(elem_classes="top wide"):
                    gr.HTML("<h1>Re-ID: tìm một người ở ảnh khác</h1>")
                    r_model = gr.Dropdown(choices, value=img_key, label="Mô hình phát hiện", elem_classes="pick")
                    kinds = self.embedder_choices()
                    first = "default" if cfg["reid_embedder"] == "default" or len(kinds) == 1 else kinds[1][1]
                    r_emb = gr.Dropdown(kinds, value=first, label="Bộ đặc trưng", elem_classes="pick",
                                        info=None if len(kinds) > 1 else "OSNet: chưa có trọng số trong checkpoints/reid/")
                    r_run = gr.Button("Tìm người", variant="primary", elem_classes="go")
                with gr.Row():
                    r_a = gr.Image(label="Ảnh A: có người cần tìm", sources=["upload", "webcam", "clipboard"], placeholder=UPLOAD_HINT, height=220)
                    r_b = gr.Image(label="Ảnh B: nơi cần tìm", sources=["upload", "webcam", "clipboard"], placeholder=UPLOAD_HINT, height=220)
                r_text = gr.HTML(vs.note("Nạp hai ảnh rồi bấm Tìm người."))
                with gr.Row():
                    r_va = gr.Image(label="Ảnh A: bấm vào người cần tìm", interactive=False, height=420, format="png", buttons=[])
                    r_vb = gr.Image(label="Ảnh B: thứ hạng", interactive=False, height=420, format="png", buttons=["fullscreen"])
                r_gal = gr.Gallery(label="Xếp hạng theo độ giống (cosine)", columns=cfg["reid_top_k"] + 1, height=190,
                                   object_fit="contain", interactive=False, format="png", buttons=[])

            with pages[P_COMPARE]:
                with gr.Row(elem_classes="top"):
                    gr.HTML("<h1>So sánh mô hình</h1>")
                    c_run = gr.Button("Chạy các mô hình đã chọn", variant="primary", elem_classes="go")
                with gr.Row(equal_height=False):
                    c_img = gr.Image(label="Ảnh đầu vào", sources=["upload", "webcam", "clipboard"], placeholder=UPLOAD_HINT, height=260, scale=1)
                    c_keys = gr.CheckboxGroup(choices, value=self.compare_default(), scale=2,
                                              label=f"Mô hình (tối đa {cfg['compare_columns']}), mỗi mô hình dùng ngưỡng riêng")
                with gr.Row(equal_height=False):
                    c_cols, c_pics, c_texts = [], [], []
                    for _ in range(cfg["compare_columns"]):
                        with gr.Column(min_width=260, visible=False, elem_classes="card") as col:
                            c_pics.append(gr.Image(interactive=False, format="png", buttons=["download", "fullscreen"]))
                            c_texts.append(gr.HTML())
                        c_cols.append(col)

            with pages[P_BENCH]:
                gr.HTML("<h1>Kết quả benchmark</h1>")
                b_html = gr.HTML(self.benchmark_html)

            # ------------------------------------------------------ nối sự kiện
            def go(i):
                return [gr.update(visible=j == i) for j in range(len(PAGES))] + \
                    [gr.update(variant="primary" if j == i else "secondary") for j in range(len(PAGES))]

            quick = dict(queue=False, show_progress="hidden")
            view = pages + nav
            step_in, step_out = [result, i_thr, s_step], [s_left, s_right, s_hist, s_text]
            for i, b in enumerate(nav):
                ev = b.click(lambda i=i: go(i), None, view, **quick)
                if i == P_STEPS:
                    ev.then(self.show_step, step_in, step_out, show_progress="hidden")
                if i == P_BENCH:
                    ev.then(self.benchmark_html, None, b_html, show_progress="hidden")

            img_out = [i_out, i_kpi, i_people, i_strip]
            i_run.click(self.run_image, [i_img, i_model, i_thr], img_out + [result])
            i_model.input(self.model_changed, [i_img, i_model, result], [i_thr] + img_out + [result])
            i_thr.input(self.refilter, [result, i_thr], img_out, trigger_mode="always_last", show_progress="hidden")
            i_steps.click(lambda: go(P_STEPS), None, view, **quick).then(self.show_step, step_in, step_out, show_progress="hidden")
            s_step.input(self.show_step, step_in, step_out, show_progress="hidden")

            v_src.change(lambda s: gr.update(visible=s == SRC_FILE), v_src, v_file, **quick)
            v_model.input(lambda k: gr.update(**self.slider(k)), v_model, v_thr, **quick)
            # dừng lần chạy cũ trước: Gradio chỉ cho một run_video chạy mỗi lúc, lần mới phải chờ lần cũ xong
            v_run.click(self.stop_video, None, None, **quick).then(
                self.run_video, [v_src, v_file, v_model, v_thr], [v_out, v_kpi, v_chart, v_saved],
                show_progress="hidden")
            v_stop.click(self.stop_video, None, None, **quick)
            v_steps.click(self.stop_video, None, None, **quick).then(
                self.frame_to_steps, [v_model, v_thr], [i_img, i_model, i_thr] + img_out + [result, s_step],
                show_progress="hidden").success(
                lambda: go(P_STEPS), None, view, **quick).then(self.show_step, step_in, step_out, show_progress="hidden")

            reid_out = [r_va, r_vb, r_text, r_gal, reid_state]
            r_run.click(self.reid_detect, [r_a, r_b, r_model], reid_out)
            r_va.select(self.reid_pick, [reid_state, r_emb], reid_out)
            r_emb.input(self.reid_search, [reid_state, r_emb], reid_out)

            c_run.click(self.compare, [c_img, c_keys], c_cols + c_pics + c_texts)
            demo.unload(self.close_session)
        return demo


def launch(cfg: dict) -> None:
    LOGGER.setLevel(logging.ERROR)  # bỏ dòng cảnh báo Ultralytics lặp lại ở mỗi khung hình video
    demo = App(cfg).build()
    theme = gr.themes.Default(primary_hue="blue", neutral_hue="slate", radius_size="sm",
                              font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"])
    demo.queue().launch(server_name="127.0.0.1", server_port=cfg["server_port"], inbrowser=cfg["open_browser"],
                        allowed_paths=[str(REPORTS_APP_DIR)], theme=theme, css_paths=[STYLE_FILE], js=FORCE_LIGHT,
                        footer_links=[], show_error=True, share=False)
