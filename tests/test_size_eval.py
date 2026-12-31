#!/usr/bin/env python3
"""size_eval.py 单元测试（合成数据，已知答案）。不依赖 pytest：

    cd size-eval && ../yolov5/.venv/bin/python tests/test_size_eval.py

需要能 import yolov5 的 utils.metrics：默认取 ../yolov5，可用环境变量 YOLOV5_DIR 覆盖。
"""

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
YOLOV5_DIR = Path(os.environ.get("YOLOV5_DIR", HERE.parent.parent / "yolov5"))
sys.path.insert(0, str(YOLOV5_DIR))  # 让 `import utils` 命中 yolov5/utils
sys.path.insert(0, str(HERE.parent))

import size_eval as se  # noqa: E402
from utils.metrics import ap_per_class, box_iou  # noqa: E402

BINS = se.parse_bins(se.DEFAULT_BINS)
NAMES = {0: "person", 1: "vehicle"}
TMP = HERE.parent / "tmp"
KEYS = ("P", "R", "mAP50", "mAP50-95")


def box(cx, cy, side):
    """正方形框 [x1, y1, x2, y2]。"""
    h = side / 2
    return [cx - h, cy - h, cx + h, cy + h]


def toy_image():
    """1000x1000 的图：相对尺寸 = 边长/10 (%)。

    g0 vehicle 100px -> 10% -> 档 4；g1 vehicle 50px -> 5% -> 档 3
    p0 72px (7.2%, 档 3) 套在 g0 里，IoU=0.5184 -> 档 3 里忽略，档 4 里 TP
    p1 48px (4.8%, 档 3) 套在 g1 里，IoU=0.9216 -> 档 3 TP
    p2 30px (3%, 档 3) 无 GT -> 档 3 FP；档 4 忽略
    p3 300px (30%, 档 4) 无 GT -> 档 4 FP；档 3 忽略
    """
    gt = np.array([[1, *box(500, 500, 100)], [1, *box(200, 800, 50)]], np.float32)
    pred = np.array([[*box(500, 500, 72), 0.9, 1], [*box(200, 800, 48), 0.8, 1],
                     [*box(900, 100, 30), 0.7, 1], [*box(100, 100, 300), 0.6, 1]], np.float32)
    return gt, pred


def evaluator():
    return se.SizeEvaluator(BINS, NAMES, ap_per_class, box_iou)


def close(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"{a} != {b}"


def metrics_of(images):
    """参照值：逐图 process_batch 再拼 stats 跑 ap_per_class——与 val.py 完全相同的做法。
    images: [(gt(n,5), pred(m,6)), ...]；无 GT 时返回 None。"""
    stats = []
    for gt, pred in images:
        correct = se.process_batch(pred, gt, se.IOUV, box_iou) if len(gt) else np.zeros((len(pred), 10), bool)
        stats.append((correct, pred[:, 4], pred[:, 5], gt[:, 0]))
    if not any(len(s[3]) for s in stats):
        return None
    tp, fp, p, r, f1, ap, ap_class = ap_per_class(*(np.concatenate(x, 0) for x in zip(*stats)), plot=False, names=NAMES)
    return {"P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean(1).mean())}


def assert_row(row, images, images_count=None):
    """某一档的结果 == 对「预期保留的 GT/预测子集」逐图直接评估。"""
    exp = metrics_of(images)
    for k in KEYS:
        assert row[k] is not None and exp is not None, (k, row)
        close(row[k], exp[k])
    assert row["instances"] == sum(len(g) for g, _ in images), row
    assert row["n_pred_kept"] == sum(len(p) for _, p in images), row
    if images_count is not None:
        assert row["images"] == images_count, row


# ---------------------------------------------------------------- 尺寸与分档
def test_rel_side_uses_long_side():
    close(float(se.rel_side([[0, 0, 10, 40]], 1000, 500)[0]), 2.0)  # sqrt(400)/1000*100
    close(float(se.rel_side([[0, 0, 10, 10]], 500, 1000)[0]), 1.0)  # 长边是高
    assert se.rel_side(np.zeros((0, 4)), 1000, 1000).shape == (0,)


def test_bins_left_closed_right_open():
    idx = se.bin_index([0, 0.6249, 0.625, 1.25, 2.5, 7.5, 100], BINS)
    assert idx.tolist() == [0, 0, 1, 2, 3, 4, 4], idx
    labels = [se.bucket_label(BINS, b) for b in range(5)]
    assert labels == ["<0.625%", "0.625-1.25%", "1.25-2.5%", "2.5-7.5%", ">=7.5%"], labels
    assert BINS[-1] == float("inf")


def test_parse_bins_validation():
    assert se.parse_bins("0,1") == [0.0, 1.0, float("inf")]
    assert se.parse_bins([0, 2, 4]) == [0.0, 2.0, 4.0, float("inf")]
    for bad in ("1", "0,1,1", "1,0", "-1,1"):
        try:
            se.parse_bins(bad)
        except SystemExit:
            continue
        raise AssertionError(f"{bad!r} 应被判非法")


# ---------------------------------------------------------------- COCO 入档口径
def test_bucket_semantics():
    gt, pred = toy_image()
    ev = evaluator()
    ev.add_image(gt, pred, 1000, 1000)
    rows = ev.result()["buckets"]
    for r in rows[:3]:  # 这三档既无 GT 也无预测
        assert (r["instances"], r["n_pred_kept"], r["mAP50"]) == (0, 0, None), r

    # 档 3：GT 只有 g1；p0 匹配到档外 GT 被忽略，p1 TP，p2 自身在档内计 FP，p3 自身在档外被忽略
    assert rows[3]["label"] == "size_rel:2.5-7.5%" and rows[3]["n_pred_kept"] == 2, rows[3]
    assert_row(rows[3], [(gt[1:2], pred[1:3])], images_count=1)
    assert rows[3]["mAP50-95"] > 0.89  # TP 是 p1（IoU 0.92），不是 p0

    # 档 4：GT 只有 g0；p0 虽自身在档 3，但匹配到档内 GT -> TP；p3 FP
    assert rows[4]["label"] == "size_rel:>=7.5%" and rows[4]["n_pred_kept"] == 2, rows[4]
    assert_row(rows[4], [(gt[0:1], pred[[0, 3]])], images_count=1)
    assert 0.09 < rows[4]["mAP50-95"] < 0.11  # TP 是 p0（IoU 0.518，只命中 0.5 一档）

    # all：无任何忽略，4 个预测全部参与
    assert rows[-1]["label"] == "all" and rows[-1]["n_pred_kept"] == 4, rows[-1]
    assert_row(rows[-1], [(gt, pred)], images_count=1)
    assert set(rows[3]["per_class"]) == {"vehicle"} and rows[3]["per_class"]["vehicle"]["instances"] == 1


def test_unmatched_in_bucket_counts_as_fp():
    gt, pred = toy_image()
    ev = evaluator()
    ev.add_image(np.zeros((0, 5), np.float32), pred[2:3], 1000, 1000)  # 只有 p2，没有 GT
    b3 = ev.result()["buckets"][3]
    assert (b3["instances"], b3["n_pred_kept"], b3["mAP50"]) == (0, 1, None)  # 留下计 FP，但无 GT 时 mAP 无定义
    ev = evaluator()
    ev.add_image(gt[1:2], pred[2:3], 1000, 1000)  # g1 + 无关的 p2：R=0
    b3 = ev.result()["buckets"][3]
    close(b3["mAP50"], 0.0)
    close(b3["R"], 0.0)


def test_wrong_class_is_not_matched():
    gt, pred = toy_image()
    pred = pred[1:2].copy()
    pred[0, 5] = 0  # 同位置、同尺寸，但类别错
    ev = evaluator()
    ev.add_image(gt[1:2], pred, 1000, 1000)
    b3 = ev.result()["buckets"][3]
    assert b3["n_pred_kept"] == 1 and set(b3["per_class"]) == {"vehicle"}  # 预测留在档内计 FP，GT 类别仍是 vehicle
    close(b3["mAP50"], 0.0)


def test_all_equals_direct_evaluation():
    """all 行 == 逐图 process_batch + ap_per_class（即 val.py 的做法），多图、多预测。"""
    gt, pred = toy_image()
    ev = evaluator()
    ev.add_image(gt, pred, 1000, 1000)
    ev.add_image(gt[0:1], pred[0:2], 1000, 1000)  # 第二张图：p1 在这里没有 GT 可配 -> FP
    ev.add_image(np.zeros((0, 5), np.float32), pred[3:4], 1000, 1000)  # 第三张：无 GT
    al = ev.result()["buckets"][-1]
    assert_row(al, [(gt, pred), (gt[0:1], pred[0:2]), (np.zeros((0, 5), np.float32), pred[3:4])], images_count=2)
    assert al["instances"] == 3


def test_inline_process_batch_matches_yolov5():
    """旧 master 的 utils.metrics 里有 process_batch；能导入就逐元素对照，导不进来（新 master）则跳过。"""
    try:
        from utils.metrics import process_batch as ref  # noqa: F401
    except ImportError:
        print("  (skipped: this yolov5 has no utils.metrics.process_batch)")
        return
    gt, pred = toy_image()
    a = se.process_batch(pred, gt, se.IOUV, box_iou)
    b = np.asarray(ref(torch.as_tensor(pred), torch.as_tensor(gt), se.IOUV))
    assert (a == b).all(), "内置 process_batch 与 yolov5 不一致"


def test_empty_inputs_do_not_crash():
    ev = evaluator()
    ev.add_image(np.zeros((0, 5)), np.zeros((0, 6)), 1000, 1000)
    ev.add_image(np.array([[0, *box(500, 500, 12)]], np.float32), np.zeros((0, 6)), 1000, 1000)
    rows = ev.result()["buckets"]
    assert ev.n_files == 2
    assert rows[1]["instances"] == 1 and rows[1]["images"] == 1 and rows[1]["n_pred_kept"] == 0
    assert rows[-1]["mAP50"] == 0.0  # 有 GT 无预测 -> mAP 为 0，而不是 None


# ---------------------------------------------------------------- 输出与 CLI
def test_markdown_and_split_argv():
    gt, pred = toy_image()
    ev = evaluator()
    ev.add_image(gt, pred, 1000, 1000)
    res = ev.result()
    res["meta"] = {"tag": "toy", "check_all_vs_eval_suite": "OK"}
    md = se.to_markdown(res)
    for s in ("| size_rel:<0.625% |", "| size_rel:>=7.5% |", "| all |", "| vehicle |", "自检 all_vs_eval_suite：OK"):
        assert s in md, s
    ours, rest = se.split_argv(["--weights", "a.pt", "b.pt", "--imgsz", "960", "--bins", "0,1,2", "--tag=x"])
    assert ours == {"--bins": "0,1,2", "--tag": "x"} and rest == ["--weights", "a.pt", "b.pt", "--imgsz", "960"]
    c = se.check_against(res["buckets"][-1], {"mAP50": res["buckets"][-1]["mAP50"], "mAP50_95": 0.0})
    assert c.startswith("MISMATCH"), c
    c = se.check_against(res["buckets"][-1], {"mAP50": res["buckets"][-1]["mAP50"], "mAP50_95": res["buckets"][-1]["mAP50-95"],
                                              "P": res["buckets"][-1]["P"], "R": res["buckets"][-1]["R"]})
    assert c.startswith("OK"), c


def test_cache_mode_end_to_end():
    TMP.mkdir(exist_ok=True)
    gt, pred = toy_image()
    cache = TMP / "toy_cache.json"
    cache.write_text(json.dumps({
        "meta": {"weights": "toy.pt", "names": {"0": "person", "1": "vehicle"}, "imgsz": 640, "iou_nms": 0.35},
        "images": [{"file": "a.jpg", "w": 1000, "h": 1000, "gt": gt.tolist(), "pred": pred.tolist()}],
    }))
    out = TMP / "out"
    se.run_cache({"--cache": str(cache), "--out": str(out), "--tag": "toy"})
    jp, mp = out / "toy_size_metrics.json", out / "toy_size_metrics.md"
    assert jp.exists() and mp.exists()
    saved = json.loads(jp.read_text())
    assert_row(saved["buckets"][-1], [(gt, pred)], images_count=1)
    assert saved["meta"]["check_all_vs_eval_suite"].startswith("skipped")
    assert saved["meta"]["n_images"] == 1 and saved["meta"]["bins"] == BINS


def tests():
    return [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


if __name__ == "__main__":
    failed = 0
    for t in tests():
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests()) - failed}/{len(tests())} passed")
    sys.exit(1 if failed else 0)
