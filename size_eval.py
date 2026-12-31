#!/usr/bin/env python3
"""size_eval.py —— 按目标相对尺寸分档的检测精度评估，对 YOLOv5 零侵入。

相对尺寸 = sqrt(w * h) / max(W, H) * 100%
    w, h  : 标注框在原图上的像素（归一化标注 × 原图宽高）
    W, H  : 原图文件尺寸（不是 letterbox / 推理尺寸）
默认分档（左闭右开）：[0, 0.625) [0.625, 1.25) [1.25, 2.5) [2.5, 7.5) [7.5, inf)

入档口径（与 COCO APsmall / APmedium / APlarge 一致）：
    * GT 按自身相对尺寸入档，决定该档的 Instances 与召回分母；
    * 预测匹配到档外 GT -> 忽略（既不算 TP 也不算 FP）；
    * 未匹配任何 GT 的预测：自身尺寸落在档内 -> 计 FP，落在档外 -> 忽略。
TP/FP 匹配与 yolov5 的 process_batch 逐行同款，P/R/mAP 直接调用 yolov5 的 ap_per_class
（P/R 取 max-F1 点），所以 "all" 行与 val.py / eval_suite 的整体指标逐位相等。

两种用法（需在 yolov5/ 目录内运行，或 PYTHONPATH 指向 yolov5）：
    模式 A：读 eval cache（每图 gt / pred / 原图宽高，原图像素坐标）
        python size_eval.py --cache /root/opt-system/caches/E3_nms035.json [--out reports] [--tag E3_nms035]
    模式 B：包一层 val.py，其余参数原样透传，不改一行源码
        python size_eval.py --weights best.pt --data data/x.yaml --imgsz 960
产物：模式 A 写 <out>/<tag>_size_metrics.{json,md}；模式 B 写 <save_dir>/size_metrics.{json,md}
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_BINS = "0,0.625,1.25,2.5,7.5"
LABEL_PREFIX = "size_rel"
IOUV = torch.linspace(0.5, 0.95, 10)  # 与 val.py 相同的 10 个 IoU 阈值
TOL = 1e-4  # 交叉核对容差


# ---------------------------------------------------------------- yolov5 依赖
def _import_yolov5():
    try:
        from utils.metrics import ap_per_class, box_iou
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "找不到 yolov5 的 utils.metrics：请在 yolov5/ 目录内运行，或设置 PYTHONPATH=/path/to/yolov5"
        ) from e
    return ap_per_class, box_iou


def process_batch(detections, labels, iouv, box_iou):
    """与 yolov5 utils/metrics.py 的 process_batch 逐行同款（最新 master 把它挪进了 val.py，这里内置一份）。"""
    detections = torch.as_tensor(detections, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


# ---------------------------------------------------------------- 尺寸与分档
def rel_side(boxes_xyxy, w0, h0):
    """sqrt(w*h)/max(W,H)*100。boxes 为原图像素 xyxy，可为空 (0,4)。"""
    boxes_xyxy = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
    w = np.clip(boxes_xyxy[:, 2] - boxes_xyxy[:, 0], 0, None)
    h = np.clip(boxes_xyxy[:, 3] - boxes_xyxy[:, 1], 0, None)
    return np.sqrt(w * h) / max(int(w0), int(h0)) * 100.0


def parse_bins(s):
    """'0,0.625,1.25,2.5,7.5' -> [0, 0.625, 1.25, 2.5, 7.5, inf]；也可传 list/tuple。"""
    vals = [float(v) for v in (s.split(",") if isinstance(s, str) else s)]
    if len(vals) < 2 or vals[0] < 0 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise SystemExit(f"--bins 非法：{s!r}（至少两个边界、严格递增、首个 >= 0）")
    return vals + [float("inf")]


def bin_index(values, bins):
    """左闭右开：返回每个值所在的档下标（bins 已含末尾 inf）。"""
    return np.searchsorted(np.asarray(bins[1:-1], np.float64), np.asarray(values, np.float64), side="right")


def bucket_label(bins, b):
    lo, hi = bins[b], bins[b + 1]
    if b == 0 and lo == 0:
        return f"<{hi:g}%"
    if hi == float("inf"):
        return f">={lo:g}%"
    return f"{lo:g}-{hi:g}%"


# ---------------------------------------------------------------- 评估器
class SizeEvaluator:
    """逐图累积 GT / 预测（原图像素坐标），按相对尺寸分档统计 COCO 口径指标。下标 nb 为 "all"。"""

    def __init__(self, bins, names=None, ap_per_class=None, box_iou=None, iouv=IOUV):
        self.bins = list(bins)
        self.nb = len(self.bins) - 1
        self.names = {int(k): v for k, v in (names or {}).items()}
        self.iouv = iouv
        if ap_per_class is None or box_iou is None:
            ap_per_class, box_iou = _import_yolov5()
        self.ap_per_class, self.box_iou = ap_per_class, box_iou
        self.stats = [[] for _ in range(self.nb + 1)]  # 每档 [(correct, conf, pcls, tcls), ...]
        self.n_gt = [0] * (self.nb + 1)
        self.n_img = [0] * (self.nb + 1)  # 含 >= 1 个该档 GT 的图数
        self.n_files = 0

    def _match(self, pred_t, gt):
        if len(gt) == 0:
            return np.zeros((len(pred_t), len(self.iouv)), bool)
        return process_batch(pred_t, gt, self.iouv, self.box_iou)

    def add_image(self, gt, pred, w0, h0):
        """gt: (n,5) [cls,x1,y1,x2,y2]；pred: (m,6) [x1,y1,x2,y2,conf,cls]；均为原图像素，w0/h0 为原图宽高。"""
        gt = np.asarray(gt, np.float32).reshape(-1, 5)
        pred = np.asarray(pred, np.float32).reshape(-1, 6)
        self.n_files += 1
        gb = bin_index(rel_side(gt[:, 1:5], w0, h0), self.bins) if len(gt) else np.zeros(0, int)
        pb = bin_index(rel_side(pred[:, :4], w0, h0), self.bins) if len(pred) else np.zeros(0, int)
        for b in range(self.nb):
            self._add(b, gt, pred, gb == b, pb == b)
        self._add(self.nb, gt, pred, np.ones(len(gt), bool), np.ones(len(pred), bool))  # all：全档，无忽略

    def _add(self, b, gt, pred, in_g, in_p):
        gin, gout = gt[in_g], gt[~in_g]
        self.n_gt[b] += len(gin)
        self.n_img[b] += int(len(gin) > 0)
        if len(pred) == 0:
            if len(gin):
                self.stats[b].append((np.zeros((0, len(self.iouv)), bool), np.zeros(0), np.zeros(0), gin[:, 0]))
            return
        pred_t = torch.as_tensor(pred, dtype=torch.float32)
        correct = self._match(pred_t, gin)  # (m,10)：行=预测，列=IoU 档
        claim_in = correct.any(1)  # 匹配到档内 GT 的预测
        rest = ~claim_in
        ign = np.zeros(len(pred), bool)
        if len(gout) and rest.any():
            ign[rest] = self._match(pred_t[rest], gout).any(1)  # 匹配到档外 GT -> 忽略
        ign |= rest & ~in_p  # 没匹配上且自身在档外 -> 忽略；自身在档内 -> 留下计 FP
        keep = ~ign
        self.stats[b].append((correct[keep], pred[keep, 4], pred[keep, 5], gin[:, 0]))

    def result(self):
        return {"bins": self.bins, "n_files": self.n_files, "buckets": [self._summarize(b) for b in range(self.nb + 1)]}

    def _summarize(self, b):
        is_all = b == self.nb
        row = {
            "label": "all" if is_all else f"{LABEL_PREFIX}:{bucket_label(self.bins, b)}",
            "range": None if is_all else [self.bins[b], self.bins[b + 1]],
            "images": self.n_img[b],
            "instances": self.n_gt[b],
            "n_pred_kept": int(sum(len(s[1]) for s in self.stats[b])),
            "P": None,
            "R": None,
            "mAP50": None,
            "mAP50-95": None,
            "per_class": {},
        }
        if not self.stats[b]:
            return row
        tp, conf, pcls, tcls = (np.concatenate(x, 0) for x in zip(*self.stats[b]))
        if len(tcls) == 0:  # 该档没有 GT：ap_per_class 无定义
            return row
        tp, fp, p, r, f1, ap, ap_class = self.ap_per_class(tp, conf, pcls, tcls, plot=False, names=self.names)
        row.update({"P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean(1).mean())})
        for ci, c in enumerate(ap_class):
            row["per_class"][self.names.get(int(c), str(int(c)))] = {
                "class_id": int(c),
                "instances": int((tcls == c).sum()),
                "P": float(p[ci]),
                "R": float(r[ci]),
                "mAP50": float(ap[ci, 0]),
                "mAP50-95": float(ap[ci].mean()),
            }
        return row


# ---------------------------------------------------------------- 输出
def _num(v, w=7, p=3):
    return f"{v:>{w}.{p}f}" if v is not None else "-".rjust(w)


def _md(v):
    return "-" if v is None else f"{v:.4f}"


def class_names(result):
    """类别名顺序：优先 names 的 id 顺序，否则按首次出现顺序。"""
    seen = []
    for row in result["buckets"]:
        for k in row["per_class"]:
            if k not in seen:
                seen.append(k)
    return sorted(seen, key=lambda k: (result["buckets"][-1]["per_class"].get(k, {}).get("class_id", 0), k))


def format_table(result):
    head = f"{'Bucket':>22s}{'Images':>8s}{'Instances':>11s}{'P':>8s}{'R':>8s}{'mAP50':>8s}{'mAP50-95':>9s}"
    lines = [head]
    for row in result["buckets"]:
        lines.append(
            f"{row['label']:>22s}{row['images']:>8d}{row['instances']:>11d}{_num(row['P'])}{_num(row['R'])}{_num(row['mAP50'])}{_num(row['mAP50-95'])}"
        )
    return "\n".join(lines)


def format_class_table(result):
    head = f"{'Bucket':>22s}{'Class':>12s}{'Instances':>11s}{'P':>8s}{'R':>8s}{'mAP50':>8s}{'mAP50-95':>9s}"
    lines = [head]
    for row in result["buckets"]:
        for name in class_names(result):
            pc = row["per_class"].get(name)
            if pc is None:
                continue
            lines.append(
                f"{row['label']:>22s}{name:>12s}{pc['instances']:>11d}{_num(pc['P'])}{_num(pc['R'])}{_num(pc['mAP50'])}{_num(pc['mAP50-95'])}"
            )
    return "\n".join(lines)


def to_markdown(result):
    meta = result.get("meta", {})
    checks = {k: v for k, v in meta.items() if k.startswith("check_")}
    lines = [
        f"## 相对尺寸分档精度 — {meta.get('tag') or meta.get('weights') or ''}",
        "",
        f"- 口径：COCO APsmall 式入档；相对尺寸 = √(w·h) / max(W,H) × 100%（原图像素）；分档 "
        + "、".join(bucket_label(result["bins"], b) for b in range(len(result["bins"]) - 1)),
        f"- 来源：`{meta.get('cache') or meta.get('data') or ''}`，权重 `{meta.get('weights') or ''}`，{meta.get('n_images', '?')} 张图",
        *(f"- 自检 {k[6:]}：{v}" for k, v in checks.items()),
        "",
        "| 档 | 图数 | GT 数 | P | R | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|---|---|",
        *(f"| {r['label']} | {r['images']} | {r['instances']} | {_md(r['P'])} | {_md(r['R'])} | {_md(r['mAP50'])} | {_md(r['mAP50-95'])} |"
          for r in result["buckets"]),
        "",
        "| 档 | 类别 | GT 数 | P | R | mAP50 | mAP50-95 |",
        "|---|---|---|---|---|---|---|",
        *(f"| {r['label']} | {n} | {pc['instances']} | {_md(pc['P'])} | {_md(pc['R'])} | {_md(pc['mAP50'])} | {_md(pc['mAP50-95'])} |"
          for r in result["buckets"] for n in class_names(result) for pc in [r["per_class"].get(n)] if pc),
        "",
    ]
    return "\n".join(lines)


def save(result, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    jp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(to_markdown(result), encoding="utf-8")
    return jp, mp


def _diff(all_row, ref, keys):
    """逐项比较；返回 None 表示一致，否则返回差异描述。"""
    bad = []
    for k in keys:
        rk = ref.get(k, ref.get(k.replace("-", "_")))
        if rk is None or all_row.get(k) is None or abs(float(rk) - float(all_row[k])) > TOL:
            bad.append(f"{k}: ours={all_row.get(k)} ref={rk}")
    return None if not bad else "; ".join(bad)


def check_against(all_row, ref):
    """ref 为 dict（overall 指标）或 json 路径（eval_suite 产物）。"""
    if isinstance(ref, (str, Path)):
        p = Path(ref)
        if not p.exists():
            return f"skipped（{p.name} 不存在）"
        try:
            ref = json.loads(p.read_text())["groups"]["overall"]
        except Exception as e:  # pragma: no cover
            return f"skipped（读 {p.name} 失败：{e}）"
    if not ref:
        return "skipped（无参照）"
    bad = _diff(all_row, ref, ("mAP50", "mAP50-95", "P", "R"))
    return "OK（all 行与参照逐项一致）" if bad is None else f"MISMATCH：{bad}"


def report(result, title):
    meta = result.get("meta", {})
    print(f"\n{title}")
    for k in ("cache", "weights", "data", "imgsz", "conf", "conf_thres", "iou_nms", "iou_thres"):
        if meta.get(k) is not None:
            print(f"  {k}: {meta[k]}")
    print(f"  images: {meta.get('n_images')}  bins: {[b for b in result['bins'][:-1]]}")
    print("\n[按相对尺寸分档]")
    print(format_table(result))
    print("\n[档 × 类别]")
    print(format_class_table(result))
    for k, v in meta.items():
        if k.startswith("check_"):
            print(f"  自检 {k[6:]}: {v}")


# ---------------------------------------------------------------- 模式 A：读 cache
def run_cache(ours):
    ap_per_class, box_iou = _import_yolov5()
    cache = Path(ours["--cache"])
    bins = parse_bins(ours.get("--bins") or DEFAULT_BINS)
    tag = ours.get("--tag") or cache.stem
    out = Path(ours.get("--out") or "reports")

    d = json.loads(cache.read_text())
    src_meta = d.get("meta", {})
    names = {int(k): v for k, v in (src_meta.get("names") or {}).items()}
    ev = SizeEvaluator(bins, names, ap_per_class, box_iou)
    t0 = time.time()
    for r in d["images"]:
        ev.add_image(
            np.asarray(r["gt"], np.float32).reshape(-1, 5),
            np.asarray(r["pred"], np.float32).reshape(-1, 6),
            r["w"],
            r["h"],
        )
    result = ev.result()
    result["meta"] = {
        "mode": "cache",
        "tag": tag,
        "cache": str(cache),
        "weights": src_meta.get("weights"),
        "data": src_meta.get("data"),
        "imgsz": src_meta.get("imgsz"),
        "conf": src_meta.get("conf"),
        "iou_nms": src_meta.get("iou_nms"),
        "scheme": "coco",
        "bins": bins,
        "n_images": len(d["images"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    result["meta"]["check_all_vs_eval_suite"] = check_against(result["buckets"][-1], out / f"{tag}_metrics.json")
    report(result, f"size_eval · 相对尺寸分档（COCO 口径）· cache 模式")
    jp, mp = save(result, out, f"{tag}_size_metrics")
    print(f"  saved: {jp}\n          {mp}")
    return result


# ---------------------------------------------------------------- 模式 B：包一层 val.py
def _np(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32)


def run_val(ours, rest):
    import val as val_mod  # yolov5/val.py
    from utils.callbacks import Callbacks
    from utils.general import increment_path, scale_boxes, xywh2xyxy

    sys.argv = [sys.argv[0]] + rest  # val.parse_opt() 读 sys.argv，已剥掉我们的参数
    opt = val_mod.parse_opt()
    bins = parse_bins(ours.get("--bins") or DEFAULT_BINS)
    ev = SizeEvaluator(bins, None)
    state = {}

    def on_image_end(pred, predn, path, names, im):
        state.setdefault("names", names)

    def on_batch_end(batch_i, im, targets, paths, shapes, preds):
        for si, pred in enumerate(preds):
            shape0, ratio_pad = shapes[si][0], shapes[si][1]
            labels = _np(targets[targets[:, 0] == si, 1:])  # (n,5) cls,xywh，推理图像素（val.py 已乘过 width/height）
            pred = _np(pred)[:, :6].reshape(-1, 6)  # (m,6) xyxy,conf,cls，推理图像素
            if len(pred):
                box = torch.as_tensor(pred[:, :4], dtype=torch.float32)
                scale_boxes(im[si].shape[1:], box, shape0, ratio_pad)  # 与 val.py 相同的映射：推理图 -> 原图
                pred = np.concatenate([_np(box), pred[:, 4:6]], 1)
            else:
                pred = np.zeros((0, 6), np.float32)
            if len(labels):
                box = xywh2xyxy(torch.as_tensor(labels[:, 1:5], dtype=torch.float32))
                scale_boxes(im[si].shape[1:], box, shape0, ratio_pad)
                gt = np.concatenate([labels[:, :1], _np(box)], 1)
            else:
                gt = np.zeros((0, 5), np.float32)
            ev.add_image(gt, pred, int(shape0[1]), int(shape0[0]))  # (w0, h0)

    def on_val_end(nt, tp, fp, p, r, f1, ap, ap50, ap_class, confusion_matrix):
        state["val_all"] = {"P": float(p.mean()), "R": float(r.mean()), "mAP50": float(ap50.mean()), "mAP50-95": float(ap.mean())}

    cb = Callbacks()
    for hook, fn in (("on_val_image_end", on_image_end), ("on_val_batch_end", on_batch_end), ("on_val_end", on_val_end)):
        cb.register_action(hook, name="size_eval", callback=fn)  # 新旧 master 的 Callbacks 都只有 register_action
    orig_run = val_mod.run

    def run_with_size_eval(**kw):
        # 与 val.run() 开头同一公式、mkdir=False：必须在 orig_run 之前算，否则目录已存在会被 increment 成 exp2
        save_dir = increment_path(Path(kw.get("project") or "runs/val") / kw.get("name", "exp"),
                                  exist_ok=kw.get("exist_ok", False) or kw.get("task", "val") == "test", mkdir=False)
        res = orig_run(**kw, callbacks=cb)
        ev.names = {int(k): v for k, v in (state.get("names") or {}).items()}
        result = ev.result()
        result["meta"] = {
            "mode": "val.py",
            "weights": kw.get("weights"),
            "data": kw.get("data"),
            "imgsz": kw.get("imgsz"),
            "conf_thres": kw.get("conf_thres"),
            "iou_thres": kw.get("iou_thres"),
            "max_det": kw.get("max_det"),
            "scheme": "coco",
            "bins": bins,
            "n_images": ev.n_files,
            "val_all": state.get("val_all"),
        }
        result["meta"]["check_all_vs_val"] = check_against(result["buckets"][-1], state.get("val_all"))
        report(result, "size_eval · 相对尺寸分档（COCO 口径）· val.py 回调模式")
        jp, mp = save(result, save_dir, "size_metrics")
        print(f"  saved: {jp}\n          {mp}")
        return res

    val_mod.run = run_with_size_eval  # val.main() 调 run(**vars(opt)) 时会走到这里
    try:
        val_mod.main(opt)
    finally:
        val_mod.run = orig_run


# ---------------------------------------------------------------- CLI
OUR_OPTS = ("--cache", "--bins", "--out", "--tag")


def split_argv(argv):
    """把 --cache/--bins/--out/--tag 从 argv 里剥出来，其余原样留给 val.py（支持 --k=v 与 --k v）。"""
    ours, rest, i = {}, [], 0
    while i < len(argv):
        key, eq, val = argv[i].partition("=")
        if key in OUR_OPTS:
            if not eq:
                i += 1
                if i >= len(argv):
                    raise SystemExit(f"{key} 需要一个值")
                val = argv[i]
            ours[key] = val
        else:
            rest.append(argv[i])
        i += 1
    return ours, rest


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ours, rest = split_argv(argv)
    if ours.get("--cache"):
        run_cache(ours)
    elif rest:
        run_val(ours, rest)
    else:
        print(__doc__.split("\n\n两种用法")[0])
        print(__doc__.split("\n\n两种用法")[1])
        raise SystemExit(2)


if __name__ == "__main__":
    main()
