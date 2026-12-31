# size-eval · 项目说明（给 AI 和开发者）

## 目标

给无人机视角 person / vehicle 检测项目补一组「按目标相对尺寸分档」的精度指标，能接进现有
opt-system 流水线，也能作为单文件放进任意 yolov5 clone 使用。口径与边界见 README，由 grill 会话定稿：

- 相对尺寸 = sqrt(w·h) / max(W,H) × 100%，w/h 为标注框原图像素，W/H 为原图文件尺寸。
- 五档左闭右开 `[0,0.625) [0.625,1.25) [1.25,2.5) [2.5,7.5) [7.5,∞)`，`--bins` 可改。
- 入档口径 = COCO APsmall（GT 入档；匹配到档外 GT 的预测忽略；未匹配预测按自身尺寸定 FP/忽略）。
- 输出列与现有报告一致：图数 / GT 数 / P / R / mAP50 / mAP50-95 + `all` 自检行 + 档×类别表。
- 产物：模式 A `reports/<tag>_size_metrics.{json,md}`；模式 B `<save_dir>/size_metrics.{json,md}`。
- eval_suite.py / run_plan.py 一行不改；sahi_val.py 不接；不做 AR、R@conf。

## 进度

- [x] `size_eval.py` 核心 + 模式 A（cache）+ 模式 B（val.py 回调）
- [x] `tests/test_size_eval.py` 11/11（本地 yolov5 最新 master，torch 2.14 / numpy 1.26）
- [ ] 服务器验证（AutoDL，无卡 0.5 核）：模式 A 全量 val 1957 跑 `E3_nms035`、`champion_val960`；
      模式 B 20 张子集 CPU 冒烟（核对 all 行 == val.py 自表）；其余 18 个 cache 后台 nohup
- [ ] 推 GitHub（用户操作；仓库 = 本目录）

## 技术栈（锁定）

- Python ≥ 3.9，只依赖 yolov5 自带的 `torch` / `numpy` 和 `utils.metrics`（`ap_per_class`、`box_iou`）。
- 已验证组合：本地 torch 2.14.1 + numpy 1.26.4（yolov5 最新 master）；服务器 torch 2.12.1 + numpy 2.4.6（2025 年中 master）。
- 不依赖 pytest、seaborn、pycocotools。

## 实现依赖的关键事实

- `val.py` 回调签名：`on_val_batch_end(batch_i, im, targets, paths, shapes, preds)`；`shapes[si][0]` = (h0, w0)，
  `shapes[si][1]` = ratio_pad；**回调拿到的 `targets[:, 2:]` 已乘成推理图像素**，GT 与预测都走
  `scale_boxes(im[si].shape[1:], box, shapes[si][0], shapes[si][1])` 回原图。
- 现行 `val.parse_opt()` 无 `known` 参数 → 手动剥离 `--cache/--bins/--out/--tag` 后重写 `sys.argv` 再调它；
  用包装 `val.run` 注入 callbacks（`val.main()` 调 `run(**vars(opt))` 时命中）。
- `process_batch` 在旧 master 的 `utils/metrics.py`、最新 master 的 `val.py` → 单文件内置逐行同款实现。
- cache 格式（opt-system）：`{"meta": {..., "names": {"0": "person", ...}}, "images": [{"file", "w", "h",
  "gt": [[cls,x1,y1,x2,y2],...], "pred": [[x1,y1,x2,y2,conf,cls],...]}]}`，原图像素。
- eval_suite 产物 `reports/<tag>_metrics.json` 的 `groups["overall"]` 含 `mAP50 / mAP50_95 / P / R`，模式 A 拿它核对 `all`。

## 部署

- 服务器：`scp size_eval.py root@…:/root/opt-system/tools/`，从 `/root/opt-system` 运行并带 `PYTHONPATH=/root/yolov5`。
- 远程长任务一律 `timeout` + `OMP_NUM_THREADS=1`，跑前先 `ps` 清掉残留进程（见 BUGS.md）。
