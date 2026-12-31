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
- [x] 服务器验证（2026-12-30，AutoDL 无卡 0.5 核，共 29 分钟）：单元测试 11/11（含与 yolov5 自带 `process_batch` 逐元素对照）；
      模式 A 全量 val 1957 跑完 20 个 cache（`/root/opt-system/reports/*_size_metrics.{json,md}`，日志 `logs/size_eval_batch.stdout`）；
      模式 B 20 张子集 CPU 冒烟 `runs/val/size_eval_smoke/`，`all` 行与 val.py 自表逐位一致
- [ ] 推 GitHub（用户操作；仓库 = 本目录）
- [ ] （可选）`reports/E4_1280_bgneg_metrics.json` 是 `best.pt` 时代的陈旧报告，与现用 `best_ema.pt` cache 不符，需重跑 eval_suite

## 验证结果（val 1957 图 / 49446 GT，mAP50-95 分档）

| 模型（cache） | img | NMS | all | <0.625% | 0.625–1.25% | 1.25–2.5% | 2.5–7.5% | ≥7.5% |
|---|---|---|---|---|---|---|---|---|
| champion v5s-p2（champion_val960） | 960 | 0.7 | 0.534 | 0.107 | 0.363 | 0.528 | 0.693 | 0.788 |
| E3 1280 long（E3_nms035） | 1280 | 0.35 | **0.582** | 0.131 | 0.415 | 0.584 | 0.729 | 0.805 |
| E4 bgneg ema（E4_nms035） | 1280 | 0.35 | 0.581 | 0.137 | 0.416 | 0.583 | 0.727 | 0.808 |
| v8s-p2-nop5（cache_v8s_1280_n035） | 1280 | 0.35 | 0.567 | 0.139 | 0.440 | 0.565 | 0.711 | 0.692 |
| v8n-p2-nop5 onnx（cache_v8nop5_960_full_n035） | 960 | 0.35 | 0.518 | 0.097 | 0.355 | 0.506 | 0.674 | 0.777 |

档内 GT 数：2354 / 11200 / 18537 / 15277 / 2078。最小档 mAP50-95 只有整体水平的 1/5–1/4，是所有模型的共同短板；
960 输入的模型在最小档明显弱于 1280（0.10 vs 0.13）。自检：11 份与 eval_suite 报告逐位一致，`E4_1280_bgneg` MISMATCH 为历史报告陈旧（见 BUGS #8）。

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
