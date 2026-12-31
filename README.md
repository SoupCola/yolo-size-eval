# size-eval

按**目标相对尺寸分档**的检测精度评估，对 YOLOv5 零侵入。

## 1. 做什么 / 不做什么

- 做什么：把检测结果按 GT 的相对尺寸（`sqrt(w·h) / 原图长边 × 100%`，原图像素）分档，统计每档的
  P / R / mAP50 / mAP50-95，默认五档 `<0.625% | 0.625–1.25% | 1.25–2.5% | 2.5–7.5% | ≥7.5%`，另加一行 `all`
  （必须与整体指标逐位相等，自检）和一张「档 × 类别」表。入档口径与 COCO `APsmall/medium/large` 一致。
- 不做：不改 yolov5 / opt-system 任何源码；不接入 `sahi_val.py`；不做推理和 NMS（模式 A 读现成 cache，
  模式 B 用 val.py 自己的 NMS 结果）；不做 AR、R@conf 等其他指标。

入档口径：GT 按自身尺寸入档；预测匹配到档外 GT → 忽略；未匹配的预测自身在档内 → 计 FP，在档外 → 忽略。
TP/FP 匹配与 yolov5 `process_batch` 逐行同款，P/R/mAP 直接调用 yolov5 `ap_per_class`（P/R 取 max-F1 点）。

## 2. 组成

单文件 `size_eval.py` = 核心 `SizeEvaluator` + 两个入口：

- **模式 A（cache）**：读 opt-system 的 eval cache（每图 `gt` / `pred` / 原图 `w,h`，原图像素坐标），不跑模型。
- **模式 B（val.py 回调）**：注册 yolov5 官方回调 `on_val_batch_end`，其余参数原样透传 `val.py`。

## 3. 目录结构

```
size-eval/
├── size_eval.py              唯一源码：核心 + 模式 A + 模式 B（放 GitHub 就这一个文件）
├── tests/test_size_eval.py   合成数据单元测试，纯 assert，不依赖 pytest
├── AGENTS.md                 给 AI / 开发者的项目说明、口径、进度
├── BUGS.md                   踩坑记录
├── README.md                 本文
└── tmp/                      临时文件（git 忽略）
```

## 4. 如何使用

前提：在 yolov5/ 目录内运行（或 `PYTHONPATH=/path/to/yolov5`），能 `import utils.metrics`。

获取：`git clone git@github.com:SoupCola/yolo-size-eval.git`（或 `https://github.com/SoupCola/yolo-size-eval.git`）。

**模式 A —— 接 opt-system 流水线，产物与 eval_suite 报告并排：**

```bash
cd /root/opt-system
PYTHONPATH=/root/yolov5 python tools/size_eval.py --cache caches/E3_nms035.json --out reports
# → reports/E3_nms035_size_metrics.json + .md，控制台打两张表
# 若 reports/E3_nms035_metrics.json（eval_suite 产物）存在，自动核对 all 行 == eval_suite overall
```

**模式 B —— 干净 yolov5 clone，零修改：**

```bash
cd yolov5 && python size_eval.py --weights best.pt --data data/x.yaml --imgsz 960 --device cpu
# val.py 自表之后多打两张表 → runs/val/expN/size_metrics.json + .md
# 自动核对 all 行 == val.py 自表的 P/R/mAP50/mAP50-95
```

改分档：`--bins 0,0.625,1.25,2.5,7.5`（左闭右开，末档到 ∞）。模式 A 还可 `--tag <名>`、`--out <目录>`。

批量（接 opt-system 时对全部 cache 串行跑，0.5 核约 1.5 分钟/个）：

```bash
cd /root/opt-system && export PYTHONPATH=/root/yolov5 OMP_NUM_THREADS=1
for c in caches/*.json; do python tools/size_eval.py --cache "$c" --out reports; done > logs/size_eval_batch.log 2>&1 &
```

跑测试：

```bash
cd size-eval && ../yolov5/.venv/bin/python tests/test_size_eval.py   # 或 YOLOV5_DIR=/path/to/yolov5
```
