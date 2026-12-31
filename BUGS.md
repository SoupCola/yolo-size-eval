# BUGS · 踩坑记录

## 1. AutoDL 无卡模式只有 0.5 核，且 ssh 中断后远端进程不死

- 现象：无卡模式开机 `nproc` 显示 128，但 cgroup `cpu.max = 50000/100000`，实际 **0.5 核**；torch 默认开 128 线程互相踩，一个
  150 张图的小测试 300 秒跑不完。
- 根因：第一次被中断的测试进程（PID 1917）没死，在远端独占配额跑了 68 分钟，后来的进程被饿死（`pcpu 0.9%`）。
- 处理：`ps -eo pid,etime,pcpu,args | grep python` 找到后 `kill -9`；远程长任务一律
  `timeout N ssh.sh '…'` + 远端 `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` + `torch.set_num_threads(1)`。
- 顺序：先杀残留，再重跑。150 张图 26 秒即可完成，全量 1957 张约 3–5 分钟。

## 2. 现行 yolov5 `val.parse_opt()` 没有 `known` 参数

- v7.0 的 `parse_opt(known=False)` 已被移除，2025 年中 master 与最新 master 都是 `parse_opt()` 直接 `parse_args()`。
- 处理：不能靠 `parse_known_args` 透传，改为手动从 argv 剥离自有参数（`--cache/--bins/--out/--tag`，支持 `--k=v`），
  重写 `sys.argv` 后再调 `val.parse_opt()`。

## 3. `on_val_batch_end` 拿到的 `targets` 已是推理图像素，不是归一化坐标

- val.py 在 NMS 前 `targets[:, 2:] *= (width, height, width, height)`，回调在之后触发。
- 处理：GT 必须和预测一样 `xywh2xyxy` 后走 `scale_boxes(im[si].shape[1:], box, shapes[si][0], shapes[si][1])`
  回原图，不能用归一化坐标直接乘原图宽高。原图长边取 `shapes[si][0]` 的 (h0, w0)。

## 4. `process_batch` 的位置随版本漂移

- 2025 年中 master 在 `utils/metrics.py`；最新 master 挪进 `val.py`（导入 val.py 会连带要 seaborn）。
- 处理：单文件内置逐行同款实现（只依赖 `utils.metrics.box_iou`）；单元测试里能导入旧版就逐元素对照，导不进来就跳过。

## 5. 写「参照值」时不能把多张图拼成一张图算

- 把两张图的 GT / 预测拼在一起跑 `process_batch` 会允许**跨图匹配**（第二张图的 p1 配上第一张图的 g1），
  与逐图统计的 `all` 行对不上（0.995 vs 0.611）。val.py 是逐图 `process_batch` 再拼 stats。
- 处理：`tests/test_size_eval.py` 的 `metrics_of()` 逐图算再拼；`assert_row()` 对「预期保留子集」逐图算期望值。

## 6. yolov5 `compute_ap` 是 101 点插值，手算期望值不可靠

- 召回到达 1 之后再出现 FP，AP = 0.995 而不是 1.0（末尾拼接点的影响）；max-F1 点的 P 也受平滑窗口影响（0.749 而非 1.0）。
- 处理：测试期望值一律用同一个 `ap_per_class` 对「预期保留子集」算出，不手算；语义断言用结构量
  （`instances / images / n_pred_kept`）和区间（如 `0.09 < mAP50-95 < 0.11` 钉住 TP 是哪个预测）。

## 7. `Callbacks` 的注册方法叫 `register_action`，不是 `register`

- 新旧 master 的 `utils/callbacks.py` 都只有 `register_action(hook, name="", callback=None)`（`assert callable(callback)`），
  没有 `register`；首次服务器冒烟因此在 `val.parse_opt()` 之后崩掉。
- 处理：`cb.register_action(hook, name="size_eval", callback=fn)`；本地单元测试不覆盖模式 B 的注册段
  （需要真跑 val.py），所以这个坑只能在服务器冒烟里暴露——模式 B 的改动必须在服务器再冒烟一次。

## 8. 自检抓到一份陈旧报告：`reports/E4_1280_bgneg_metrics.json`

- 20 个 cache 跑完，11 份与 eval_suite 报告逐位一致，只有 `E4_1280_bgneg` MISMATCH（cache 算 0.826/0.563，报告写 0.819/0.548）。
- 查 meta：报告 11-02 08:34 生成，权重 `best.pt`；现用 cache 08:45 用 `best_ema.pt` 重生成——报告没跟着重算。`E4_nms035` 的 cache/报告都是新的，所以 OK。
- 处理：size_eval 结果与当前 cache 一致，是对的；要修的是重跑一次 eval_suite 生成新报告（用户决定）。batch 时注意：批量脚本的
  `echo` 写的是 stdout，日志文件名取决于 nohup 的重定向（本次是 `logs/size_eval_batch.stdout`，不是脚本注释里写的 `.log`）。
