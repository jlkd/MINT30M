# MINT-Light / MINT-30M · 本地评测工作副本

> **方法不是我提出的。** 本仓库是 MINT 官方代码的工作副本，用于在本机跑通轻量版本（MINT-Light / 30M）
> 的 LIBERO 评测。模型、tokenizer 与训练配方均来自原作者；上游 README 原文见
> [`README_upstream.md`](README_upstream.md)。论文 arXiv:2602.08602 ｜ 许可证 MIT。

## 这个仓库是什么

- 上游 MINT 代码 + 我加的 `eval_runtime/`（LIBERO 顺序评测运行时）与 `BACKUP_PROVENANCE.md`（来源与快照说明）；
- **不含**已下载的 policy / tokenizer 权重、LIBERO 数据集与生成结果；
- 同一套评测协议与断点续评逻辑的完整实现、以及 MINT-4B 的逐回合结果，在 [`mint-eval`](../mint-eval) 仓库；
  本仓库不重复贴数字，避免两份记录漂移。

## 跑法

```bash
# 依赖 mint-eval 的 .venv（已装 torch / hf-libero / LeRobot）
python eval_runtime/eval_mint_light_libero.py \
  --output-dir outputs/mint_light_1x40 \
  --episodes-per-task 1 --record-first-task-per-suite
```

脚本会读取已有记录并从断点继续，不会覆盖已完成的回合。

## 状态

轻量版本的评测仍处于小样本阶段（每任务 1 回合的冒烟级），**不构成与论文的性能对比**。
需要正式数字时请引用 `mint-eval` 的 1800 回合报告，并注意那份报告本身也未跑满 2000 回合。

## 许可

上游 MIT；本仓库新增脚本同许可。本仓库不代表原作者对任何本地结果的认可。
