# 实验归档

日常重映射用[仓库首页](../README.md)的 `roto` 命令。这里保留按问题整理的对照实验、复现入口和历史记录。只有显式运行这些入口才会选择对照算法。所有命令都从仓库根目录执行。

## 按用途查找

| 需要复查的问题 | 入口和说明 |
| --- | --- |
| 用固定二次末端权重会怎样，换初值能否消除异常 | [R3 配对试验](studies/g1-r3/README.md) 和[锁定的决策规则](studies/g1-r3/PROTOCOL.md) |
| 统一缩放、团队分段映射和 R3 的差别 | [三种 Scale 与分支策略](studies/g1-scale/README.md) |
| 手部朝向、角速度、阻尼和滤波的影响 | [手部跟踪](studies/g1-wrist-path/README.md) |
| 只替换一侧初值或固定身体的影响 | [单侧手臂重试](studies/g1-side-seed/README.md) |
| 近接动作的手部碰撞余量 | [双手接近](studies/g1-hand-clearance/README.md) |
| 原始重映射、早期质量诊断及复验 | [历史说明](docs/kinematic_quality.md)、[实验脚本](scripts/) 和[低层示例](examples/) |

`T` 是按团队文档重建的分层对照。团队实际程序和完整权重未提供。`H` 是在 R3 目标上运行相同的分层求解。两者与上游原始 ROTO 各有独立定义。

### 在当前分支运行归档方法

用独立目录存放每个实验的结果。下面的命令分别演示请求 Q40、配对重放和查阅上游兼容入口。

```bash
uv sync --locked --group quality
.venv/bin/python archive/studies/g1-r3/retarget.py walk.bvh --dataset lafan --out out/q40 --profile q40
.venv/bin/python archive/studies/g1-r3/retarget.py walk.bvh --dataset lafan --out out/paired --profile both --controls
.venv/bin/python -m roto.archive.cli --help
```

Q40 保持与 B40 相同的时钟、R3 空间目标、分支重试和复验，改变靠近末端目标时的梯度。`--controls` 追加 T 和 H。`--benchmark` 还会运行团队映射对照和按重试时间预算续算的对照。研究入口会检查受 Git 跟踪的源码是否干净。

[中文实验指南](docs/g1_start_zh.md)提供迁移后的命令。[历史首页](README-original.md)保留原文和当时的默认值。旧版 `roto one`、`roto run`、`roto parc` 和 `roto run_parc` 在当前分支需要把命令中的 `roto` 换为 `python -m roto.archive.cli`。原先的 `scripts/`、`examples/`、`studies/` 已移入 `archive/`。正式版与对照共用 `src/roto/g1/` 下的核心实现，`scale/`、`quality/` 提供共用的底层组件和检查器。

## 冻结版本索引

下列七个实验分支在发布时的提交均已进入 `wang` 的历史。分支名可以移动或清理，复现时按提交号检出。计算结果受机器、依赖、输入文件和人体模型版本影响，原始数据和实验输出不随 Git 分发。

| 发布时的来源分支 | 固定提交 | 用途 |
| --- | --- | --- |
| `codex/kinematic-quality-v1` | [343e61c](https://github.com/xjtu-wang/roto/tree/343e61cfeac5aead2c8eb43d30a6d41d3dbd171d) | 早期质量检查、诊断和局部修复 |
| `codex/g1-scale-quality` | [0c30c08](https://github.com/xjtu-wang/roto/tree/0c30c08e1edfc3fb41c86b9f1ef13ce61f04bf9f) | 三尺度对照与第一批 48 段实验 |
| `codex/g1-wrist-path` | [eea1adc](https://github.com/xjtu-wang/roto/tree/eea1adcf44ccf5b0349ff46b4863bac396abca06) | 手势跟踪与时间滤波 |
| `codex/g1-side-seed` | [1160578](https://github.com/xjtu-wang/roto/tree/11605788a9b2f7ff7bd22e3c68abfd4889c23d31) | 单臂和身体约束试验 |
| `codex/g1-hand-clearance` | [cf318f0](https://github.com/xjtu-wang/roto/tree/cf318f0ea2ffd83a1757d150649e5efc9b614632) | 双手间距试验 |
| `codex/g1-retargeting` | [457f4ae](https://github.com/xjtu-wang/roto/tree/457f4ae2c209b080e48d88a75d1591ed78cbdbe3) | 合并手势、接触及 24 段补充验证 |
| `codex/g1-r3` | [476036e](https://github.com/xjtu-wang/roto/tree/476036e0e1ff9c52d9afb548d1c391e82101ac10) | 96 段 R3 对照、选型和复核工具 |

最后一轮求解与判定规则锁定在 [5184db9](https://github.com/xjtu-wang/roto/tree/5184db906cb4e13fffe35f9d16414d1655ec2da3)。`476036e` 还包含后续报告和核验工具。需要原始目录结构、冻结配置或旧回执格式时，在独立工作树检出对应版本。

```bash
git worktree add --detach out/replay-r3 476036e
cd out/replay-r3
uv sync --locked --group quality
.venv/bin/python studies/g1-r3/retarget.py --help
```

## 后续维护

- 正式版在 `wang` 上发布，用不可移动的版本标签记录每次交付。保留发布历史，避免强制改写。
- 试验在短期分支开发。合并有价值的代码、测试和复现说明后，更新上表。只做过比较的参数留在归档入口。
- 清理前用 `git branch -r --merged wang` 和 `git worktree list` 核对。检查未提交变更、活跃工作树和依赖分支名的任务。仍有独立提交的分支先合并或单独打标签。
