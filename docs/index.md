# G1 动作重映射使用说明

`roto` 和 `python -m roto` 都运行 **R3 + B40**。输入由人体动作和必要的体型模型组成，最终产物是 120 Hz 的 Unitree G1 关节轨迹。适用场景是平地运动。

## 环境

从 `wang` 分支的完整检出目录运行。固定标签 `g1-r3-v1` 保存原始算法及三种内置数据入口。可配置接入、预检和清单生成功能请使用更新后的 `wang`。当前版本使用仓库内的 `assets/unitree_g1`。安装需要支持 AVX2 和 FMA 的 Linux x86_64、GCC、G++、Make、Patch 和 uv。依赖版本由 `uv.lock` 固定。首次安装编译 C++ 求解内核。

```bash
uv sync --locked
uv run roto --version
uv run roto --help
```

在无外网的环境中，可以把 BLASFEO 和 HPIPM 的原始压缩包放在同一目录，令环境变量 `ROTO_TARBALLS` 指向该目录的绝对路径。文件名为 `blasfeo-0.1.4.3.tar.gz` 和 `hpipm-0.1.4.tar.gz`，编译时会校验 SHA-256。Python 依赖和构建工具也需已缓存。

## 输入一条动作

使用其他数据集时，先阅读[通用数据接入](inputs.md)。可直接从 `roto inspect` 查看字段和骨架，通过配置文件指定映射。下面三种命令保留原有读取方式。

```{toctree}
:hidden:

inputs
```

### LAFAN1

```bash
uv run roto walk.bvh --dataset lafan --out out/walk
```

使用原始 LAFAN1 的 BVH 骨架。可以添加 `--start 120 --count 240`，从编号 120 的原始帧开始取 240 帧。帧号从 0 开始。

### AMASS

```bash
uv run roto dance_stageii.npz --dataset amass --smplx models/smplx --out out/dance
```

使用 SMPL-X 版动作文件。`--smplx` 直接指向包含 `SMPLX_MALE.npz`、`SMPLX_FEMALE.npz` 或 `SMPLX_NEUTRAL.npz` 的目录。只需提供实际使用的模型。也可通过 `--start` 和 `--count` 切片。

### BONES-SEED

```bash
uv run roto jump.bvh --dataset boneseed --rig models/soma_rig.npz --out out/jump
```

SOMA Uniform 版需要配套体型的 rig，读取完整 BVH。测试目录中的均值 rig 仅供合成回归。已有配套 rig 时，直接传给 `--rig` 即可。

如果需要自行构建，准备该版本的 `soma_shapes/soma_base_fit_mhr_params.npz` 及 SOMA-X 资产。下面的命令会安装额外的构建依赖，请使用自己的授权数据。

```bash
mkdir -p models
uv run --group prepare roto prepare --bones-seed data/boneseed --soma-x models/soma-x --soma-rig models/soma_rig.npz
```

## 批量和续跑

对同格式目录，可以运行 `uv run roto manifest data/lafan --dataset lafan --output out/lafan.json`，再执行 `uv run roto check out/lafan.json --split test` 预检。清单为 JSON 数组。`id` 在当前批次内唯一，`path` 相对清单所在目录，`sha256` 是原始动作文件的摘要。以下示例根据本地的 `walk.bvh` 手动创建一条清单记录。

```bash
uv run python - <<'PY'
import hashlib
import json
from pathlib import Path

source = Path("walk.bvh")
digest = hashlib.sha256(source.read_bytes()).hexdigest()
row = dict(id="walk-01", split="test", dataset="lafan", path=source.name,
           sha256=digest, scene="flat", start=0)
Path("manifest.json").write_text(json.dumps([row], indent=2))
PY
uv run roto manifest.json --split test --workers 4 --out out/batch
```

- 混合数据源时按需同时传入 `--smplx` 与 `--rig`。`--ids walk-01 walk-02` 可限制本次处理的录制。每个进程处理一段动作。
- 每次使用新的输出目录。中断后可重复相同命令，程序会核对已完成条目的摘要。输入、模型、代码、参数或已完成的产物发生变动时，用新目录重跑，保留旧记录。
- 另存 `robot/` 即可交付机器人轨迹与索引。其余目录含人体输入、中间结果和审查依据，建议保留在实验环境内。

## 读取轨迹

以单段 `out/walk` 为例，先核对 `complete.json` 存在，再查看 `robot/index.json` 或 `robot/index.csv`。索引中的 `file` 相对于输出目录。每条记录都有 `screened` 或 `pending` 分组。运行成功表示计算与记录完成，待审片段仍需人工复看。

```python
import json
from pathlib import Path

import numpy as np

root = Path("out/walk")
if not (root / "complete.json").is_file():
    raise RuntimeError("本次运行尚未完成")
for row in json.loads((root / "robot/index.json").read_text()):
    print(row["clip"], row["group"], row["wrist95"], row["ankle95"], row["issues"])
    if row["group"] != "screened":
        continue
    with np.load(root / row["file"], allow_pickle=False) as data:
        t = data["time"]
        q = data["qpos"]
        names = data["joint_names"][1:]
        assert q.shape == (len(t), 36) and len(names) == 29
        root_xyz, root_wxyz, joints = q[:, :3], q[:, 3:7], q[:, 7:]
        print(len(t), float(data["fps"]), names[0], joints[0, 0])
```

| 字段 | 约定 |
| --- | --- |
| `qpos` | 每帧 36 列，根位置为米，根四元数为 `wxyz`，29 个铰链角为弧度 |
| `qvel` | 每帧 35 列，根线速度、角速度和 29 个铰链角速度 |
| `joint_names` | 共 30 项。第 0 项为浮动基座，`[1:]` 与 `qpos[:, 7:]` 一一对应 |
| `time`、`fps`、`source_frame` | 秒、输出频率、对应原始帧编号。重采样后原始帧号可为小数 |
| `stem`、`info` | 动作标识与精简的 JSON 元数据。`info` 可用 `json.loads(str(data["info"]))` 解析 |

## 如何判断结果

R3 按源动作腿长和 G1 骨架建立参考，在机器人肩位沿人体上下臂方向重建并限制腕部半径。B40 以分层初解开始整段求解。手相对胸的角速度跟踪使用 40 ms 平滑，腕踝位置在约 10 mm 内逐渐减小梯度。`wrist95` 和 `ankle95` 分别按本片左右两侧合并后的关节原点世界距离计算 P95，单位为毫米，参照均为 R3 映射目标。10 mm 仅用作观察精度的参考。

程序检查接触、支撑、穿透、关节限制、分支异常、上臂自转和额外往返。触发复核时会尝试其他初值，按证据追加修正，再检查导出轨迹及每个时间间隔内的 15 个插值姿态。遇到候选恶化关键指标、异常迁移或未改善时保留原解。最终仍有告警的片段进入 `robot/B40/pending/`。查看 `results/片段ID/B40-decision.json` 可了解选解过程，单段输入的 ID 是 `clip`。

近伸直时肘膝方位可能无法可靠判定。转体、双手近接、有意滑步和极限姿态尤其值得复看。过筛只描述运动学检查结果，平衡、扭矩、控制器跟踪及硬件执行需另行验证。
