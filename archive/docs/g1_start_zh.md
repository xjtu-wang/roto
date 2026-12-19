# G1 历史实验与复验

以下命令复现实验期间的缩放、手势跟踪、单侧初值和双手间距对照。日常重映射请从仓库根目录运行 `uv run roto --help`。

机器人为 Unitree G1，浮动基座和 29 个铰链，输入为单人、可确定地面的平地录制。

## 先选入口

| 要做的事 | 入口 |
|---|---|
| 同一段比较三种映射，按缺陷换初值、复验和回退 | `python -m roto.scale` |
| 一次运行一种固定精修，不重试，比较手部转速和末端精度 | `python archive/studies/g1-wrist-path/gesture.py` |
| 从三尺度实验导出按映射和过筛状态分开的 ZIP 与 CSV | `python -m roto.scale.package` |
| 做早期 30 Hz 表面点、V0、整轨择优和二阶 DP 的对照 | [初版实验](kinematic_quality.md) |

三尺度实验与手势实验按原始物理时间重采样到 120 Hz。使用 CPU 求解，独立重放导出结果。验收和求解分开执行。只有选择原重试流程时，重试候选才参与选择。

## 环境与输入

从检出的仓库根目录开始，按[安装说明](installation.md)准备 Linux、编译工具和 uv。该版本固定 Python 3.14、NumPy、SciPy 与 MuJoCo。保留完整源代码、G1 资产和 Git 版本。设置每个求解进程只使用一个 BLAS 线程，避免片单并行时重复占用 CPU。

```sh
uv sync --locked --group quality
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python
"$PY" -m roto.scale --help
"$PY" archive/studies/g1-wrist-path/gesture.py --help
```

| 数据集 | 用法 | 注意事项 |
|---|---|---|
| LAFAN1 | `input.bvh --dataset lafan` | `--start` 和 `--count` 使用原始帧编号 |
| BONES-SEED Uniform | `input.bvh --dataset boneseed --rig "$SOMA_RIG"` | 使用对应体型的 SOMA 绑定，按完整 BVH 读取。测试夹具的均值骨架只用于测试 |
| AMASS | `input_stageii.npz --dataset amass --smplx "$SMPLX"` | 输入为 SMPL-X stage II，指定含所需中性、男性或女性模型的目录 |

批处理可把单文件换成 [JSON 清单](g1_scale.md)，去掉 `--dataset`，按需给出 `--split test --workers 4` 和各数据集模型路径。请保留原始数据的授权边界。输出目录使用新名称。对同一目录重试会核对版本、输入和参数，不应混入不同实验的文件。

## 跑一条录制

以下示例把仓库根目录下的 `walk.bvh` 作为 LAFAN1 输入。对比三种空间映射时，增加 `--controls` 可同时保留 plain、firm 和 hierarchy 三个参照。

```sh
"$PY" -m roto.scale walk.bvh --dataset lafan --scales native team r3 \
  --controls --dense --out out/g1-compare
"$PY" -m roto.scale.package out/g1-compare out/g1-delivery
```

- `native` 保留 ROTO 统一比例。`team` 按 0.77 处理身体与下肢，从补偿后的基座定位肩，肩到肘腕按 0.66。`r3` 按当前录制的腿长比例、G1 上身偏置、人体臂段方向和肩腕可达范围构造目标。三者比较的是空间目标及其相应初始化。
- `hierarchy` 是按文字描述重建的分层 IK 与整段 LM。缺失参数的选择见[映射与求解说明](g1_scale.md)。该对照无法代表未提供的生产程序。R3 在此实现的是映射，原始数据清洗和整套 R3 求解没有纳入。
- 同时检查各自目标和公共 team 目标。两侧手腕取 wrist yaw、脚踝取 ankle roll 刚体原点。跨映射时，根位移、肩锚和比例都会改变世界坐标误差。只看各自最小误差无法说明谁更接近共同的外部位置。

## 不重试的手势精修

```sh
GESTURE=archive/studies/g1-wrist-path/gesture.py
"$PY" "$GESTURE" --profile b40 walk.bvh --dataset lafan --out out/g1-b40 --controls
"$PY" "$GESTURE" --profile q40 walk.bvh --dataset lafan --out out/g1-q40 --controls
```

| 位置软约束 | 不加手部转速 | 18 ms 转速目标 | 40 ms 转速目标 |
|---|---|---|---|
| 接近 10 mm 时平滑减小梯度 | `b` | `b18` | `b40` |
| 常权二次 | `q` | `q18` | `q40` |

- 允许腕踝在一厘米附近做取舍时可先看 `b40`。对固定空间位置更敏感时对照 `q40`。两行都没有逐帧一厘米硬门槛。18 ms 目标保留更快的手部变化，同时检查关节加加速度和局部抖动。
- 该入口默认 team，可用 `--scales team r3 native`。`--controls` 只额外复验分层重建的初解。每个结果均重放并做帧间 16 等分检查。输出 `screened.json`、`pending.json` 和 `robot/分组/映射/方法/录制名.npz`，可以直接读取，省去另一次打包。参见[手势公式和控制试验](../studies/g1-wrist-path/README.md)。

## 核对输出

```python
import json
from pathlib import Path

import numpy as np

root = Path("out/g1-b40")
for group in ("screened", "pending"):
    for item in json.loads((root / f"{group}.json").read_text()):
        with np.load(root / item["file"], allow_pickle=False) as data:
            print(item["method"], item["clip"], group, item["review"])
            print(data["qpos"].shape, data["qvel"].shape, data["time"][-1])
```

`qpos` 的前 3 列是世界坐标位置，单位米，随后 4 列是 wxyz 四元数，其余列为弧度。`qvel` 有 35 列。按 `joint_names` 识别关节，`time` 用秒，`source_frame` 可为小数。常规检查覆盖几何、关节约束、速度、接触、动作关键峰等，再查快速和慢速换支疑点、持续肘膝方位异常。缺乏可观测性的帧需要人工看动作。脚尖滑移、双手接近、手部绕远和近伸直时的肘向建议用原速和慢放分别复核。过筛不能证明动态可行、控制器可跟踪或硬件安全。

## 固定协议与复现

- [三种映射的预定试验](../studies/g1-scale/README.md) 在 `0c30c08` 上运行，另有 [30 Hz 初版](kinematic_quality.md)。
- [手部转速配对协议](../studies/g1-wrist-path/PROTOCOL.md) 预定的主比较是团队目标下的分层重建与 `q40`。程序入口见 [gesture.py](../studies/g1-wrist-path/gesture.py)。
- [单臂初值与受限精修](../studies/g1-side-seed/README.md)和[双手近接余量](../studies/g1-hand-clearance/README.md)为独立的归因试验。均保留原冻结结果。
- 复用已有回执时使用记录中的原版本。集成分支适合新运行。可用 `.venv/bin/python -m pytest tests studies` 运行主测试和补充测试。部分测试需要外部样本、Torch 或 EGL 环境。
