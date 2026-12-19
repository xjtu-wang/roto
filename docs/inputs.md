# 通用数据接入

同一套字段和骨架共用一份配置。`roto` 先把录制转换成带世界坐标、朝向、足底和原始时钟的人体动作，再运行与内置入口相同的 **R3 + B40**。配置只描述输入，不能改优化权重、分支检查、重试、回退或过筛标准。

## 从一段示例开始

在 `wang` 的仓库根目录执行。示例只依赖已安装的项目，一个 BVH 和三个 NPZ 描述同一个抬臂动作。生成器、配置草稿、预检报告和清单都拒绝覆盖现有文件。

```bash
uv run python examples/create_motion.py out/example
uv run roto inspect out/example/capture.npz --names labels --template out/example/draft.json
uv run roto check out/example/capture.npz --config configs/inputs/xyz-quaternion.toml --strict --report out/example/check.json
uv run roto out/example/capture.npz --config configs/inputs/xyz-quaternion.toml --out out/arm
```

`inspect` 只读 BVH 头或 NPZ 的字段、数据类型、形状和部分小数组。用 `--names labels` 可显示名为 `labels` 的关节名数组。草稿留了轴向、单位和关节映射等占位符。请按导出工具的约定填写，同时确认旋转编码与局部坐标系。示例的完整配置在 `configs/inputs/xyz-quaternion.toml`。

`check` 会构造 120 Hz 的人体动作和 R3 目标，不跑优化。可先看 `records[0].adapter.checks` 的腿长、臂长、朝向和警告，再查看 `original_frames`、`frames`、`r3_scale`、`floor`、`reach_low` 和 `reach_high`。最后两项是双臂触及半径下限和上限的样本数。`--strict` 让警告也返回非零状态。检查只能发现部分错轴、误标、异常骨长和地面不确定情况。首次接入请用已知左右、朝向和足底高度的一小段动作核实标定。

完成计算后检查 `out/arm/complete.json` 和 `out/arm/robot/index.csv`。`screened` 表示通过运动学筛查，`pending` 需要复看。预检通过不代表动作过筛。

其余三份示例可以这样跑。

```bash
uv run roto out/example/motion.npz --dataset motion --out out/arm-standard
uv run roto out/example/local.npz --config configs/inputs/local-fk.toml --out out/arm-local
uv run roto out/example/lift.bvh --config configs/inputs/bvh.toml --out out/arm-bvh
```

## 选模板

| 数据 | 入口或配置 | 需要确认 |
| --- | --- | --- |
| 原版 BONES-SEED Uniform、LAFAN1、AMASS stage II | [内置命令](index.md) | BONES-SEED 使用匹配体型的 SOMA rig，保留原表面绑定 |
| 标准人体 NPZ | `--dataset motion` | 米、秒、世界位置和已标定朝向 |
| 通用 BVH | `configs/inputs/bvh.toml` | 名称、静止方向、根平移、单位、坐标轴 |
| LAFAN1 同骨架或改名版 | `configs/inputs/lafan.toml` | LAFAN 静止关节轴、30 Hz 和通道约定 |
| 已有世界位置与四元数 | `configs/inputs/xyz-quaternion.toml` | 字段、顺序、四元数、轴向和时间单位 |
| 局部关节旋转与根平移 | `configs/inputs/local-fk.toml` | 骨架父索引、静止偏移、关节预旋转 |
| SMPL、SMPL-H、SMPL-X | `configs/inputs/smpl.toml`、`smplh.toml`、`smplx.toml` | 体型、模型、动作字段与原点 |

## 目录和混合批次

同一格式的目录只需指定一次配置。默认只看当前目录，`--pattern` 支持带引号的相对通配符。请将输出目录放在输入目录外。

```bash
uv run roto manifest out/example --config configs/inputs/xyz-quaternion.toml --pattern 'capture*.npz' --output out/clips.json
uv run roto check out/clips.json --split test --strict
uv run roto out/clips.json --split test --workers 2 --out out/arm-batch
```

真实目录可将 `--pattern` 改为 `'**/*.npz'` 或 `'**/*.bvh'`。清单按路径排序，用 `--` 连接子目录和文件名作为 ID，自动计算 SHA-256 并跳过配置中指定的骨架和模型文件。只收集同一格式的动作，目录里的其他 NPZ 需用通配符排除。若多个输入的 ID 冲突，改名或手写清单。也可对内置数据用 `--dataset lafan` 等替代 `--config`。

混合批次按行指定 `dataset` 或 `config`。下面的命令处理生成器的全部四种布局。

```bash
uv run python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

dest = Path("out/mixed.json")
records = []
for file, template in [("motion.npz", None), ("capture.npz", "xyz-quaternion"),
                       ("local.npz", "local-fk"), ("lift.bvh", "bvh")]:
    path = Path("out/example") / file
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    row = dict(id=path.stem, split="test", path=os.path.relpath(path, dest.parent), sha256=sha)
    if template:
        cfg = Path("configs/inputs") / (template + ".toml")
        row["config"] = os.path.relpath(cfg, dest.parent)
    else:
        row["dataset"] = "motion"
    records.append(row)
with dest.open("x") as f:
    json.dump(records, f, indent=2)
PY
uv run roto check out/mixed.json --split test --strict
uv run roto out/mixed.json --split test --workers 2 --out out/arm-mixed
```

- 命令行路径相对当前目录，清单的 `path` 和 `config` 相对清单目录。`skeleton.file` 和 `model` 相对配置文件目录。
- 已有清单中没有声明 `dataset` 和 `config` 的记录，可统一传 `--config`。行内 `config` 优先。显式内置数据集保留各自读法。配置不能覆盖内置读法。
- 可按行填 `start` 与 `count`，单文件命令对应 `--start` 和 `--count`。按原始帧从 0 起数，`count` 为数量。原生 BONES-SEED 须整段读取。此流程适用于平地。
- 续跑时使用相同命令。`settings.json` 记录版本、原始输入和外部依赖摘要，`<片段ID>/input.json` 的 `adapter` 还记录列映射、解析后的骨架摘要和标定检查。更改配置文件字节、原数据、外部骨架或模型后请指定新的 `--out`。

## 配置约定

`version = 1` 对应输入协议。配置是 TOML 或等价 JSON，内容不执行脚本。除 SMPL 家族外，必须显式指定 `units`、`axes`、`binding`。NPZ 另须指定 `rotation`。一个最小世界坐标配置如下，假设文件中已有标准关节名、`positions`、`rotations` 和 `fps`。

```toml
version = 1
format = "npz"
units = "m"
axes = ["+X", "+Y", "+Z"]
binding = "world"

[rotation]
space = "world"
format = "matrix"
```

### 关节和坐标

统一坐标为右手系，X 向前，Y 向左，Z 向上。`axes` 依次写出在原坐标系中对应前、左、上的三个有符号轴。例如 `["+Z", "+X", "+Y"]` 表示输入 Z 向前、X 向左、Y 向上。每个轴恰用一次。`units` 取 `m`、`cm` 或 `mm`。`height_m` 总是米，未指定时 BVH 和普通 NPZ 会按骨段长度估算。可用 `height_m` 提供实测人体身高，避免切片造成估计偏差。

`[joints]` 的键是下面的规范名称。值可用区分大小写的原始关节名，或从 0 开始的列号。省略的键按同名查找。没有名称数组时需提供所有列号。每个点各占一列，顺序可变。存在父索引时允许中途穿插辅助骨，最近的已映射父节点需符合下表。根节点的父索引是 -1。

| 序号 | 名称 | 父节点序号 |
| --- | --- | --- |
| 0, 1, 2 | `pelvis`, `L_hip`, `R_hip` | -1, 0, 0 |
| 3, 4, 5 | `spine1`, `L_knee`, `R_knee` | 0, 1, 2 |
| 6, 7, 8 | `spine2`, `L_ankle`, `R_ankle` | 3, 4, 5 |
| 9, 10, 11 | `chest`, `L_toe`, `R_toe` | 6, 7, 8 |
| 12, 13, 14 | `neck`, `L_collar`, `R_collar` | 9, 9, 9 |
| 15, 16, 17 | `head`, `L_shoulder`, `R_shoulder` | 12, 13, 14 |
| 18, 19 | `L_elbow`, `R_elbow` | 16, 17 |
| 20, 21 | `L_wrist`, `R_wrist` | 18, 19 |

例如可写 `L_wrist = "Actor:LeftHand"` 或 `L_wrist = 27`。`[markers]` 可用规范名修正关节点位置，例如 `L_wrist = [-45.0, 0.0, 0.0]`。向量从源关节原点指向所需参考点，使用原始局部坐标和原长度单位。实际位置加上旋转后的偏移，随后进行换轴。世界位置输入先修正原始帧，再插值。骨架输入在正向运动学后修正指定点，不移动其子节点。

### 静止姿态与朝向

旋转矩阵作用于列向量。`space = "world"` 描述每个关节局部系到世界系的旋转，`space = "local"` 描述子关节系到父关节系的旋转，根节点相对世界。`binding` 决定如何把它们校准为骨段方向。

- `world` 用于正面朝前、两臂平伸的中立 T 姿态下所有世界旋转均为单位矩阵的输入。若轴变换矩阵为 A，则位置换轴为 A p，旋转换轴为 A R Aᵀ。可处理反射坐标系。
- `rest` 用于各关节有独立静止朝向的骨架。提供 `bind_rotations`，包含每个原始关节在上述 T 姿态下的**世界旋转**。先计算 R(t) R(rest)ᵀ，再换轴。不能假设录制第一帧就是 T 姿态。
- `lafan` 复用原 LAFAN1 标定，要求同一组局部关节轴与右手坐标系。只改名的 LAFAN1 可以直接套用。
- `pre_rotations` 用于带预旋转的局部数据，先左乘预旋转再进行骨架递推。它与用于去除静止世界朝向的 `bind_rotations` 是两个步骤。两组矩阵均为 `(J,3,3)`，按原始列序，含辅助骨。

### NPZ 字段

`T` 为原始帧数，`J` 为原始关节数。默认按下表的键读取。`[fields]` 可把键映射到源 NPZ 中的其他名字，例如 `positions = "xyz"`。声明的字段必须存在。数值需有限，名称使用定长字符串数组。禁止依赖 Python 对象数组。

| 字段 | 形状 | 用途 |
| --- | --- | --- |
| `positions` | `(T,J,3)` | 世界坐标。已有位置时仍需旋转 |
| `rotations` | `(T,J,3,3)`、`(T,J,4)` 或 `(T,J,3)` | 全部关节旋转 |
| `translation` | `(T,3)` | 未提供世界位置时的根位置，替换根偏移 |
| `parents`、`offsets` | `(J,)`、`(J,3)` | 父索引、相对父关节的静止偏移。局部角要求父索引，正向运动学两者都需要 |
| `joint_names` | `(J,)` | 原始列名。使用全索引配置时可省 |
| `fps` 或 `time` | 标量或 `(T,)` | 帧率或严格递增的原始时间戳 |
| `height_m` | 标量 | 可选实测身高 |

`rotation.format` 取 `matrix`、`quat_xyzw`、`quat_wxyz`、`rotvec` 或 `euler`。四元数须归一化。旋转向量和欧拉角必须指定 `degrees = true` 或 `false`。欧拉角须另设 `order`，例如 `"ZXY"` 为内旋，`"zxy"` 为外旋。

`parents`、`offsets`、`joint_names`、`pre_rotations` 和 `bind_rotations` 都可以直接放在动作 NPZ 中、写入 `[skeleton]` 的数组，或放在 `[skeleton]` 下 `file = "rig.npz"` 指向的共享文件中。同一字段只能提供一次。若同一动作文件含多套位置，显式设置 `fields.translation` 可选择根平移加骨架递推。

可在顶层用 `fps = 30` 提供缺失帧率。已声明帧率必须与文件一致。时间戳默认秒，毫秒指定 `time_unit = "ms"`。不等间隔录制只传时间戳。预检可发现非单调时钟、平均采样率超出 1–10000 Hz 或相邻时间差超过 10 秒。按原始秒数采样，末尾不外推。输出 `time` 从 0 开始，`source_frame` 保留原片中的小数帧号，`human.npz` 的 `source_time` 保留原始秒数。

正向运动学输入先插值局部旋转和根位置，再按骨架递推。提供世界位置时按直线插值。即使原始帧一致，两个方法在帧间也可能出现细微差异。

### BVH

文件使用 UTF-8 文本、单一根节点和每帧一行的通道数据。按层级中的通道顺序读取，支持命名空间、额外骨段和部分单轴关节。平移通道须在旋转通道前。默认以度为单位且按内旋读取，可在顶层调整 `degrees` 与 `intrinsic`。`translation = "replace"` 表示通道值替代对应 OFFSET 分量，`"add"` 则加上 OFFSET。预旋转和静止绑定矩阵按 BVH 关节遍历顺序提供，不含 End Site。

### SMPL、SMPL-H、SMPL-X

选用对应模板并填写 `model`，可用 `{gender}` 匹配 `MALE`、`FEMALE` 或 `NEUTRAL`。性别可取自文件或顶层 `gender`，两者都有时必须一致。模型和动作文件需有使用授权，模型文件不随仓库提供。

- 模型为米制标准中立坐标的数值 NPZ，包含 `v_template`、稠密 `J_regressor`、`shapedirs` 和 `kintree_table`。先根据体型回归静止关节，再对身体前 22 个关节做正向运动学，不驱动手指、表情或软组织。
- 动作使用弧度轴角。可提供 `poses` 作为 `(T,3J)` 或 `(T,J,3)`，也可分别提供 `root_orient` 和 `pose_body`，形状为 `(T,3)` 和 `(T,63)` 或更多完整三元组。`trans` 为 `(T,3)`。支持 `[fields]` 别名。
- `betas` 为单个体型向量，允许逐帧重复。动作未含体型时可在配置中提供。默认使用给定系数，最多 16 个。系数更多时须以 `beta_count` 指定使用数量。`translation_origin = "model"` 会加上模型静止骨盆位置，`"pelvis"` 用于已给出世界骨盆坐标的录制。`units` 只描述动作平移，`axes` 为右手系世界坐标约定。
- 不读取 `.pkl`、对象或稀疏矩阵封装。先用有权限的原始工具导出所需数值数组。

## 新格式接入接口

已有解析器的二进制格式只需把人体世界位置与校准朝向导出为标准 NPZ。`roto.inputs.save_motion` 写入 `motion_version=1`、`positions`、`rotations`、`joint_names`、`fps` 或 `time` 以及可选的 `height_m`。默认关节顺序为 `roto.inputs.JOINTS`。坐标为米，X 向前，Y 向左，Z 向上。旋转采用上文的 `world` 绑定。下例可以直接用示例文件运行，实际使用中把读取部分换成自己的解析器。

```python
import numpy as np
from roto.inputs import save_motion

with np.load("out/example/motion.npz", allow_pickle=False) as src:
    save_motion("out/example/converted.npz", src["positions"], src["rotations"],
                joint_names=src["joint_names"], fps=float(src["fps"]))
```

再运行 `uv run roto check out/example/converted.npz --dataset motion`。直接输入 FBX、视频或只有 XYZ 的数据目前不支持。仅凭位置无法唯一恢复手腕、脚踝朝向和骨段自转，需要先完成姿态估计或由原软件导出旋转。适配器能读取的格式范围与某个数据集上的动作质量需要分别验证。
