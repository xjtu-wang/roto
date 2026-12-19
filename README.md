# ROTO · Unitree G1 动作重映射

`wang` 分支默认使用 **R3 + B40**。输入平地人体动作，输出 **120 Hz、29 个关节**的 G1 运动学轨迹。命令会自动执行初始求解、整段优化、分支检查、必要的重试和回退，再把过筛和待审轨迹分开保存。

## 安装

使用支持 AVX2 和 FMA 的 Linux x86_64 主机，安装 `uv`、GCC、G++、Make 和 Patch。首次安装需要下载 Python 3.14 和编译依赖。请从源码仓库运行，保留 `assets/` 下的机器人模型。

```bash
git clone --branch wang https://github.com/xjtu-wang/roto.git
cd roto
uv sync --locked
uv run roto --version
```

## 跑一段动作

把下面任一条命令的输入和模型路径换成实际路径。输出目录请按动作分开。

```bash
uv run roto walk.bvh --dataset lafan --out out/walk
uv run roto dance_stageii.npz --dataset amass --smplx models/smplx --out out/dance
uv run roto jump.bvh --dataset boneseed --rig models/soma_rig.npz --out out/jump
```

- **LAFAN1** 使用原始 BVH。
- **AMASS** 使用 SMPL-X 的 `stageii.npz` 和与动作性别匹配的模型文件。
- **BONES-SEED** 使用 SOMA Uniform BVH 及同体型的 `soma_rig.npz`。用自己的数据构建骨架可运行 `uv run --group prepare roto prepare --help`。

`uv run python -m roto` 与 `uv run roto` 进入同一流程。批量清单、帧范围和续跑见[使用说明](docs/index.md)。

## 接入新数据

同一格式的动作共用一个 TOML 或 JSON 文件。支持 BVH、世界坐标或局部骨架 NPZ，以及带数值模型的 SMPL、SMPL-H 和 SMPL-X。可以先用自带的抬臂示例试跑，无需下载数据集。

```bash
uv run python examples/create_motion.py out/example
uv run roto inspect out/example/capture.npz --names labels
uv run roto check out/example/capture.npz --config configs/inputs/xyz-quaternion.toml --strict
uv run roto out/example/capture.npz --config configs/inputs/xyz-quaternion.toml --out out/arm
```

换数据集时，从[输入模板](configs/inputs)中选一个，照[接入指南](docs/inputs.md)填写字段、坐标轴、单位和关节对应关系。`roto manifest` 可从目录生成批量清单。输入配置不改变 R3 + B40 的求解与验收。

## 看结果

以 `out/walk` 为例，先看 `robot/index.csv` 或 `robot/index.json`。每段只导出一条最终轨迹。

| 相对于输出目录的路径 | 内容 |
| --- | --- |
| `robot/B40/screened/` | 通过运动学检查的 G1 轨迹 |
| `robot/B40/pending/` | 仍有异常的轨迹，留给人工复看 |
| `results/clip/B40-decision.json` | 触发原因、各候选的得分、否决理由和最终选择 |
| `settings.json`、`timing.json` | 本次参数、文件指纹和耗时 |

`qpos` 每帧含根位置、`wxyz` 四元数和 29 个关节角。长度单位为米，角度单位为弧度。按文件中的 `time` 和 `joint_names` 读取时钟与关节顺序。

**适用范围**　腕踝跟踪为软约束。约 1 cm 是优化时的参考尺度。过筛轨迹仍需按具体任务检查接触、动力学和控制器可行性，不能据此直接上机。

## 来源

基于 [ROTO](https://github.com/qiayuanl/roto) 开发。代码遵循 [Apache-2.0](LICENSE)，第三方组件和机器人资产的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。数据集和人体模型需自行取得。
