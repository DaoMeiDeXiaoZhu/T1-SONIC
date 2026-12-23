# T1-SONIC

**面向 T1 人形机器人的全身动作跟踪** · Whole-body motion tracking for T1 with NVIDIA SONIC v1.1

从人体动作到机器人仿真，T1 如何在落地时恢复平衡、俯身时稳住双脚、转身时跟上节奏？这个项目把 BONES-SEED 的 SOMA 人体动作重定向到固定手、29 自由度的 T1 模型，在 Isaac Lab 中用 PPO 微调 SONIC，并用同一组参考动作比较不同检查点。

[![T1-SONIC 演示，左侧为 SOMA 重定向参考，右侧为 T1 在 PhysX 中跟踪轻跳、俯身和舞步](docs/media/T1-SONIC.gif)](https://github.com/DaoMeiDeXiaoZhu/T1-SONIC/releases/tag/demo-v1)

**[下载完整演示 MP4](https://github.com/DaoMeiDeXiaoZhu/T1-SONIC/releases/download/demo-v1/T1-SONIC.mp4)** · [发布页](https://github.com/DaoMeiDeXiaoZhu/T1-SONIC/releases/tag/demo-v1) · 3 分钟 · 1080p · 50 fps · 约 326 MiB

左侧是 SOMA 动作重定向到 T1 后的目标姿态，右侧是 SONIC 在 Isaac Lab / PhysX 中控制 T1 得到的运动。视频标注的检查点为 `full8` 第 1400 步。完整视频包含 20 段动作，下面的时间点方便对照。

| 时间 | 动作 | 建议观察 |
|---|---|---|
| 00:06 | 轻跳与落地 | 双脚接触地面的时机，落地后膝盖和躯干如何缓冲 |
| 00:40 | 转身行走 | 躯干朝向变化与脚步落点是否同步 |
| 00:53 | 俯身下探 | 手向下伸时，髋部后移和膝盖弯曲的幅度 |
| 01:07 | 低姿移动 | 重心转移时支撑脚是否稳定 |
| 02:25 | 拉丁舞步 | 快速换脚时手臂和腿部能否保持协调 |

视频展示仿真样例。评估模型时请另外报告完整片段通过率、动作完成度和关节位置误差。

## 从哪里开始

| 目标 | 入口 |
|---|---|
| 检查代码和机器人资源 | [离线测试](#离线测试) · [环境安装](docs/环境安装.md) |
| 先跑一条动作 | [单段重定向](docs/数据与重定向.md) · [PyRoki 求解器](retarget/) |
| 排查关节超限、脚尖漂移或帧数不符 | [质量判定](docs/重定向质量.md) · [质检脚本](scripts/quality.py) |
| 开始训练、评估或断点恢复 | [训练与复现](docs/训练与复现.md) · [训练入口](scripts/reproduce.sh) |

## 从人体动作到跟踪策略

1. **重定向。** 从 120 Hz 的 SOMA Uniform BVH 提取关键点和足部接触，使用 PyRoki 求解 T1 的关节姿态，导出 30 Hz 机器人参考。机器人几何、惯量、关节映射和驱动参数见 [assets/t1](assets/t1/)。
2. **质检与配对。** 检查裁剪前的关节超限、导出姿态和接触足漂移，将合格的机器人参考与同名的 50 Hz SMPL 人体参考配对。按动作族划分训练、验证和测试集，避免原动作与镜像跨集合。该划分不保证演员隔离。
3. **微调与选优。** 从 NVIDIA SONIC v1.1 预训练权重开始，保留三种编码器，使用 PPO 和辅助损失分阶段训练。每阶段比较候选检查点，按通过率、完成度和全局 MPJPE 选优。

## 离线测试

在 Linux 下克隆仓库，使用 Python 3.11 创建数据工具环境。以下测试无需下载完整动作库，也不会启动 Isaac Sim。

```bash
git clone https://github.com/DaoMeiDeXiaoZhu/T1-SONIC.git
cd T1-SONIC
python3.11 -m venv .venv-data
source scripts/paths.sh
"$DATA_PY" -m pip install -r requirements/data.txt
"$DATA_PY" -m unittest discover -s tests -v
```

测试覆盖引擎文件校验、T1 关节顺序、重定向质量规则、数据配对和离线资源校验。运行时请保留 Python 断言。

## 准备数据和训练环境

仓库包含训练与评估代码、机器人模型、数据索引和配置。需要自行准备原始动作、预训练模型和人体参考。演示使用的微调检查点未随仓库发布。

| 资源 | 如何准备 |
|---|---|
| SOMA Uniform | [申请 BONES-SEED 访问权限](https://huggingface.co/datasets/bones-studio/seed)，从[固定版本](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66)取得 `soma_uniform.tar.gz` |
| SONIC v1.1 和 SMPL | `resources` 阶段从 [NVIDIA GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f) 下载并校验初始化权重、7 个 SMPL 分卷和 2 个步行样例，约 31.1 GiB |
| 求解与仿真 | 按[环境安装](docs/环境安装.md)分别配置关键点提取、PyRoki 求解、Isaac Sim 5.1 和 Isaac Lab 训练环境。使用无空格路径和支持软链接的文件系统 |

原始 BVH 约占 276 GiB。全流程建议预留 1 TiB 空间和数百万可用 inode。若只验证一条动作，先按[单段示例](docs/数据与重定向.md)运行。

```bash
# 在项目根目录运行，替换为实际下载路径。已解压时跳过。
tar -xzf /path/to/soma_uniform.tar.gz -C datasets/raw/
# 检查目录层次，bvh 下应直接是日期目录
ls datasets/raw/soma_uniform/bvh/220713/ | head
```

已有官方资源的机器可设置 `T1_SONIC_CACHE`，指向含 `sonic_v1_1/last.pt`、`bones_seed_smpl/` 和 `sample_data/smpl_filtered/` 的独立目录。脚本按[资源清单](configs/repro/sonic.json)校验文件。

## 运行训练

以下命令适用于已准备好全库和各独立环境的机器。参考配置为四张 GPU，每卡 4,096 个并行环境。按机器调整设备编号、环境数和阶段间的空闲显存门槛。降低环境数会改变采样批量，应记录在实验报告里。

```bash
source scripts/paths.sh
export T1_GPUS=0,1,2,3 T1_ENVS=4096 T1_WORKERS=8 T1_FREE_MIB=75000
bash scripts/reproduce.sh all
```

要逐步检查，可将 `all` 换成下表的阶段名，按顺序运行。另开终端，在仓库根目录执行 `bash progress.sh` 查看进度和预计结束时间。

| 阶段 | 工作 | 输出或核对位置 |
|---|---|---|
| `check` | 离线测试与全库 142,220 条 BVH 路径和大小核对 | 终端检查结果 |
| `resources` | 下载或读取官方缓存 | `checkpoints/official/`、`datasets/smpl_filtered/` |
| `retarget` | 关键点提取与并行求解 | `datasets/soma/{keypoints,solved,motionlib}/` |
| `quality` | 审核并发布合格动作 | `datasets/soma/quality/summary.json`、`review.csv` |
| `prepare` | 参考配对与集合划分 | `datasets/paired/`、`reports/pairs.json` |
| `smoke` | 两次策略更新及网络参数核验 | `reports/audit.json` |
| `baseline` | 在固定的 96 段验证动作上评估初始化策略 | `reports/t1_v11_zero/metrics_eval.json` |
| `train` | 分阶段训练与选优 | `experiments/`、`checkpoints/best/` |

历史划分中，136,057 条动作通过重定向质检，其中 127,066 条用于训练。默认重新质检，实际数量以本次报告为准。如需复现历史名单，在开始前设置 `export T1_SELECTION=historical`。各集合数量见[配对说明](docs/数据与重定向.md)。

### 读取结果

训练阶段依次为 `pilot → adapt4 → full8 → refine4`。若候选未满足晋级条件，流程会停在 `needs_review`。通过选优后，`checkpoints/best/last.pt` 和 `config.yaml` 是软链接，复制到其他机器时请用 `cp -L` 解引用。固定的 96 段用于选优，最终效果要在独立测试集上验证。

```bash
cat state/pipeline.json
tail -n 5 state/history.jsonl
cat checkpoints/best/score.json
```

暂停、恢复以及完整评估标准见[训练与复现](docs/训练与复现.md)。

## 上游项目与许可

- [NVIDIA GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) 提供 SONIC 引擎基础。T1 的适配代码位于 [engine](engine/)，保留[上游许可](engine/LICENSE)。
- [NVIDIA ProtoMotions](https://github.com/NVlabs/ProtoMotions/tree/13de0cccd06f53ce5c9cf9ec7d1932c7da73610f) 提供重定向工具基础。相关子集位于 [retarget/vendor](retarget/vendor/)，保留[上游许可](retarget/vendor/protomotions_src/LICENSE.md)。
- 数据、模型权重和第三方资产各自遵循原发布方的许可条款。请通过对应项目申请访问权限。
