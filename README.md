# Mario PPO · 从画面学习通关 1-1

用 PyTorch 实现 PPO，让智能体根据连续四帧灰度图选择手柄操作。训练只使用《超级马里奥兄弟》1-1 关卡。代码包含环境包装、并行采样、模型训练、断点续训和温度对比实验。

**同一份权重，动作采样方式会影响通关率。** 在 160 万步检查点上，先用 60 个动作种子比较三个温度，再用另一批 60 个种子复测。将温度从 1 降到 0.5 后，复测通过数从 53 局升到 60 局。换到 1-2、1-3 和 2-1 后，原始策略合计 60 局都没能通关。

| 采样温度 | 选温组 52000–52059 | 复测组 63000–63059 |
| --- | ---: | ---: |
| 1.0 | 49/60 | 53/60 |
| 0.5 | 60/60 | 60/60 |
| 0.25 | 50/60 | 未测试 |

每局把环境种子固定为 42，仅改变动作采样的随机数。60/60 只描述这组测试。温度更低也可能使策略持续重复同一操作，0.25 下的 10 局失败全部因停滞而截断。可查看[逐局评估](results/temperature.csv)与[失败复跑记录](results/failure_replay.csv)。

## 先核对数据

```bash
git clone https://github.com/Roosevelt-z/mario-ppo-vit.git
cd mario-ppo-vit
python results/verify.py
```

这一步只用 Python 标准库，读取已发布的 CSV。原始策略在 1-1 的四批独立动作种子上共通过 **156/180 局（86.7%）**，由 [39/40](results/holdout.csv)、[15/20](results/transfer.csv) 和上表第一行的 49/60、53/60 相加得到。复核程序也会检查各组种子的范围和重复情况。

## 运行环境

原实验使用 Windows、Python 3.12.6、PyTorch 2.7.1+cu128 和 RTX 4080 Laptop GPU。下面的命令在 Windows PowerShell 中运行。建议将虚拟环境放在纯英文路径下。若安装 nes-py 时提示缺少 C++ 编译器，请先安装带 C++ 桌面开发组件的 Visual Studio Build Tools。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python smoke_env.py
python -m unittest discover -s tests -v
```

使用 GPU 时请先安装与设备匹配的 PyTorch 2.7.1 CUDA 版本，再安装其余依赖。Gym 可能打印停止维护的提示，当前环境包装使用 Gym 0.26.2 和 NumPy 1.26.4。环境检查应输出形状为 `(4, 84, 84)` 的 uint8 数组及五个离散动作。

## 从短训练到完整实验

先用 CPU 采集 32 步，做两轮更新并检查权重保存、随机评估和贪心评估。短训练只用于验证程序能否运行。

```bash
python train.py --device cpu --num-envs 2 --sync-envs --rollout-steps 8 --total-steps 32 --minibatch-size 8 --update-epochs 1 --eval-episodes 1
```

完整实验用 8 个环境并行采样，共享一套策略。每个环境通常采集 128 步，每轮最多更新 4 遍，使用大小为 128 的小批次。先预览四个阶段的参数，再训练到所需阶段。

```bash
python train_stages.py --dry-run
python train_stages.py --device cuda --through 3
```

`--through 3` 从零训练到 160 万步。若打算跑满 220 万步，首次运行时改为 `--through 4`。每次调用都会建立新的实验目录。手动续训请使用 `train.py --resume`，传入已有权重，将 `--total-steps` 设为累计目标。模型和 Adam 状态会恢复，环境从新回合开始。

| 阶段 | 累计目标 | 初始学习率 | 熵系数 | 目标 KL | 阶段末固定种子通关数¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 500,000 | 2.5e-4 | 0.01 | 0.03 | 3/20 |
| 2 | 1,000,000 | 1.5e-4 | 0.005 | 0.03 | 14/20 |
| 3 | 1,600,000 | 5e-5 | 0.001 | 0.015 | 19/20 |
| 4 | 2,200,000 | 2e-5 | 0.0002 | 0.01 | 18/20 |

¹ [检查点汇总](results/evaluations_unique.csv)按权重与种子去重。第一阶段结束时测 10 局，第二阶段开始的权重又测 20 局，前 10 个种子重合。中间存档在一批更新后写入，文件名对应预设步数，实际步数可能稍高。

每阶段在 `runs/stages_*/stage*/` 下生成带时间戳的子目录，包含配置、逐轮更新、逐局记录、评估表和检查点。使用自己训练的第三阶段权重运行温度对比，将下方路径换成实际位置。

```bash
python benchmark.py path/to/step_1600000.pt --device cuda --output runs/temperature.csv
```

程序按每个条件 60 局运行，共 300 局，输出路径须为新文件。可用 `--episodes 2` 快速检查运行流程。重新训练、设备或依赖版本变化都可能改变动作序列。仓库不分发预训练权重，复算表格无需重新训练。

## 实现

- [envs.py](envs.py) 将每次操作最多重复 4 帧，缩放为 84 × 84 灰度图并堆叠 4 次观测。失去一条命时终止，连续 80 次决策未刷新最远位置时截断。
- [net.py](net.py) 将卷积输出整理为 7 × 7 个位置，加入二维位置编码后送入两层、四头的 Transformer 编码器。保留各位置的顺序，投影成 256 维共享特征。策略头输出 5 个动作分数，价值头输出标量。全网共 656,502 个参数。
- [rollout.py](rollout.py) 收集并行轨迹，区分终止与截断。截断时用重置前的最后一帧估值，优势递推在回合边界停止。
- [ppo.py](ppo.py) 计算裁剪策略损失、Huber 价值损失和熵项。[train.py](train.py) 管理优化、存档和日志，[evaluate.py](evaluate.py) 负责训练后的抽样及贪心评估。

## 参考与许可

算法参考 [PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438) 和 [ViT](https://arxiv.org/abs/2010.11929)。环境包装参考 [PyTorch Mario 教程](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)，游戏接口来自 [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros)。

本项目原创代码使用 [MIT 许可](LICENSE)。第三方依赖与游戏相关权利归各自权利人所有，仓库不包含 ROM、游戏画面或录像。
