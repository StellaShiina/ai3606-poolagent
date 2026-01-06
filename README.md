# AI3603-Billiards Project

AI3603 课程台球智能体大作业项目。本项目旨在开发一个高性能的台球智能体（Agent），在仿真环境中实现高胜率与低犯规率。

当前最新版本为 **NewAgentPro**，结合了蒙特卡洛树搜索（MCTS）、几何启发式算法（Ghost Ball）和多层安全防御机制。

## 🚀 项目亮点 (NewAgentPro)

经过多轮迭代（BasicAgent -> NewAgent -> NewAgentPro），我们的智能体具备以下核心能力：

1.  **蒙特卡洛树搜索 (MCTS)**
    *   使用 UCB1 算法平衡探索与利用。
    *   引入带噪声的物理模拟 (`simulate_action`)，确保决策在不确定环境下的鲁棒性。
    *   非线性速度惩罚机制，抑制高速度导致的混沌效应。

2.  **几何启发式决策 (Heuristic Generation)**
    *   基于 **Ghost Ball** 原理生成精准的击球角度。
    *   针对不同局面（如只剩黑八、解球、防守）动态调整候选策略。
    *   **速度分级控制**：根据局面自动选择 $1.8 \sim 3.2$ m/s 的最佳力度，避免大力出奇迹。

3.  **完备安全检查 (Comprehensive Safety Check)**
    *   **Layer 1 前置过滤**：直接剔除“白球进袋”、“误打黑八”等即时判负动作。
    *   **Layer 2 软性引导**：通过奖励函数惩罚未碰库、首球犯规。
    *   **Layer 3 后置校验**：MCTS 选出最佳动作后进行二次安全确认。

## 📂 文件结构说明

| 文件/目录 | 说明 | 备注 |
| :--- | :--- | :--- |
| `agents/new_agent.py` | **核心代码**，包含 `NewAgentPro` 类的完整实现 | ✅ 作业主要修改文件 |
| `agents/basic_agent_pro.py` | 强力基准对手，基于 MCTS 但无高级安全策略 | 用于高难度对练 |
| `agents/agent.py` | Agent 基类定义 | |
| `evaluate.py` | 评估脚本，用于运行 Agent 对战 | 可配置随机种子复现结果 |
| `poolenv.py` | 台球物理环境与规则引擎 | ❌ 不可修改 |
| `private/report.md` | **项目详细报告**，包含算法原理与实验数据 | 📖 推荐阅读 |
| `docs/` | 开发文档目录（含算法开发笔记、总结） | |
| `GAME_RULES.md` | 游戏规则说明 | 📖 参考文档 |

## 📊 性能表现

在针对不同难度对手的测试中，NewAgentPro 表现优异：

*   **vs BasicAgent (常规)**: 胜率 **> 90%** (Seed 1997125078)
*   **vs BasicAgent (复杂)**: 胜率 **90%** (Seed 1249889278)，大幅减少犯规。
*   **vs BasicAgentPro (高难)**: 胜率 **> 65%** (Seed 342422587)，在顶尖对抗中占据优势。

## 🛠️ 使用说明

### 运行对战评估
修改 `evaluate.py` 中的配置，选择 Agent 和随机种子：

```python
# evaluate.py
from agents.new_agent import NewAgentPro
# ...
agent_b = NewAgentPro(n_simulations=50) # 启用 MCTS
set_random_seed(enable=True, seed=1997125078)
```

运行命令：
```bash
python evaluate.py
```

---
*Last Updated: 2026-01-06*
