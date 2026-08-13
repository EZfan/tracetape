<p align="center">
  <h1 align="center">🎯 TraceTape</h1>
  <p align="center">
    <strong>录制 Agent 轨迹一次。离线回放。对比行为差异。诊断失败原因。</strong>
  </p>
  <p align="center">
    面向随机性 AI Agent 的本地优先执行与回归测试基础设施。
  </p>
  <p align="center">
    <a href="https://github.com/EZfan/tracetape/actions"><img src="https://github.com/EZfan/tracetape/actions/workflows/test.yml/badge.svg" alt="测试"></a>
    <a href="https://github.com/EZfan/tracetape/actions"><img src="https://github.com/EZfan/tracetape/actions/workflows/lint.yml/badge.svg" alt="Lint"></a>
    <img src="https://img.shields.io/pypi/pyversions/tracetape" alt="Python">
    <img src="https://img.shields.io/pypi/l/tracetape" alt="许可证">
    <a href="README.md">English</a>
  </p>
</p>

---

## 为什么需要 TraceTape？

Agent 的行为是**非确定性的**。调试一次运行不应该需要重建整个实时环境。TraceTape 将一次不稳定的 Agent 运行转化为一个**确定性、离线、可回放的工件**——并精确告诉你：两次运行在哪里产生了分歧、代码变更是否导致了行为回归、以及哪一条记录的观测值对结果有决定性影响。

## 快速开始

```bash
pip install tracetape              # 核心零依赖
pip install "tracetape[openai]"    # + OpenAI 适配器
```

```bash
# 1. 录制一次实时运行
tt record demo -- python agent.py

# 2. 离线回放（无需 API key，无需网络，0 次上游调用）
tt replay demo -- python agent.py

# 3. 对比两次运行，定位第一个行为分叉点
tt diff v1 v2
```

<details>
<summary>📖 完整 CLI 命令</summary>

```bash
tt record     NAME -- CMD           # 录制实时运行
tt replay     NAME -- CMD           # 严格离线回放
tt fork       SRC --at N -- CMD     # 回放前缀 → 干预 → 实时续跑
tt experiment SRC --at N -- CMD     # control ×n / treatment ×n 对照实验
tt inspect    NAME                  # 查看某次运行的 span 表
tt diff       A B [--outcome]       # 结构化 + 结果差异对比
tt check      RUN --invariants F    # 行为不变量检查
tt baseline   create NAME ...       # 冻结分布基线
tt regress    BASELINE ...          # 分布级回归检测
tt log        [--graph]             # 运行谱系树
tt list                              # 列出所有运行
tt diagnose   FAIL --reference PASS # 反事实敏感度扫描
```
</details>

## 九层原语流水线

```
record → replay → diff → fork → experiment → check → baseline → regress → diagnose
```

每一层都是薄而可组合的。你可以使用任意子集。

| 原语 | 回答的问题 |
|---|---|
| `record` / `replay` | 我能在离线、0 次上游调用的情况下重跑吗？ |
| `diff` | 两次运行在哪里第一次产生分歧？ |
| `fork` | 如果我在第 N 步改变一件事——后续行为会不会不同？ |
| `experiment` | 差异是真的，还是仅仅是随机噪声？（control ×n vs treatment ×n，bootstrap CI） |
| `check` | 这次运行满足我的行为不变量吗？ |
| `baseline` / `regress` | 我的 Agent 跨代码变更是否回归了？（分布级，带 CI + CI 退出码） |
| `diagnose` | 哪条记录的观测值对结果有决定性影响？（反事实移植扫描） |

## 工作原理

```
                     ┌─────────────────┐
                     │    Agent 代码    │
                     └────────┬────────┘
                              │ 显式插桩
              ┌───────────────┴───────────────┐
        ┌─────▼──────┐                 ┌──────▼─────┐
        │ @vcr.tool  │                 │ vcr.openai │  (httpx 传输层)
        └─────┬──────┘                 └──────┬─────┘
              └──────────────┬────────────────┘
                             ▼
                    ┌────────────────┐  脱敏 → 规范化 → match_key
                    │  Span Runtime  │
                    └───────┬────────┘
                            ▼
                    ┌────────────────┐  .tracetape/runs/<name>/
                    │  Trace Store   │    manifest.json + events.jsonl + blobs/
                    └───────┬────────┘
              ┌─────────────┼──────────────┐
              ▼             ▼              ▼
        ┌──────────┐  ┌──────────┐  ┌───────────┐
        │  回放     │  │  对比     │  │   分叉     │
        │ (严格)    │  │ (LCS)    │  │ (混合)     │
        └──────────┘  └──────────┘  └─────┬─────┘
                                           ▼
                                    ┌─────────────┐
                                    │  实验 + 诊断  │  control/treatment
                                    │              │  + bootstrap CI
                                    └─────────────┘
```

## 关键设计决策

- **核心零依赖。** 运行时没有第三方依赖。`openai` 是可选扩展。
- **显式插桩，不 monkeypatch。** `@vcr.tool` 和 `vcr.openai(client)` — 你主动选择。
- **文件优先。** JSONL 事件日志 + 内容寻址 blob。无数据库，无服务器。Git diff 友好。
- **严格回放。** 任何分歧都抛出 `ReplayMismatch`，带渲染好的预期 vs 实际诊断。无模糊匹配。
- **隔离分叉。** `tt fork` 将工作区状态恢复到**临时目录** — 你的真实代码库永不被触碰。
- **保守统计。** Bootstrap CI，不迷信 p 值。工程阈值 + 不确定性估计。

## 库 API

```python
from tracetape import VCR

vcr = VCR("research-demo")


@vcr.tool  # 插桩任意同步/异步函数
def search(query: str) -> str:
    return real_search(query)


with vcr.run():  # 在此块内录制（或回放）
    result = my_agent(search)
```

### 配合 OpenAI SDK

```python
from openai import OpenAI
from tracetape import VCR

vcr = VCR("llm-demo")
client = vcr.openai(OpenAI())  # 在 httpx 传输层拦截

with vcr.run():
    r = client.chat.completions.create(model="gpt-4o", messages=[...])
```

回放时**零次**上游调用 — 连 API key 都不需要。

## 基准测试

`python benchmark/bench.py` — 100 条合成轨迹，纯 CPU：

| 指标 | 值 |
|---|---|
| 回放保真度 | **100%** |
| 首次分叉定位准确率 | **100%** |
| 回放上游调用次数 | **0** |

## 诚实的创新定位

Agent 的录制/回放已是一个拥挤的领域（vcrpy、agent-vcr 变体、agrepl）。TraceTape 的贡献在于**干净地组合**了以下能力：

1. 两条 Agent 轨迹的**成对结构对齐**（基于 `(kind, name)` token 的 LCS）
2. **状态隔离的可分叉执行**（回放前缀 → 干预 → 实时续跑，工作区检查点）
3. 带 bootstrap CI 的**受控实验**（control ×n vs treatment ×n，相同前缀状态）
4. **分布式行为回归检测**（基线 + 契约 + CI + 退出码）
5. **反事实敏感度诊断**（观测值移植扫描）

所用算法（LCS、bootstrap）都有数十年历史。价值在于**窄、正确、可组合**的工程设计 — 而非新算法。

## 版本历史

| 版本 | 功能 |
|---|---|
| v0.1 | 录制 / 回放 / 对比（70 个测试） |
| v0.2 | 可分叉回放 + 加固（90 个测试） |
| v0.2.1 | 工作区检查点 + 隔离分叉 + 实验（94 个测试） |
| v0.3 | 行为不变量 + `tt check`（97 个测试） |
| v0.4 | 分布式回归（基线、契约、范围不变量）（105 个测试） |
| v0.4.2 | 正确性闭环（深层指纹、渲染修复、MaxValue CI）（125 个测试） |
| **v0.5** | **反事实敏感度诊断**（139 个测试） |

## 贡献

参见 [CONTRIBUTING.md](CONTRIBUTING.md)。运行 `pip install -e ".[dev]"` 后执行 `pytest -q`。

## 许可证

MIT。
