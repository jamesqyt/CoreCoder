<div align="center">

# RecallForge

### 忆码工坊 · 让项目经验留在下一次编码里

**一个会使用工具、积累项目记忆，并在新任务中检索复用的终端编程 Agent。**

*Code · Remember · Retrieve · Reuse*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#quick-start)
[![Version](https://img.shields.io/badge/version-0.1.0-14B8A6?style=flat-square)](pyproject.toml)
[![Memory](https://img.shields.io/badge/Memory-SQLite%20%2B%20Qdrant-8B5CF6?style=flat-square)](#memory)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

[快速开始](#quick-start) · [看一次记忆复用](#try-memory) · [记忆机制](#memory) · [源码地图](#source-map) · [测试与演示](#testing)

</div>

<p align="center">
  <img src="assets/recallforge-workflow.svg" width="100%" alt="RecallForge 项目记忆流程：执行任务、保存有来源的记忆、混合检索、跨会话复用">
</p>
<p align="center"><sub>项目记忆工作流示意 · SQLite 保存事实，Qdrant 帮助检索，Agent 在当前任务中使用参考。</sub></p>

- **把约定留下。** 环境管理方式、测试命令、项目规范，不必每次新建对话都从头说明。
- **把经验用起来。** 关键词与向量检索找到相关记忆，经过校验后加入当前模型请求。
- **把过程看清。** 记忆有来源、有作用域、有状态；提取、替代、索引和实际注入都能查看。

---

## 能帮你做什么

| 能力 | 你可以交给它的任务 | 背后的实现 |
| :--- | :--- | :--- |
| 🛠️ 代码协作 | 阅读项目、定位问题、修改文件、执行验证 | 模型工具循环、文件与 Shell 工具 |
| 🧠 项目记忆 | 记住开发约定，纠正过时事实，跨会话复用 | 证据提取、状态维护、SQLite 持久化 |
| 🔎 资料检索 | 查文档、核对外部信息、返回来源链接 | Tavily 优先、SerpAPI 回退、网页抓取 |
| 🧩 任务扩展 | 拆分任务、调用子 Agent、连接外部工具 | 待办、子 Agent、MCP、hooks |
| 🛡️ 执行控制 | 先计划后修改、确认工具权限、撤销文件修改 | 计划模式、权限控制、检查点 |

工具由模型根据任务选择。你描述目标即可，不需要手写工具调用。

<a id="quick-start"></a>

## ⚡ 五分钟开始

### 1 · 创建环境并安装

在项目根目录执行，已有可用 Python 环境也可以直接安装：

```powershell
conda create -n recallforge python=3.11 -y
conda activate recallforge
python -m pip install -e ".[dev]"
```

需要 **Python 3.10+**。Windows 建议安装 **Git for Windows**，Shell 工具会优先使用 Git Bash。项目从本地源码安装，不要求已发布到 PyPI。

### 2 · 填写服务配置

全新配置时复制模板；已有 `.env` 直接编辑，避免覆盖密钥：

```powershell
Copy-Item .env.example .env
```

```dotenv
# 聊天模型：需支持流式输出与工具调用
RECALLFORGE_API_KEY=你的聊天服务密钥
RECALLFORGE_BASE_URL=你的OpenAI兼容服务地址
RECALLFORGE_MODEL=你的聊天模型名称

# 独立的 OpenAI 兼容文本嵌入服务
EMBED_MODEL_NAME=你的文本嵌入模型名称
EMBED_API_KEY=你的Embedding服务密钥
EMBED_BASE_URL=你的OpenAI兼容Embedding服务地址

# 已启动的本地或远程 Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
QDRANT_COLLECTION=recallforge_memory
```

**先体验聊天**只需聊天模型配置；**跑通向量记忆**还需 Embedding 与已启动的 Qdrant。记忆功能始终开启，向量服务不可用时会报告状态，并在适用时使用本地关键词召回。

<details>
<summary><strong>更多配置：Ollama、搜索服务与模型参数</strong></summary>

本地 Ollama 示例，模型名称替换为已部署且支持工具调用的模型：

```dotenv
RECALLFORGE_API_KEY=ollama
RECALLFORGE_BASE_URL=http://localhost:11434/v1
RECALLFORGE_MODEL=你的本地模型名称
```

也支持 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `DEEPSEEK_API_KEY` 等服务商变量。需要 LiteLLM 时，安装 `python -m pip install -e ".[litellm]"`，再设置 `RECALLFORGE_PROVIDER=litellm`。

联网搜索至少配置一个密钥：

```dotenv
TAVILY_API_KEY=你的Tavily密钥
SERPAPI_API_KEY=你的SerpAPI密钥
```

默认先尝试 Tavily，失败或没有结果时再尝试 SerpAPI，不是两家结果合并。搜索返回标题、链接与摘要，网页抓取工具可进一步读取页面。

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `RECALLFORGE_MAX_TOKENS` | `4096` | 单次请求输出 token 上限 |
| `RECALLFORGE_MAX_CONTEXT` | `128000` | 上下文预算，按实际模型能力设置 |
| `RECALLFORGE_TEMPERATURE` | `0` | 聊天采样温度 |
| `RECALLFORGE_MEMORY_TIMEOUT` | `15` | 单次记忆提取请求超时秒数 |
| `QDRANT_COLLECTION` | `recallforge_memory` | 集合前缀，实际名称附加嵌入版本与维度 |

Embedding 统一使用 OpenAI 兼容协议，不需要 `embed_type`；它的密钥与聊天模型独立。程序不会自动启动 Qdrant 服务。

`.env` 从启动目录向父目录查找，不覆盖已有进程环境变量。进入其他项目后，可以使用该项目的 `.env`，也可以预先设置环境变量。

</details>

### 3 · 给它第一个任务

```powershell
python -m recallforge
# 安装后也可以直接使用 recallforge
```

```text
You > 请先阅读 pyproject.toml，说明项目依赖和测试方式，不要修改文件。
You > 请检查 src 下的错误处理，先提出方案，等我确认后再修改。
You > 请查找 Python asyncio 官方文档，结合来源解释 TaskGroup 的用法。
```

进入其他项目目录后同样可以运行 `recallforge`。工具以启动目录为工作起点；需要读取其他位置的文件时，请给出明确路径。

<details>
<summary><strong>单次任务、会话恢复与权限</strong></summary>

```powershell
recallforge -p "阅读 pyproject.toml 并说明依赖用途"
recallforge --list-sessions
recallforge -r 实际会话ID
```

直接启动创建新会话，`-r` 显式恢复旧快照。跨会话的项目记忆不依赖恢复旧对话。

单次模式不提供交互式授权，未授权的工具会被拒绝；`--yes` 跳过工具确认。计划模式和权限控制提供操作约束，不构成操作系统级沙箱。

</details>

<a id="try-memory"></a>

## 🧠 看一次跨会话记忆

**第一次：把项目约定交给它。**

```text
You > 记住：本项目统一使用 venv 管理 Python 虚拟环境。
You > /memory list
You > /memory index-status
You > quit
```

检查记忆是否生效、来源是否正确。如果是候选，审核后用 `/memory confirm ID` 确认。

**第二次：重新启动，直接给任务。**

```text
You > 请为这个项目编写创建 Python 虚拟环境并安装依赖的脚本。
You > /memory recall-status
```

Agent 会尝试检索相关约定，结合当前项目文件执行任务。`recall-status` 展示命中、实际注入、预算跳过和降级原因；不要只凭模型回复判断记忆是否生效。

**约定变了：明确更正，让旧事实退出。**

```text
You > 记住：以后本项目统一使用 uv 管理 Python 环境，原来的 venv 约定作废。
You > /memory history
```

通过校验的更正会维护替代关系；不确定或冲突内容保留为候选，不直接覆盖有效约定。以上为操作流程示例，实际输出取决于模型与服务状态。

<a id="memory"></a>

## 记忆是怎样运转的

### 写入：从交互中留下可复用的事实

```text
用户 / 工具消息 → 保存交互与快照 → 增量提取 → 证据与冲突校验
                                                ↓
                               SQLite 记忆 + 审计 + 提取进度
                                                ↓
                                  索引任务 → Embedding → Qdrant
```

“记住”“以后统一使用”等明确表达尝试即时提取；普通交互通常累计四轮处理一批，正常退出或重置时补处理一个有界批次。模型提出 `ADD / REPLACE / INVALIDATE / NOOP` 建议，代码负责验证证据和状态，再事务提交。

| 分层 | 保存什么 | 解决什么问题 |
| :--- | :--- | :--- |
| `MessageRecord` | 消息、轮次、序号、来源与截断状态 | 追踪实际交互和提取证据 |
| `SessionState` | 工作上下文、待办、计划模式和轮次状态 | 恢复可以继续执行的会话 |
| `Memory` | 正文、类别、范围、事实键、证据与状态 | 跨会话复用项目知识 |
| 索引管理记录 | 索引目标、代次、上传和删除任务 | 跟踪远程同步与失败恢复 |

### 读取：把相关记忆交给当前任务

```text
当前任务 → 关键词候选 + 向量候选 → 回查 SQLite → 去重与 RRF 排序
                                                        ↓
                                   Top-K → 预算检查 → 临时参考块 → 模型
```

SQLite 保存记忆正文和有效状态，Qdrant 只保存向量与定位元数据。远程命中必须回查本地状态；当前写入接口不向 Qdrant 保存正文 `text`，但生成向量仍需将文本发送给 Embedding 服务。

默认最多召回 **5 条**，参考块最多约 **1500 个估算 token**，同时受剩余上下文预算限制。发送前再次校验，允许没有适用结果。参考块不进入 `self.messages`，避免把召回内容重复提取成新记忆。

<details>
<summary><strong>类型、作用域、可靠性与实现边界</strong></summary>

- **类型**：`semantic`（事实与约定）、`episodic`（事件与经验）、`procedural`（操作方法）。
- **范围**：`project`、`path`、`session`，按当前项目、明确路径及会话判断适用性。
- **状态**：`candidate`、`active`、`superseded`、`invalid`；仅有效且适用的记忆参与召回。
- **证据**：来源选自正常用户和工具消息；模型自己的最终回复不直接作为事实证据。明确完整的短用户约定满足条件时可以自动生效，其他内容可留待审核。
- **同步**：索引任务持久化，支持失败退避与旧向量删除。当前在对话结束、管理操作等节点执行有限批次，并非常驻后台线程。
- **降级**：向量服务故障时保留本地事实，使用可用的关键词结果；失效的远程命中经 SQLite 回查后排除。
- **预算**：提取、关键词扫描、候选集合均有上限；大规模记忆库可能出现部分召回，目前没有独立重排模型。
- **使用边界**：当前用户要求和工具权限优先；记忆不能代替当前文件检查，也不保证模型每次正确遵循。

</details>

## 常用命令，按场景查

| 场景 | 命令 |
| :--- | :--- |
| 控制执行 | `/help` · `/plan` · `/diff` · `/undo` |
| 管理上下文 | `/tokens` · `/compact` · `/reset` |
| 保存与恢复 | `/save` · `/sessions` · `/pin` · `/unpin` |
| 查看记忆 | `/memory list` · `/memory show ID` · `/memory history` |
| 审核与撤销 | `/memory confirm ID` · `/memory reject ID` · `/memory invalidate ID` |
| 排查提取 | `/memory status` · `/memory retry` |
| 查看检索效果 | `/memory recall-status` |
| 维护向量索引 | `/memory index-status` · `/memory index-sync` · `/memory reindex` |
| 数据与扩展 | `/storage` · `/storage clean` · `/mcp` |
| 正常退出 | `quit` |

`/reset` 新建会话，不清空项目长期记忆。`index-sync` 遵守退避时间，一次执行不保证处理全部积压；`/memory list` 返回有限记录，特定记忆使用 `show ID` 查看。

<details>
<summary><strong>数据存在哪里？怎样控制磁盘占用？</strong></summary>

默认目录为 `<项目根目录>/.recallforge-data/`，会话、消息、记忆、证据、审计与索引管理表位于 `state.sqlite3`；同目录还可能包含输入历史、检查点、同步锁和运行配置。

```dotenv
RECALLFORGE_DATA_DIR=E:/RecallForgeData/my-project
```

显式更改目录不会自动搬迁已有数据。项目根目录取启动位置向上最近的 `.git` 所在目录，非 Git 项目使用启动目录；项目 ID 根据根目录路径生成，移动项目会改变身份。

| 容量策略 | 默认值 | 配置项 |
| :--- | :--- | :--- |
| 单消息 | 32 KiB | `RECALLFORGE_MESSAGE_BYTES` |
| 会话快照 | 512 KiB | `RECALLFORGE_SNAPSHOT_BYTES` |
| 单会话 | 8 MiB | `RECALLFORGE_SESSION_BYTES` |
| 总预算 | 200 MiB | `RECALLFORGE_TOTAL_BYTES` |
| 历史保留 | 14 天 | `RECALLFORGE_HISTORY_DAYS` |

这些是应用存储预算，不是整个目录的物理大小硬限制。容量参数以字节填写，历史保留以天填写。

上下文压缩管理模型请求大小，存储策略管理持久化大小。恢复会话加载已保存的工作快照，可能包含摘要或截断标记；不会展开全部原始历史，也不会重放执行结果未知的工具。

</details>

<a id="source-map"></a>

## 🧩 源码地图

```text
recallforge/
├── cli.py / __main__.py       命令行入口
├── agent.py                  模型、工具与记忆调度
├── llm.py / context.py        模型接口、用量与上下文压缩
├── messages.py / session.py   消息记录与恢复快照
├── storage.py / retention.py  项目身份、数据目录与容量策略
├── state_store.py            SQLite 事务、事实维护与审计
├── memory/
│   ├── models.py             记忆与来源数据模型
│   ├── extraction.py         提取、证据与冲突校验
│   ├── service.py            提取调度、召回注入、管理命令
│   ├── embeddings.py         OpenAI 兼容文本嵌入
│   ├── vector_store.py       Qdrant 接口
│   ├── index_store.py        索引任务与同步状态
│   ├── indexing.py           上传、删除与失败重试
│   └── retrieval.py          混合检索与 Top-K
├── tools/                    文件、Shell、搜索、待办、子 Agent
└── mcp.py / mcp_http.py       外部 MCP 服务接入
examples/                     可运行示例
tests/                       自动化与可选真实服务测试
```

从 [`Agent.chat()`](recallforge/agent.py) 开始，顺着两条路径阅读：

- **留下记忆**：`MemoryService.process()` → `extract()` → `commit_extraction()` → `IndexSynchronizer.sync()`。
- **使用记忆**：`MemoryRetriever.recall()` → `context_message()` → `Agent._full_messages()` → `LLM.chat()`。

<a id="testing"></a>

## 🧪 测试与演示

**自动化测试**

```powershell
python -m pytest tests/ -q
```

普通测试使用模型与服务替身、隔离存储及本地协议测试服务器，覆盖工具循环、会话恢复、记忆维护、索引失败恢复、混合召回和注入预算。真实模型用例按条件开启，默认跳过；可选依赖也可能影响用例是否运行。

<details>
<summary><strong>脚本化演示：工具循环、子 Agent、计划与 hooks</strong></summary>

```powershell
python -m recallforge --demo
python -m examples.multi_agent_demo
python -m examples.plan_hooks_demo
```

演示使用脚本化模型响应，会创建临时工作文件；它们仍沿用正常记忆流程，从已有有效记忆且配置服务的项目运行时，可能调用真实 Embedding/Qdrant。建议在独立实验目录中执行。

</details>

<details>
<summary><strong>真实 Embedding 与 Qdrant 接口验证</strong></summary>

填写服务配置后执行：

```powershell
python -m examples.memory_demo
```

示例发送合成文本，使用独立项目 ID 验证向量写入、搜索和删除，并尝试清理本次向量点，保留集合。完整的自动调度与注入链路可以按照上面的[跨会话示例](#try-memory)观察。

</details>

<details>
<summary><strong>本地 Ollama 的记忆提取验收</strong></summary>

先部署模型，再显式开启：

```powershell
$env:RECALLFORGE_MEMORY_LIVE="1"
$env:RECALLFORGE_MEMORY_LIVE_MODEL="你的本地模型名称"
python -m pytest tests/test_memory_live.py -q
Remove-Item Env:RECALLFORGE_MEMORY_LIVE
```

该测试连接 `http://127.0.0.1:11434/v1`，验证真实模型的提取与维护；不替代 Embedding/Qdrant 接口验证。

</details>

## 后续方向

- [ ] 可重复的记忆评测集：召回质量、事实更正与任务完成效果。
- [ ] 后台索引调度：缩短同步对交互等待时间的影响。
- [ ] 记忆审查界面：更直观地查看证据、冲突和失效关系。

当前以单机项目开发为主，尚未实现多用户权限系统和图数据库。测试覆盖工程行为，模型效果仍需单独评测。

---

## 致谢与许可

本项目基于 [CoreCoder](https://github.com/he-yufeng/CoreCoder) 二次开发，沿用基础 Agent 循环、模型与工具接口、权限、子 Agent 和 MCP 等能力；扩展重点是 **SQLite 会话治理、证据化长期记忆、Qdrant 同步、混合召回与预算注入，以及联网搜索**。

采用 [MIT License](LICENSE)，保留上游版权声明。

<div align="center">

<sub>RecallForge · 把这一次的项目经验，带进下一次任务。</sub>

</div>
