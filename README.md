# Smooth Code

Smooth Code 是一个使用 DeepSeek API 的终端 Coding Agent，支持流式工具调用、持久会话、MCP、长期记忆和 Agent Teams。

## 安装与运行

在项目根目录运行以下 PowerShell 命令。uv 会根据 `.python-version` 选择 Python 3.12。

```powershell
uv sync --locked
uv run smooth-code --help
Copy-Item auth.example.json auth.json
```

在本地 `auth.json` 中填入 DeepSeek API Key，示例模型为 `deepseek-flash`。`auth.json` 已由 Git 忽略。API Key 只用于 HTTPS 认证。`config.toml` 可以设置超时、重试、日志等级、上下文窗口和最大输出 Token。省略输出上限会使用服务端默认值，上下文窗口配置用于校验输出上限。

```powershell
uv run smooth-code chat "用一句话介绍 Python。"
uv run smooth-code chat --no-stream --system "用简体中文回答。" "什么是 HTTP？"
```

流式模式边接收边输出普通文本。日志和错误写入标准错误，便于将标准输出重定向到文件。

## 交互终端

在交互终端运行 `uv run smooth-code` 或 `uv run smooth-code shell`。直接输入任务会在当前会话继续对话，首次输入时创建会话。

Agent 在交互终端中用 Rich 渲染 Markdown 回答，包括标题、列表、表格和代码块。默认随模型输出刷新，使用 `--no-stream` 时在回答完成后渲染。将输出重定向到文件或管道时会保留 Markdown 源文本。

| 命令 | 用途 |
| --- | --- |
| `/new`、`/sessions`、`/use ID` | 创建、列出和选择会话 |
| `/resume [ID]` | 恢复未完成任务，可加 `--retry-tool CALL_ID` 或 `--skip-tool CALL_ID` |
| `/permission [default\|plan\|trust]` | 查看或切换当前终端进程中新任务的权限 |
| `/memory [user\|project]` | 查看长期记忆，默认显示项目级记忆 |
| `/compact [ID]`、`/status [ID]` | 手动压缩已完成的会话，或查看最近状态和指标 |
| `/help`、`/exit` | 显示帮助或退出 |
| `/mcp_github_token` | 隐藏输入并保存 GitHub MCP 令牌 |

任务执行期间按 Ctrl+C 会返回交互提示符。工具进度和权限确认显示在 stderr，模型正文继续流式输出到 stdout。

## Agent Loop

```powershell
uv run smooth-code agent "请用计算器计算 17 × 23。"
uv run smooth-code agent --no-stream "计算 17 × 23。"
```

`agent` 在一轮任务内保留对话上下文。连续的计算和已声明并行安全的本地读取最多四路并发。写入、命令和 MCP 调用保持顺序，每项调用都经过现有权限检查。结果按模型原始调用顺序回填。默认逐步流式显示模型正文，`--no-stream` 只显示最终回答。

可在启动目录的 `AGENTS.md` 中定义主 Agent 的角色和规则。交互终端、`agent` 和 `session resume` 每轮读取一次，文件修改后下一轮生效。即使指定 `--workspace`，仍从启动目录读取。文件内容排在系统消息开头，后接显式设置的 `--system` 和当轮的动态上下文。持久会话可以在 `requests/request_*.json` 中查看实际发送的系统消息。

`config.toml` 的 `[agent]` 可用 `max_steps` 限制单轮逻辑模型请求次数，用 `turn_timeout_seconds` 设置整轮执行时限。省略某项即取消该项上限。模型请求、API 重试和工具执行计入时限。等待工具审批时暂停计时，用户作出决定后继续使用剩余时间。按 Ctrl+C 可中断任务，退出码为 130。

## Agent 技能

在 `src/smooth_code/skills/<技能目录>/SKILL.md` 添加 UTF-8 技能文件，使用 YAML 头部声明 `name` 和 `description`。名称使用小写字母、数字和连字符。工具按 `name` 查找技能，目录可以带版本号。现有技能可通过「用 dev-god 技能分析这个问题」或「用 skill-creator 技能帮我设计一个技能」请求使用。

交互终端、`agent` 和 `session resume` 每轮从 Smooth Code 的安装目录扫描技能。系统消息先保留 `AGENTS.md`，随后提供技能名称和简介。Agent 可用 `LoadSkill` 读取完整说明，用 `ReadSkillResource` 读取同一技能目录下的 UTF-8 文本，例如 `references/workflows.md`。这些工具只读取文本，技能中的操作仍使用现有工具及其权限。

## 会话管理

`agent` 默认创建会话，ID 写入 stderr。使用 `--session <ID>` 在同一工作区继续对话，或用 `--no-session` 临时运行。`--system` 只在会话首轮设置。使用其他工作区时，为 `agent` 和 `session` 的各子命令传入同一个 `--workspace`。

```powershell
$id = uv run smooth-code session new
uv run smooth-code agent --session $id "检查工作区的项目结构。"
uv run smooth-code agent --session $id "继续刚才的分析。"
uv run smooth-code session list
uv run smooth-code session show $id
uv run smooth-code session status $id
uv run smooth-code session compact $id
uv run smooth-code session export $id --output conversation.jsonl
uv run smooth-code session delete $id
```

会话存放在 Smooth Code 启动目录的 `data/sessions/`，由 Git 忽略。Windows 启动器从 Smooth Code 仓库启动，因此在其他项目中运行时也使用仓库里的会话目录。会话按工作区隔离。旧版在外部工作区创建的会话文件保留在原位置。会话目录包含原始消息、每次 DeepSeek 请求正文、运行事件、进度和工具结果。`ReadToolOutput` 使用当前会话独立的输出目录，普通文件工具无法访问会话存储。`summary.json` 保存已提交的结构化摘要及原始历史覆盖范围。

中断后运行 `uv run smooth-code session resume $id`。恢复会沿用已提交的工具结果。工具已开始写入或执行命令但结果未知时，先核查工作区，再用 `--retry-tool <调用ID>` 经权限检查重试，或用 `--skip-tool <调用ID>` 将结果标记为未知并继续。恢复继承该轮权限模式，可用 `--permission-mode` 覆盖。同一会话一次只允许一个进程操作。

`session status` 可以在任务运行期间查看最近保存的状态与累计指标。统计区分 HTTP 尝试和 Agent 步数，也分开显示输入估算和服务端 Token 用量。配置 `[logging].level = "INFO"` 可在 stderr 观察指标事件。旧会话可能没有这些指标。手动压缩沿用自动压缩的保留规则，跳过触发阈值，并适用于已经结束当前任务的会话。

## 工作区工具

```powershell
uv run smooth-code agent --workspace 'D:\Projects\my-project' '找出 README 中的安装命令。'
```

默认工作区为启动目录。设置 `--workspace` 后，Smooth Code 仍从启动目录加载 `config.toml` 和 `auth.json`。内置文件、搜索、Git 和 Python 工具接受相对于工作区的路径及本机绝对路径。工作区外路径按权限模式处理，工具以绝对路径返回外部文件和目录。所有模式都拒绝 `..`、链接别名，以及 `auth.json`、`.git`、授权库和 Python 运行时等受保护位置。会话输出、MCP 和团队 Agent 使用各自的路径边界。

| 工具 | 行为 |
| --- | --- |
| `calculator` | 对两个数字进行加、减、乘、除，使用双精度浮点数 |
| `ReadFile` | 分页读取 UTF-8 文本，行号从 1 开始 |
| `WriteFile` | 在已有目录中创建 UTF-8 文件，传 `overwrite=true` 可覆盖 |
| `EditFile` | 替换唯一匹配的文本，或用 `edits` 一次提交同一文件内最多 20 处精确替换 |
| `DeleteFile` | 按路径直接删除一个普通文件，成功时返回路径 |
| `ListDirectory` | 列出直接子项的名称和类型 |
| `SearchFiles` | 使用相对 glob 查找文件，支持过滤和分页 |
| `SearchText` | 搜索字面文本或正则，返回路径、行号、匹配预览和可选上下文 |
| `GitStatus` | 只读查看本地 Git 已暂存、未暂存和未跟踪文件 |
| `GitDiff` | 只读查看工作区或暂存区差异，可限定文件或目录 |
| `FindDefinition` / `FindReferences` | 对 Python 文件执行静态定义与引用查询，外部文件按单文件分析 |
| `GetDiagnostics` | 获取单个 Python 文件的语法诊断 |
| `GetPythonPackageVersion` | 读取已安装包的版本元数据。可选择 Smooth Code 当前 Python 环境（`current`）或工作区根目录的 `.venv`（`workspace`） |
| `RunCommand` | 执行通过权限检查的本地程序，返回 stdout、stderr 和退出码 |
| `ReadToolOutput` | 按行、字符偏移或关键词读取本次运行归档的工具结果 |

目录工具最多返回 100 项，搜索默认每页返回 100 项。搜索支持相对于搜索目录的 glob，通过 `include` 和 `exclude` 过滤结果。目录搜索默认跳过隐藏文件和工作区 `.gitignore` 忽略的路径，可用 `include_hidden` 或 `include_ignored` 调整，工作区保护规则始终生效。结果有 `next_cursor` 时，将其作为下一次调用的 `cursor` 并保留原查询条件。`SearchText` 默认字面匹配，设置 `regex: true` 使用正则，`context` 可返回命中行前后各最多 5 行。

搜索优先使用随平台安装轮提供的 ripgrep，其次使用系统 `PATH` 中的 `rg`，最后使用 Python 搜索。外部搜索限定在获准的文件或目录内，并从搜索目录开始应用 `.gitignore`。运行搜索无需下载。用 `uv run --no-sync python scripts/build_rg_wheel.py win_amd64` 可构建 Windows x64 安装轮。脚本也支持 Windows ARM64、Linux x64/ARM64 和 macOS x64/ARM64 的平台标签。所有安装轮均可在同一构建主机生成。

文件读取每页默认 200 行，最多返回 64 KiB 的完整文本行。批量编辑用 `edits` 提交一组 `old_text` 和 `new_text`，各项基于原始文件匹配。全部匹配唯一且范围不重叠时才写入。Git 只读工具在 Plan 模式中也可用，且无需 MCP。`GitDiff` 默认查看未暂存差异，使用 `scope: "staged"` 查看暂存区。Python 导航接收从 1 开始的行、列坐标，处理 `.py` 与 `.pyi` 文件。静态分析不会执行项目源码，动态引用结果可能不完整。

`RunCommand` 用 `executable` 指定程序、用 `args` 逐项传参。例如 `{"executable":"git","args":["status","--short"]}` 或 `{"executable":"python","args":["-m","pytest","-q"]}`。`cwd` 默认是工作区根目录，`timeout_seconds` 默认是 30 秒。工具直接启动单个程序，参数不会被解析为管道、重定向或命令串联。Windows 直接启动 `.exe` 或 `.com` 文件。`python` 和 `python.exe` 使用 Smooth Code 当前的解释器。工作区检查限定命令的起始目录，子进程按当前操作系统用户权限运行。

对于可静态识别的直接递归删除，权限检查会拦截针对文件系统根目录、工作区根目录及其上级的操作。动态命令或脚本仍按原有权限模式处理。命令超时或取消时会清理进程树。长命令输出保留首尾预览，并通过 `stdout_path` 或 `stderr_path` 提供可用 `ReadToolOutput` 查看且已脱敏的归档。每个输出流的归档上限为 4 MiB。

## 工具输出归档

单项输出超过 50,000 个字符时，完整结果保存到 `tool_outputs/`。同一次模型请求返回的多项工具调用合计超过 100,000 个字符时，按输出从大到小归档，直到剩余原文不超过 50,000 个字符。模型收到摘要、相对路径、字符数和文件字节数。持久会话保留原始 transcript 和精简上下文，`--no-session` 使用命令结束时清理的临时目录。

摘要使用独立的 DeepSeek 请求，每轮最多六次、每项最终摘要最多 1,200 字符。超过 500,000 字符的结果在预算允许时使用分段摘要。预算不足、超时或摘要失败时使用确定性的首尾预览。持久会话也记录摘要请求，它们占用整轮时间及 API 用量。

`ReadToolOutput` 支持以下组合。用归档消息中的相对 `path` 读取，每页最多返回 4,000 个字符。

| 用途 | 参数 |
| --- | --- |
| 读行范围 | `path`、`start_line`、可选 `end_line` 或 `max_lines`，行号从 1 开始 |
| 读字符范围 | `path`、`start`、`length`，字符偏移从 0 开始 |
| 查找字面关键词 | `path`、`query`、可选 `start`、`case_sensitive`、`max_matches` |

按行分页时使用 `next_line`。超长单行或关键词分页使用 `next_offset` 作为下一次调用的 `start`。

## 权限模式

```powershell
uv run smooth-code agent --permission-mode plan '审阅项目结构并给出修改计划。'
```

`--permission-mode` 覆盖 `config.toml` 中的 `[permissions].mode`。默认是 `default`。

| 模式 | 工具行为 |
| --- | --- |
| `default` | 自动允许计算、工作区内读取和 Python 版本查询，以及在工作区内新建、编辑、覆盖和删除单个文件。直接运行工作区内的受支持脚本也可免审批，其余命令和工作区外访问需要已有授权或交互确认 |
| `plan` | 允许计算、读取和 Python 版本查询，外部读取和外部 `cwd` 的版本查询需要授权。普通命令和所有写入均被拒绝 |
| `trust` | 自动允许通过路径和工具检查的操作，包括工作区外访问 |

默认模式下，可免审批直接运行工作区内已存在的脚本。支持 Smooth Code 自带的 Python 解释器，以及 PATH 中工作区之外的 Bash、sh、Node.js、PowerShell（`-File`）、Ruby、Perl 和 PHP。示例包括 `python -X utf8 attention.py`、`node build.mjs` 和 `pwsh -File build.ps1`。命令的工作目录也须位于工作区内，脚本路径仍须通过受保护路径和链接检查。内联命令、Python 模块入口和其他命令形式按普通命令审批。子进程按当前操作系统用户权限运行。

终端确认显示工具、目标和参数，并标出工作区外访问。`RunCommand` 按显式 `cwd` 判断是否涉及外部工作目录。选择 `a` 允许一次、`p` 永久允许或 `d` 拒绝。交互式 Shell 还可按 `s` 在当前会话内复用授权，即使切换到其他会话再切回来也有效，退出 Shell 后失效。较长参数可用 `v` 展开。Windows 上按单键选择，其他终端输入选项后按 Enter。无交互终端时需要确认的调用会被拒绝。

命令黑名单优先于所有模式和永久授权。内置条目包括 `format`、`diskpart`、`mkfs`、`mkfs.*`、`shutdown`、`reboot`、`poweroff` 和 `halt`。在 `config.toml` 的 `[permissions]` 段设置 `command_denylist = ["example.exe"]` 可以追加程序名。匹配忽略大小写和 Windows 后缀，并检查直接请求的名称及解析后的文件名。普通 Agent 和团队工作 Agent 使用同一份规则。黑名单的检查范围是 Agent 直接启动的程序。

永久授权只匹配同一工作区、工具、操作、目标及参数。规则指纹保存在当前用户的 `SmoothCode/permissions/rules.sqlite3`，Windows 使用 `%LOCALAPPDATA%`，其他平台使用 `$XDG_CONFIG_HOME` 或 `~/.config`。用户可在 Smooth Code 关闭后移除该数据库以清除永久授权。

## 上下文管理

`[context].compress_threshold_tokens` 默认为 `350000`。如果配置了更小的模型窗口，Agent 会先为输出预留额度，并根据实际输入预算提前压缩。自定义端点或未知模型可以用 `[llm].context_window` 和 `max_output_tokens` 指定边界。

客户端按请求正文估算输入 Token，包含消息、MCP 目录和工具定义。项目根目录有可用的 `deepseek_v4_tokenizer/tokenizer.json` 时使用本地分词器，否则按 UTF-8 字节做保守估算。会话事件保存实际发送请求的估算值和计数方法。可将日志级别设为 `INFO` 查看这些估算。

压缩保留原始 System Prompt、最近五轮完整交互和当前进行中的整轮交互。独立的非流式请求合并旧摘要与新增历史，压缩前后的请求快照保存在会话目录。原始消息仍可通过 `session show` 或 `session export` 查看。Agent 可以用 `ReadArchivedMessage` 分页读取当前会话摘要引用的用户消息。

摘要生成失败时，剩余输入预算充足的会话会沿用已提交的摘要和待压缩历史。输入超出预算或摘要失败且模型窗口未知时，可以调整模型或配置后使用 `session resume` 继续。受保护的最近对话和工具事务会作为整体保留。

## 长期记忆

已保存会话的 Agent 轮次成功后，Smooth Code 会在输出最终回答后另外发起一次 DeepSeek 请求，提取和更新可复用信息。分析时限为 10 秒，失败后仍保留已完成的任务结果。用户级只提取用户明确表达且长期适用的偏好与纠正，项目级保存当前工作区的技术知识、约束和参考信息。

用户级 `memory.md` 在 Windows 位于 `%LOCALAPPDATA%/SmoothCode/data/`，其他平台位于 `$XDG_CONFIG_HOME/SmoothCode/data/`，未设置时使用 `~/.config/SmoothCode/data/`。项目级文件位于 Smooth Code 启动目录的 `data/project_memory/<工作区标识>/memory.md`，默认由 Git 忽略。Windows 启动器使用 Smooth Code 仓库作为启动目录。工作区标识根据绝对路径生成，移动项目后会使用新的标识。旧版写在工作区里的项目记忆保留在原处，新位置从空白开始。新任务自动召回用户级记忆，Agent 可用 `SearchMemory` 按需查询当前项目的记忆。

在 `config.toml` 中设置 `[memory].update_enabled = false` 可以保留召回并关闭自动更新，设置 `[memory].enabled = false` 可以关闭两项功能。Plan 模式仅召回，`--no-session` 隔离长期记忆的读取与写入。

```powershell
uv run smooth-code memory show --scope user
uv run smooth-code memory show --scope project --workspace .
uv run smooth-code memory clear --scope project --id <memory-id>
uv run smooth-code memory clear --scope user
```

清理默认需要确认，脚本可显式传入 `--yes`。记忆条目保留来源会话和消息 ID。清理只影响记忆库，原始会话记录及其已保存的请求快照继续保留。

## MCP 渐进式加载

`agent` 和 `session resume` 启动时并行连接 Context7、GitHub、Serena、Fetch 和 Git。单个服务缺少凭据、超时或连接失败时，Agent 会在 stderr 报告该服务的状态，并继续使用可用服务和内置工具。`--no-mcp` 关闭本次连接，`config.toml` 的 `[mcp]` 可关闭默认连接或调整启动及调用时限。

| 服务 | 连接与本阶段可调用工具 |
| --- | --- |
| Context7 | 官方 HTTPS 服务。可选设置 `CONTEXT7_API_KEY`。可加载 `resolve-library-id`、`query-docs` |
| GitHub | 官方 HTTPS 只读服务。需要 `GITHUB_PERSONAL_ACCESS_TOKEN`。可加载 `get_me`、`get_file_contents` |
| Serena | `uvx` 启动固定版本，在临时项目中读取经工作区权限检查的文件副本。可加载 `read_file` |
| Fetch | `uvx` 启动固定版本。`fetch` 接受公开的 HTTPS URL |
| Git | `uvx` 启动固定版本。工作区需要是含本地 `.git` 目录的 Git 仓库根目录。可加载 `git_status` |

在交互终端输入 `/mcp_github_token`，按提示粘贴 GitHub 令牌并回车。命令会将令牌保存到启动目录中已有的 `auth.json` 的 `GITHUB_PERSONAL_ACCESS_TOKEN` 字段，下次连接 GitHub MCP 时生效。令牌以明文写入该文件，输入时隐藏。若同名环境变量也已设置，优先使用环境变量。

Context7 从本机环境变量 `CONTEXT7_API_KEY` 获取凭据。初次使用本地预设时，uvx 可能下载对应软件包，Serena 使用 Python 3.13；Smooth Code 本身仍用 Python 3.12。

新会话的首个请求只收到 MCP 工具目录和 `LoadMCP`。已审核工具经 `LoadMCP` 注册后，下一次模型请求才收到它的完整参数 Schema。已有会话重新打开时会按在线定义版本恢复已加载项。MCP 工具调用与内置工具走相同的权限和会话记录流程。

## Agent Teams

在项目目录下运行 `smooth-code` 后，直接输入「创建团队，分别重构配置模块和补充测试，完成后整合」。组队需要一个干净、已有提交的 Git 分支，从仓库子目录也可以发起。主 Agent 会展示任务图、每项任务对应的队友、验收标准与测试命令。可以在提示词中指定测试命令，也可以让 Agent 根据仓库线索建议。

用 `/team approve ID` 确认方案或当前待执行的测试，用 `/team deny ID` 拒绝，`/team status [ID]` 查看进度。团队在后台工作，主 Agent 会自动汇报任务结果和需要确认的事项。你可以继续在当前会话里让主 Agent 给指定队友发消息。计划权限模式只展示方案。

退出后可在原项目重新启动，用 `/sessions` 和 `/use ID` 找到原对话，再执行 `/team resume TEAM_ID`。如果任务在执行中断，先核查保留的工作树，再用 `/team retry TEAM_ID TASK_ID` 让原队友从已确认的检查点重新尝试。中断的最终测试会重新申请批准。

独立 CLI 也支持直接运行团队，测试程序及参数以 JSON 数组提供。

```powershell
uv run smooth-code team run "实现并测试两个独立模块" --test-command-json '["uv","run","--locked","pytest","-q"]'
uv run smooth-code team status <team-id>
uv run smooth-code team cleanup <team-id>
```

Windows PowerShell 5.1 需要保留 JSON 参数中的引号。

```powershell
uv run smooth-code team run "实现并测试两个独立模块" --test-command-json '[\"uv\",\"run\",\"--locked\",\"pytest\",\"-q\"]'
```

确认时固定任务、队友名单及一对一分工。各成员使用独立的 Git 分支、工作树和会话。所有已解锁的任务都可以并行执行，队友数和并行数不设固定上限。任务返修和恢复仍由原队友负责。

团队资源位于仓库旁的 `.smooth-code-worktrees/`。最终交付独立的整合分支和提交。最终测试运行前会再次展示提交、变更范围和完整命令。确认后，命令会在该提交的独立测试检出中以当前用户权限运行，传给子进程的环境变量经过筛选。测试修复产生新提交后，重跑前需要再次确认。

`team status` 可查看计划、任务进度、整合提交和测试日志路径。失败或中断时保留现场。清理需要确认，只移除干净且身份匹配的工作树。通过验收后可加 `--delete-task-branches` 清理已合入的任务分支。整合分支和审计记录仍可查阅。

## 可选镜像

如果默认 PyPI 下载较慢，可以临时设置 `UV_DEFAULT_INDEX`。uv 会根据镜像重新解析并更新本地锁文件。共享的 `uv.lock` 使用默认 PyPI，提交前请恢复默认源并重新锁定。

```powershell
$env:UV_DEFAULT_INDEX = 'https://pypi.tuna.tsinghua.edu.cn/simple'
uv sync
Remove-Item Env:UV_DEFAULT_INDEX
```

本地锁文件已更新且依赖已安装时，可用 `uv run --no-sync smooth-code --help` 直接使用当前环境。

## Python 接口

`smooth_code.llm.base` 定义请求、响应、四种消息、工具 Schema 和工具调用。调用方可通过 `DeepSeekClient.complete(request)` 获取完整响应，或遍历 `DeepSeekClient.stream(request)` 获取 `ContentDelta` 和最后的 `CompletionResponse`。提前结束遍历时请关闭迭代器，例如用 `contextlib.closing`。

使用 `tool_call.function.parse_arguments()` 将参数解析成 JSON 对象。后续请求可以保留返回的 `AssistantMessage`，并用带相同 `tool_call_id` 的 `ToolMessage` 回传结果。

使用 `AsyncDeepSeekClient` 配合 `AgentLoop.run_turn(prompt, state=TurnState())` 运行 Agent。`TurnState` 记录消息、模型步数和结束状态。流式回调 `on_text(step, text)` 接收正文片段和当前模型步数。需要继续已有上下文时，可以用完整的消息历史初始化一个新的 `TurnState`。

通过 `create_tool_registry(workspace_root, output_directory=...)` 加载内置工具，再将注册表传给 `AgentLoop`。`output_directory` 可省略。用 `register(tool)` 加入自定义工具，用 `unregister(name)` 移除工具。自定义工具提供可信的 `ToolAccess` 声明，指定操作类型及受检查的路径参数。注册表校验 JSON Schema、应用权限决策，并保留每次调用的 `tool_call_id`。远程工具适配器同样需要声明操作范围并使用获准的目标。

## 测试

```powershell
uv run pytest
```

默认测试用模拟传输验证协议和失败路径。配置本地密钥后，可显式运行以下真实 API 冒烟测试。测试会发送实际请求并可能消耗额度。

```powershell
uv run pytest --live-deepseek tests/test_live_deepseek.py
```

只验证 Agent 的工作区读取时，在同一命令末尾添加 `-k reads_workspace_file`。

显式联调 MCP 服务时运行 `uv run pytest --live-mcp tests/test_live_mcp.py`。测试使用独立临时工作区和只读调用。缺少 GitHub 凭据时跳过其用例。

运行包含 DeepSeek 和 MCP 的全量验收时使用 `uv run --locked pytest -q -rs --live-deepseek --live-mcp`。
