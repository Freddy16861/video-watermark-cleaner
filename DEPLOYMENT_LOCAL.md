# Fremover 本机部署与公网访问说明

核对日期：2026-11-29。本文记录当前 Windows 主机的部署方式，并提供恢复、迁移和排障步骤。路径以当前机器为准；更换目录后需相应调整命令。

## 1. 当前部署结论

`https://fremover.freclcly.cn/` 的 Web 服务运行在本机 `C:\PROJECT\video-watermark-cleaner`，监听 `127.0.0.1:8615`，通过本机 Cloudflare Tunnel 接收公网请求。当前查到的链路没有使用 VPS 作为 Web 源站。

```text
访客浏览器
    │ HTTPS
    ▼
Cloudflare：fremover.freclcly.cn
    │ Cloudflare Tunnel
    ▼
本机 cloudflared.exe（与 Pulse_Radar 共用）
    │ HTTP → 127.0.0.1:8615
    ▼
本机 Fremover / FastAPI / Uvicorn
    ├─ 文件上传、解码、裁剪、遮罩合成、编码、音轨处理
    ├─ OpenCV 快速修复和视频预览
    └─ 选择 Modal 引擎 → Modal 云端 GpuWorker → 返回推理结果
```

网站能否访问取决于本机是否开机、联网，以及 Web 服务和隧道是否运行。Modal GPU 是另外一层服务，不能替代本机网站。

### 本次核对依据

| 项目 | 核对结果 |
| --- | --- |
| 本机 Web 进程 | 命令行加载本项目的 `watermark_cleaner.web.app:app` |
| 本机端口 | `127.0.0.1:8615` 正在监听 |
| 公网域名配置 | `.local-server/public-host.txt` 为 `fremover.freclcly.cn` |
| 隧道路由记录 | `C:\PROJECT\Pulse_Radar\.local-server\tunnel.stderr.log` 记录该域名指向 `http://127.0.0.1:8615` |
| 隧道运行位置 | 本机 `C:\PROJECT\Pulse_Radar\.local-server\tools\cloudflared.exe` |
| 访问检查 | 公网页面返回 HTTP 200；本机和公网 `/api/status` 均返回版本 `1.3.1`、`public_trial=true` |
| Modal 接入 | `.local-server/modal-app.txt` 为 `fremover-gpu`；当前用户存在 Modal 凭据文件 |

上述检查没有提交视频处理任务，也没有实际调用 Modal GPU，因此不等同于验证云端模型推理成功。

## 2. 文件与配置职责

| 文件或目录 | 用途 | 是否纳入 Git |
| --- | --- | --- |
| `start-server.bat` | 后台启动 Web 服务并打开本机网页 | 是 |
| `stop-server.bat` | 停止启动器记录且校验归属通过的服务进程 | 是 |
| `.project-launcher/config.json` | Python 路径、Uvicorn 参数、端口和健康检查 | 是 |
| `.project-launcher/server.ps1` | 读取本地配置、管理进程、写入日志及状态 | 是 |
| `scripts/modal_gpu.py` | Modal 镜像、模型准备、GPU 资源和远程方法 | 是 |
| `src/watermark_cleaner/modal_client.py` | 通过 Modal SDK 调用远程 `GpuWorker` | 是 |
| `.venv/` | 本机 Python 虚拟环境 | 否 |
| `.local-server/public-host.txt` | 公网域名；启动时注入 `WMC_PUBLIC_HOST` | 否 |
| `.local-server/modal-app.txt` | Modal 应用名；启动时注入 `WMC_MODAL_APP` | 否 |
| `.local-server/state.json` | 启动器记录的进程 ID、启动时间和命令行 | 否 |
| `.local-server/web.stdout.log`、`web.stderr.log` | Web 标准输出和错误日志 | 否 |
| `.local-server/public-trial/uploads/` | 公网试用上传及会话数据 | 否 |
| `.local-server/public-trial/output/` | 公网试用成品 | 否 |
| `.local-server/trial-quota.db` | 每日试用额度记录 | 否 |
| `output/` | 非公网模式的成品目录 | 否 |
| `models/`、`third_party/` | 本地模型和第三方代码；本地 AI 模式按需准备 | 否 |

`.local-server/` 已被 `.gitignore` 排除。仅克隆仓库不会恢复公网域名、Modal 应用名、运行数据或登录凭据。

## 3. 安装本机 Web 与 Modal 客户端

已有可用 `.venv` 时可跳过创建环境。首次安装建议使用 Python 3.12；项目声明支持 Python 3.10 及以上。准备好加入 PATH 的 `ffmpeg`，本机视频合成仍然需要它。

在 PowerShell 执行：

```powershell
Set-Location C:\PROJECT\video-watermark-cleaner
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[modal]'
ffmpeg -version
```

这组命令安装 Web 服务、基础文件处理依赖和 Modal SDK，适用于本机承担视频处理、云端承担 AI 推理的方式。本机不要求有 NVIDIA 显卡，也不需要为云端推理下载整套本地模型。

若需要使用本地 ProPainter、MiniMax、LaMa、Florence 或 SAM，另按 [README 首次安装](README.md#首次安装) 准备 PyTorch、AI 依赖及对应模型。本机 Microsoft Word 则用于 Word 页面预览及旧格式转换。

## 4. 配置与部署 Modal GPU

### 4.1 当前资源定义

`scripts/modal_gpu.py` 定义应用 `fremover-gpu` 和类 `GpuWorker`：

| 参数 | 当前值 |
| --- | --- |
| GPU 候选顺序 | L4、A10 |
| 最少 / 最多容器 | 0 / 1 |
| 空闲缩容窗口 | 15 秒 |
| 单次服务端方法超时 | 300 秒 |
| CPU / 内存 | 1 CPU / 4096 MiB |
| 镜像 Python | 3.12 |
| 模型 | ProPainter、MiniMax、LaMa、SAM 2.1、Florence |

模型在云端镜像构建时准备。远程方法包括修复、Florence 检测、SAM 分割和窗口跟踪。ProPainter、MiniMax 的非商业使用限制见 README。

### 4.2 首次登录与发布

```powershell
Set-Location C:\PROJECT\video-watermark-cleaner
.\.venv\Scripts\modal.exe token new
.\.venv\Scripts\modal.exe deploy scripts/modal_gpu.py
New-Item -ItemType Directory -Force .local-server | Out-Null
Set-Content -LiteralPath .local-server/modal-app.txt -Value fremover-gpu -Encoding UTF8
```

登录应使用拥有目标 Modal 应用访问权限的账户。应用名必须与部署脚本一致。修改云端推理代码、镜像依赖或 GPU 参数后，需要重新执行 `modal deploy`，本机 Git 提交不会自动发布到 Modal。

Modal 凭据通常保存在当前用户的 `$HOME\.modal.toml`；不要将其内容放入文档或 Git。更换 Windows 账户、后台任务运行账户或机器后，应为实际运行账户重新配置授权。

## 5. 启用公网试用模式

```powershell
Set-Location C:\PROJECT\video-watermark-cleaner
New-Item -ItemType Directory -Force .local-server | Out-Null
Set-Content -LiteralPath .local-server/public-host.txt -Value fremover.freclcly.cn -Encoding UTF8
Set-Content -LiteralPath .local-server/modal-app.txt -Value fremover-gpu -Encoding UTF8
```

启动器读取这两个文件，并只向启动的 Web 子进程注入对应环境变量。普通 PowerShell 窗口中看不到 `WMC_MODAL_APP`，不代表 Web 服务没有配置它。修改文件后需要重启 Web 服务。

当前代码在 `WMC_PUBLIC_HOST` 非空时：

- 启用公网访客会话、文件归属校验和每日试用额度。
- 访客 Cookie 和 IP 分别每天限制 3 次，任一达到上限便停止提交；同一公网 IP 共享 IP 额度，按部署机器本地日期重置。
- 限制上传大小为 95,000,000 字节，另有请求体大小校验。
- 仅公开 `opencv`、`modal_propainter`、`modal_minimax` 引擎。
- 使用手动矩形选区；关闭公网 SAM 移动跟踪与云端 AI 检测入口。
- 隐藏 API 文档，禁用组件导入、桌面、授权管理及打开本机目录等接口。
- 使用 2 个任务工作位、最多 5 个等待任务；GPU 任务受单独的队列限制。

**`/api/status` 的 `modal_gpu=false` 在公网模式中是预期结果。** 该字段控制云端检测入口，代码显式要求 `not PUBLIC_HOST`；它不能用于单独判断 Modal 修复是否可用。`gpu=null` 只说明未检测到本机 CUDA 显卡。应同时查看 `engines` 中 Modal 引擎的 `unavailable`，并通过实际小任务验证云端推理。

## 6. Cloudflare Tunnel：当前共用方式

当前隧道不在本仓库内独立管理，而是复用旁边的 Pulse_Radar 项目：

| 项目 | 当前位置或值 |
| --- | --- |
| 管理脚本 | `C:\PROJECT\Pulse_Radar\scripts\public-tunnel.ps1` |
| 守护脚本 | `C:\PROJECT\Pulse_Radar\scripts\public-supervisor.ps1` |
| 无控制台启动入口 | `C:\PROJECT\Pulse_Radar\scripts\launch-public-supervisor.py` |
| 计划任务 | `PulseRadar-Public`，本次检查状态为 Running |
| 程序 | `C:\PROJECT\Pulse_Radar\.local-server\tools\cloudflared.exe` |
| Token 文件 | `C:\PROJECT\Pulse_Radar\.local-server\tunnel-token.txt`，仅记录路径，不提交内容 |
| 隧道日志 | `C:\PROJECT\Pulse_Radar\.local-server\tunnel.stderr.log` |
| Fremover 路由 | `fremover.freclcly.cn` → `http://127.0.0.1:8615` |
| 同隧道另一条路由 | `fradar.freclcly.cn` → `http://127.0.0.1:8766` |

Fremover 的域名应在该隧道的 Cloudflare 配置中指向 **8615**。Pulse_Radar 脚本末尾提示的 **8766** 是它自己的网关端口，不是 Fremover 端口。脚本使用 Token 启动隧道，本仓库没有独立的本地 ingress 配置文件。

### 检查或恢复现有隧道

```powershell
& C:\PROJECT\Pulse_Radar\scripts\public-tunnel.ps1 -Action Status
Get-ScheduledTask -TaskName PulseRadar-Public | Select-Object TaskName, State
Get-Content C:\PROJECT\Pulse_Radar\.local-server\tunnel.stderr.log -Tail 50
```

如果隧道停止，且 Pulse_Radar 本地服务已健康，可执行：

```powershell
& C:\PROJECT\Pulse_Radar\scripts\public-tunnel.ps1 -Action Start
```

该脚本会先检查 Pulse_Radar 的 `127.0.0.1:8765/api/health`，再准备其 8766 网关，最后启动共用隧道。因此它不是独立的 Fremover 隧道启动器。Pulse_Radar 未就绪时，应先按该项目自己的部署说明恢复服务。

本机守护脚本会恢复 Pulse_Radar 和共用隧道，**没有检查或恢复 Fremover 的 8615 服务**。当前看到计划任务正在运行，也不代表 Fremover 已设置开机自启。本文只记录现状，没有新增计划任务或 Windows 服务。

停用或迁移共用隧道会同时影响两个域名。若以后拆分为独立隧道，需单独准备 cloudflared、凭据和进程管理，并在 Cloudflare 中重新绑定 Fremover 路由。

## 7. 日常启动、停止与更新

### 启动

```powershell
Set-Location C:\PROJECT\video-watermark-cleaner
.\start-server.bat
```

启动器后台运行 Web 服务，默认打开 `http://127.0.0.1:8615/`。重复启动会校验并复用已记录的健康进程。需要不打开浏览器时：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .project-launcher/server.ps1 -Action Start -NoBrowser
```

### 停止与重启

```powershell
.\stop-server.bat
.\start-server.bat
```

停止脚本核对已记录进程的启动时间和命令行，只处理归属验证通过的进程树。它不会停止共用隧道，也不会删除上传或输出文件。运行中任务会受到停止操作影响，应先等任务结束。

当前 Web 的等价 Uvicorn 参数为：

```text
.venv\Scripts\python.exe -m uvicorn watermark_cleaner.web.app:app --host 127.0.0.1 --port 8615 --no-proxy-headers --app-dir C:\PROJECT\video-watermark-cleaner/src
```

此行仅说明实际参数。直接运行它不会自动读取两个 `.txt` 配置文件；日常使用启动器，避免遗漏公网模式和 Modal 环境变量。

更新代码后重启 Web；依赖发生变化时重新安装相应依赖；云端代码变化时另外重新部署 Modal。不要仅因网页可打开就判断云端已更新。

## 8. 验证与故障定位

在项目根目录的 PowerShell 中执行只读检查：

```powershell
Get-NetTCPConnection -LocalPort 8615 -State Listen
Invoke-RestMethod http://127.0.0.1:8615/api/status
Invoke-RestMethod https://fremover.freclcly.cn/api/status
Get-Content .local-server/web.stderr.log -Tail 60
Get-Content .local-server/web.stdout.log -Tail 60
```

本机与公网都应能读取状态；公网应为 `public_trial=true`。可进一步检查引擎：

```powershell
$fremoverStatus = Invoke-RestMethod http://127.0.0.1:8615/api/status
$fremoverStatus.engines | Select-Object name, unavailable
```

`unavailable` 为空仅表示本机预检查通过：Modal 客户端目前只检查应用名和 SDK，不验证云端应用、凭据或模型可用性。完整验收需要用有权处理的短视频框选水印，选 Modal 引擎，运行、下载并检查成品；该操作会消耗试用额度和云端计算资源。

| 现象 | 排查方法 |
| --- | --- |
| 本机网页打不开 | 检查 8615 监听、`.venv` 和 Web 错误日志 |
| 本机正常，公网失败 | 检查共用隧道进程、隧道日志以及域名对应的 8615 路由 |
| 公网可打开，AI 任务失败 | 检查 Modal 登录账户、应用部署及任务错误；网页访问不需要 GPU 推理成功 |
| 提示先部署 Modal / 设置变量 | 检查 `modal-app.txt`，确保用启动器启动并已重启 |
| 提示未安装 Modal SDK | 用项目 `.venv` 安装 `.[modal]`，不要只装到系统 Python |
| 已修改配置但行为不变 | 停止并重新启动；确认 8615 的实际监听进程属于当前项目 |
| 启动报端口被占用 | 按下面命令查所属进程；不要批量结束所有 Python 或按端口直接强杀 |
| 页面显示没有显卡 | 检查是否只是本机 `gpu=null`；Modal 引擎使用云端显卡 |
| 额度用完 | 查看试用规则，等待部署机器下一本地日期；数据库用于保留额度记录 |

查询端口所属进程：

```powershell
$fremoverListener = Get-NetTCPConnection -LocalPort 8615 -State Listen
$fremoverListener | Select-Object LocalAddress, LocalPort, OwningProcess
foreach ($fremoverProcessId in ($fremoverListener.OwningProcess | Select-Object -Unique)) {
    Get-CimInstance Win32_Process -Filter "ProcessId=$fremoverProcessId" |
        Select-Object ProcessId, ParentProcessId, ExecutablePath, CommandLine
}
```

Windows 虚拟环境可能产生父子 Python 进程，监听进程不一定与 `state.json` 中记录的父进程 ID 相同。启动器按进程树检查归属。若进程不是由启动器管理，先核实其来源，再通过对应的启动入口停止；不要删除状态文件来代替停止服务。

## 9. 迁移与备份

迁移到另一台 Windows 机器时按以下顺序恢复：

1. 克隆项目，重新创建 `.venv`、安装基础依赖及 Modal SDK，准备 ffmpeg。
2. 为实际运行账户配置 Modal 凭据，确认目标账户已有 `fremover-gpu`；需要新部署时执行部署脚本。
3. 重建 `.local-server/public-host.txt` 和 `modal-app.txt`，按需恢复上传、成品和 `trial-quota.db`。
4. 恢复现有共用隧道所需的 Pulse_Radar 环境，或为 Fremover 配置独立隧道；源站仍为新机器的 `http://127.0.0.1:8615`。
5. 用本项目启动器启动 Web，验证本机和公网状态，再进行小任务验收。

不要原样迁移 `.venv`、`state.json` 或旧进程记录：虚拟环境路径及进程 ID 与原机器绑定。凭据应通过账户登录或受控方式重新配置；备份上传及输出文件时保留其访客数据属性，避免将用户文件提交到 Git。

源站继续监听 `127.0.0.1` 并保留 `--no-proxy-headers`。当前公网 IP 额度依赖本机隧道传入的 `CF-Connecting-IP`，不要直接把 8615 暴露到公网或随意改为监听所有网卡。

## 10. 代码入口

- [启动配置](.project-launcher/config.json)、[启动器实现](.project-launcher/server.ps1)
- [Modal GPU 定义](scripts/modal_gpu.py)、[Modal 客户端](src/watermark_cleaner/modal_client.py)
- [Web 公网模式、状态接口和任务处理](src/watermark_cleaner/web/app.py)
- [试用额度实现](src/watermark_cleaner/web/trial_quota.py)
- [引擎列表](src/watermark_cleaner/engines/__init__.py)、[模型路径](src/watermark_cleaner/paths.py)
