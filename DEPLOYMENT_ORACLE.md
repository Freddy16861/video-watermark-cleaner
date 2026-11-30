# Oracle VPS + Modal 公网部署

核对日期：2026-11-29（UTC）。本次基于已提交源码 `79b42f35b6a565c2d1b8ef64fe8143ea6d9d1a8b` 部署；部署分支为 `deploy/oracle-modal`，部署记录和配置尚未 commit。实际运行代码另包含本分支未提交的两文件状态提示修复：云端引擎可用时显示“云端 GPU 模式可用”，不改变推理或编码流程。

## GitHub 一键更新（2026-11-30 新增）

更新入口位于管理目录 `D:\OracleVPS\FreMover\update-server.bat`。先提交并推送 `deploy/oracle-modal`，再双击更新。完整安装、共享数据、回退和日志说明见 [更新器操作说明](deploy/oracle/UPDATER.md)。

首次点击前，生产仍是下文记录的打包部署。首次成功更新后，以 `/home/ubuntu/fremover/deployed.json` 为准，服务改用 `/home/ubuntu/fremover/current`；共享数据根 `shared` 指向原部署目录，原目录必须保留。下文为 11 月 29 日部署记录。

## 当前链路

```text
浏览器 → https://fremover.freclcly.cn → Oracle VPS Nginx → FreMover
                                                         ↕
                                                Modal fremover-gpu
```

- Oracle VPS `YOUR_SERVER_IP`：Ubuntu ARM64，4 OCPU、24 GB RAM；承担网页、上传、解码、遮罩、编码、音轨、成品存储和下载。
- Cloudflare DNS：A 记录 `fremover` 指向 VPS 公网 IP，DNS only。不使用 Tunnel，也不依赖原惠普电脑或 Pulse_Radar。
- Modal：复用 2026-11-13 已部署的 `fremover-gpu`，本次没有重新发布云端模型。
- 公网模式：手动框选；OpenCV、Modal ProPainter、Modal MiniMax；每日 Cookie / IP 各限制 5 次（当前源码；11 月 29 日初次部署时为 3 次，更新上线后生效）。
- 原 Windows 主机的部署说明保留在 `DEPLOYMENT_LOCAL.md`，其中路径和共用 Tunnel 不适用于当前 VPS。

## 路径与配置

| 项目 | 位置 |
| --- | --- |
| 当前 release | `/home/ubuntu/fremover-79b42f3` |
| Python | 当前 release 的 `.venv/bin/python` |
| 用户级服务 | `/home/ubuntu/.config/systemd/user/fremover.service` |
| Web 监听 | `127.0.0.1:8615`，Uvicorn 使用 `--no-proxy-headers` |
| Nginx 配置 | `/etc/nginx/sites-available/fremover` |
| 上传、成品、配额 | 当前 release 下 `.local-server/public-trial/uploads`、`.local-server/public-trial/output`、`.local-server/trial-quota.db` |
| Modal 凭据 | `/home/ubuntu/.modal.toml`，profile `oracle-vps`，文件权限 600，不纳入 Git |
| 证书 | `/etc/letsencrypt/live/fremover.freclcly.cn/` |
| 续期 | `certbot.timer`，deploy hook 重载 Nginx |
| 旧 release | `/home/ubuntu/fremover-a428673`，仍保留，不再运行 |
| 回退备份 | `/home/ubuntu/fremover-deployment-backup-a428673` |

服务环境设置 `WMC_HOME`、`WMC_PUBLIC_HOST=fremover.freclcly.cn`、`WMC_MODAL_APP=fremover-gpu` 和 `MODAL_PROFILE=oracle-vps`。实际配置模板见 `deploy/oracle/`；模板的 release 路径与当前部署对应，迁移新版本时必须更新。

## 安装及迁移原则

将确认过的提交打包到新 release 目录，使用 Python 3.12 创建新的 Linux venv，再安装 `.[modal]`。服务器另需 FFmpeg、Nginx、Certbot。不要复制 Windows venv。

使用实际运行用户执行 `.venv/bin/modal token new --profile oracle-vps`，由用户在官方网页批准授权，再用 `modal app list --json` 确认能访问既有应用。配置应用名和安装 SDK 不等于推理已经成功。

Nginx 公开 80/443；Oracle 安全列表和操作系统防火墙都需允许这两个 TCP 端口，保留其他规则。HTTP 跳转 HTTPS；ACME webroot 为 `/var/www/fremover-acme`。应用本身不监听公网。

DNS-only 模式下，Nginx 用真实 `$remote_addr` 重写 `CF-Connecting-IP`，防止访客伪造配额 IP。若改用 Cloudflare 橙云代理，必须先配置仅信任 Cloudflare 官方源 IP 的真实地址恢复，不能直接相信任意请求头。

## 启动、停止、日志

SSH 登录为 ubuntu 后：

```bash
systemctl --user start fremover.service
systemctl --user stop fremover.service
systemctl --user restart fremover.service
systemctl --user status fremover.service --no-pager
journalctl --user -u fremover.service -n 80 --no-pager
curl -fsS https://fremover.freclcly.cn/api/status
```

服务已 enabled，ubuntu 的 linger 已开启；无需保持 SSH 连接。当前管理电脑 `D:\OracleVPS\FreMover` 已提供专门控制 VPS 的 `start-server.bat`、`stop-server.bat` 及独立日志。**本仓库根目录的同名 bat 仍用于 Windows 本地版，不是 VPS 控制入口。**

## 已完成验证

- 1 秒 320×240、含音轨的合成 MP4：Modal ProPainter、Modal MiniMax 实际推理、VPS 编码、下载成功。
- 外部 HTTPS 上传、框选、处理及下载成功，下载文件完整解码，视频尺寸、时长和 AAC 音轨正确。
- 不同访客无法读取另一访客的会话和成品。
- 停止、重复停止、冷启动、重复启动通过；重复启动复用原 PID，Glances 保持运行。
- Let's Encrypt 证书有效至 2027-02-27，自动续期 dry-run 成功。未重启整台 VPS。
- `gpu=null` 和公网模式下的 `modal_gpu=false` 不表示 Modal 视频引擎不可用；查看引擎 `unavailable` 并进行实际任务验收。

公共 DNS 已返回新地址。若本地路由器缓存此前删除域名时产生的 NXDOMAIN，需要等其缓存刷新；无需为此修改 VPS 或重新创建 Tunnel。

## 回退

保留旧目录、旧服务单元和切换前防火墙快照。回退旧服务前先让公网 Nginx 返回维护页，因为旧版不具备当前公网隔离。

```bash
cp /home/ubuntu/fremover-deployment-backup-a428673/fremover.service /home/ubuntu/.config/systemd/user/fremover.service
systemctl --user daemon-reload
systemctl --user restart fremover.service
```

不要删除旧目录、上传或配额数据库来代替服务切换。本次未自动 commit、merge、push 或创建 tag。