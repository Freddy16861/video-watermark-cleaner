# FreMover GitHub 更新器

本机开发并提交、推送 `deploy/oracle-modal` 后，双击管理目录中的 `update-server.bat`。
管理目录是 `D:\OracleVPS\FreMover`，不是源码仓库根目录；源码根目录的启动器仍管理 Windows 本地版。

## 文件安装

- 本目录的 `updater.py`、`install-updater.sh` 放到 VPS `/home/ubuntu/fremover-updater-stage/`。
- VPS 使用专用只读 Deploy Key `/home/ubuntu/.ssh/fremover-github`，私钥只保存在 VPS。
- `github-known-hosts` 必须使用 GitHub 官方发布的 SSH 主机公钥；不关闭主机校验。
- 用 ubuntu 执行 `bash /home/ubuntu/fremover-updater-stage/install-updater.sh`。安装仅增加更新控制器、Nginx 维护开关和预检查，不部署或重启应用。
- `windows/update.ps1` 和 `windows/server.ps1` 放到本机管理目录 `.project-launcher/`；四个 bat 放到管理目录根目录。
- SSH 私钥和 `oracle-known-hosts` 保持在管理目录的上一级，不复制到仓库。

## 日常操作

1. 在本机测试代码，提交并推送到 `deploy/oracle-modal`。
2. 双击 `update-server.bat`，成功后显示完整提交号并打开网页。窗口保留结果供核对。
3. 需要回退时双击 `rollback-server.bat`，返回上一成功部署；首次回退恢复原打包部署。
4. 启动与停止继续使用 `start-server.bat`、`stop-server.bat`；部署进行时拒绝并发操作。

预检查：`powershell.exe -NoProfile -ExecutionPolicy Bypass -File .project-launcher\update.ps1 -Action Check`。

更新由临时 systemd 用户服务 `fremover-update.service` 执行，不依赖 SSH 窗口存活，不创建定时任务。
同一时间只允许一次更新。网络断开时不要立即重复点击，先查看任务状态。

## 数据与失败处理

VPS Git 仓库在 `/home/ubuntu/fremover/repo.git`，只获取指定分支；每次从完整提交创建独立 release 和 Linux venv。
安装基础依赖和 Modal SDK，不安装 Windows 环境或本地 GPU 模型。新版本准备期间旧服务保持运行。

切换时 Nginx 暂时返回 503；检查正在运行的视频任务，繁忙则退出。服务重启会清空进程内会话及任务记录，更新时应避免操作网站。
停止服务后备份 `.local-server`，再切换。依赖安装失败不切换；切换后的启动或健康检查失败时恢复旧服务。
临时更新服务退出时还会执行恢复检查，处理进程意外终止留下的事务。

`/home/ubuntu/fremover/shared` 指向原 `/home/ubuntu/fremover-79b42f3`，作为固定 WMC_HOME；原上传、成品、配额数据库留在原地。
**不要删除原目录**。它仍是共享数据根目录和首次回退版本。Modal 凭据留在 `/home/ubuntu/.modal.toml`。
回退只恢复代码和服务配置，不覆盖用户数据；带数据库结构变更的版本需要单独迁移与回退方案。
脚本不部署 Modal 云端应用，涉及云端推理代码时需另行执行 Modal 发布和推理验收。

## 版本与日志

- 本机日志：管理目录 `.local-server/vps-update.log`、`vps-control.log`。
- VPS 每次更新日志：`/home/ubuntu/fremover/logs/<runId>.log`。
- 当前任务：`/home/ubuntu/fremover/status.json`。
- 成功部署：`/home/ubuntu/fremover/deployed.json`（提交、目录、时间及备份路径）。
- 切换事务：`/home/ubuntu/fremover/transaction.json`，成功或恢复后移除。
- 服务日志：`journalctl --user -u fremover.service -n 80 --no-pager`。
- 更新任务日志：`journalctl --user -u fremover-update.service -n 80 --no-pager`。

VPS 验证时应核对 `deployed.json`、`current` 指向、systemd 的 `WMC_DEPLOY_COMMIT`、实际进程工作目录及公网静态文件哈希。
API 的产品版本号可能在多次提交中保持相同，不能单独证明 Git 版本已更新。

## 验证范围

`test_updater.py` 在 Linux 临时目录使用模拟服务、网络验证繁忙拒绝、正常切换、启动失败、备份失败、代理检查失败和崩溃事务恢复。
首次正式更新需由用户点击后再验证实际部署；不把模拟测试报告成生产更新成功。
更新器本身的改动需重新安装控制器；普通应用更新不会自动替换正在执行的更新器。
