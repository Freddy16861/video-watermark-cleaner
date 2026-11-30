#!/usr/bin/env bash
# Install the controller only. Never deploy/restart FreMover here.
set -euo pipefail
root=/home/ubuntu/fremover
stage=/home/ubuntu/fremover-updater-stage
test "$(id -un)" = ubuntu
actual=$(systemctl --user show fremover.service -p WorkingDirectory --value)
case "$actual" in
  /home/ubuntu/fremover-79b42f3|/home/ubuntu/fremover/current) ;;
  *) echo '服务身份不匹配，停止安装' >&2; exit 42 ;;
esac
mkdir -p "$root/bin" "$root/logs" "$root/releases" "$root/backups"
chmod 700 "$root"
install -m 600 "$stage/github-known-hosts" /home/ubuntu/.ssh/fremover-github-known-hosts
install -m 700 "$stage/updater.py" "$root/bin/updater.py"
sudo -n install -d -m 755 -o ubuntu -g ubuntu /var/www/fremover-deploy
python3 - "$root" <<'PY'
from pathlib import Path
import subprocess
import sys
root = Path(sys.argv[1])
config = '/etc/nginx/sites-available/fremover'
original = subprocess.check_output(['sudo', '-n', 'cat', config], text=True)
guard = '        if (-f /var/www/fremover-deploy/maintenance) { return 503; }\n'
if guard not in original:
    target = '        proxy_pass http://127.0.0.1:8615;'
    assert original.count(target) == 1, 'Nginx 配置不符合预期'
    backup = root / 'backups/nginx-before-updater.conf'
    assert not backup.exists(), '已有配置备份，需检查后再安装'
    backup.write_text(original)
    candidate = root / 'nginx-with-maintenance.conf'
    candidate.write_text(original.replace(target, guard + target))
    subprocess.run(['sudo', '-n', 'install', '-m', '644', str(candidate), config], check=True)
    try:
        subprocess.run(['sudo', '-n', 'nginx', '-t'], check=True)
        subprocess.run(['sudo', '-n', 'systemctl', 'reload', 'nginx'], check=True)
    except BaseException:
        subprocess.run(['sudo', '-n', 'install', '-m', '644', str(backup), config], check=True)
        subprocess.run(['sudo', '-n', 'systemctl', 'reload', 'nginx'], check=True)
        raise
PY
python3 -m py_compile "$root/bin/updater.py"
python3 "$root/bin/updater.py" check
echo '更新器安装完成；FreMover 仍运行原版本，等待本机点击 update-server.bat。'
