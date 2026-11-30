#!/usr/bin/env python3
"""FreMover's user-triggered, transactional VPS deployment controller."""
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path('/home/ubuntu/fremover')
LEGACY = Path('/home/ubuntu/fremover-79b42f3')
UNIT = Path('/home/ubuntu/.config/systemd/user/fremover.service')
FLAG = Path('/var/www/fremover-deploy/maintenance')
REPO = ROOT / 'repo.git'
BRANCH = 'deploy/oracle-modal'
REMOTE = 'git@github.com:Freddy16861/video-watermark-cleaner.git'
SERVICE = 'fremover.service'
DOMAIN = 'fremover.freclcly.cn'
os.environ['GIT_SSH_COMMAND'] = ('ssh -i /home/ubuntu/.ssh/fremover-github -o IdentitiesOnly=yes '
    '-o BatchMode=yes -o StrictHostKeyChecking=yes '
    '-o UserKnownHostsFile=/home/ubuntu/.ssh/fremover-github-known-hosts -o ConnectTimeout=15')
os.environ['GIT_TERMINAL_PROMPT'] = '0'


def run(*args, capture=False, timeout=180):
    print('+', ' '.join(map(str, args)), flush=True)
    result = subprocess.run(list(map(str, args)), check=True, text=True,
        stdout=subprocess.PIPE if capture else None, timeout=timeout)
    return result.stdout.strip() if capture else ''


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def systemctl(*args, **kwargs):
    return run('systemctl', '--user', *args, **kwargs)


def git(*args, **kwargs):
    return run('git', '--git-dir=' + str(REPO), *args, **kwargs)


def identity():
    actual = systemctl('show', SERVICE, '-p', 'WorkingDirectory', '--value', capture=True)
    if actual not in {str(LEGACY), str(ROOT / 'current')}:
        raise RuntimeError('服务路径与 FreMover 部署记录不符，拒绝操作：' + actual)
    return actual


def status():
    with urllib.request.urlopen('http://127.0.0.1:8615/api/status', timeout=10) as response:
        value = json.load(response)
    if value.get('public_trial') is not True or 'busy' not in value:
        raise RuntimeError('健康接口不是预期的 FreMover 公网服务')
    return value


def healthy():
    for _ in range(45):
        try:
            status()
            if systemctl('is-active', SERVICE, capture=True) == 'active':
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError('服务未在期限内就绪')


def public_health():
    run('curl', '-fsS', '--max-time', '15', '--resolve', DOMAIN + ':443:127.0.0.1',
        'https://' + DOMAIN + '/api/status', capture=True)


def link(path, target):
    temporary = path.with_name(path.name + '.next')
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target, target_is_directory=True)
    temporary.replace(path)


def preflight():
    identity()
    status()
    run('sudo', '-n', 'nginx', '-t')
    assert FLAG.parent.is_dir() and os.access(FLAG.parent, os.W_OK), '维护目录未安装'
    assert (LEGACY / '.local-server' / 'trial-quota.db').is_file(), '原配额数据库缺失'
    if shutil.disk_usage(ROOT).free < 3 * 1024**3:
        raise RuntimeError('磁盘可用空间不足 3 GiB')
    run('git', 'ls-remote', REMOTE, 'refs/heads/' + BRANCH, capture=True)
    print('预检查通过；尚未更新代码或重启服务。', flush=True)


def fetch_target():
    if not REPO.exists():
        run('git', 'init', '--bare', REPO)
        git('remote', 'add', 'origin', REMOTE)
    if git('remote', 'get-url', 'origin', capture=True) != REMOTE:
        raise RuntimeError('仓库来源不匹配')
    git('fetch', '--no-tags', 'origin', 'refs/heads/' + BRANCH, timeout=300)
    return git('rev-parse', 'FETCH_HEAD^{commit}', capture=True)


def prepare(sha):
    # A fresh path for every attempt: failed preparations never count as reusable releases.
    release = ROOT / 'releases' / (sha + '-' + time.strftime('%Y%m%dT%H%M%S'))
    release.mkdir()
    archive = release / 'source.tar'
    git('archive', '--format=tar', '--output=' + str(archive), sha)
    with tarfile.open(archive) as source:
        source.extractall(release, filter='data')
    archive.unlink()
    run('python3', '-m', 'venv', release / '.venv')
    python = release / '.venv/bin/python'
    run(python, '-m', 'pip', 'install', '--disable-pip-version-check', str(release) + '[modal]', timeout=1200)
    run(python, '-m', 'pip', 'check')
    # Import checks use isolated runtime data, never the live quota database.
    with tempfile.TemporaryDirectory(prefix='fremover-preflight-') as scratch:
        env = dict(os.environ, WMC_HOME=scratch, WMC_PUBLIC_HOST=DOMAIN,
            WMC_MODAL_APP='fremover-gpu', MODAL_PROFILE='oracle-vps')
        subprocess.run([str(python), '-c', 'from watermark_cleaner.web.app import app; import modal; assert app.title == "Fremover"'],
            env=env, check=True, timeout=90)
    save(release / 'release.json', {'commit': sha, 'branch': BRANCH})
    return release


def render_unit(sha):
    return f'''[Unit]
Description=FreMover public web service with Modal GPU
After=network-online.target

[Service]
Type=simple
WorkingDirectory={ROOT}/current
Environment=WMC_HOME={ROOT}/shared
Environment=WMC_PUBLIC_HOST={DOMAIN}
Environment=WMC_MODAL_APP=fremover-gpu
Environment=MODAL_PROFILE=oracle-vps
Environment=WMC_DEPLOY_COMMIT={sha}
Environment=PYTHONUNBUFFERED=1
ExecStart={ROOT}/current/.venv/bin/python -m uvicorn watermark_cleaner.web.app:app --host 127.0.0.1 --port 8615 --no-proxy-headers
Restart=on-failure
RestartSec=5
TimeoutStopSec=60
UMask=0077
NoNewPrivileges=true

[Install]
WantedBy=default.target
'''


def recover():
    transaction = ROOT / 'transaction.json'
    if transaction.exists():
        previous = read(transaction)
        print('恢复切换前的服务版本。', flush=True)
        FLAG.touch()
        systemctl('stop', SERVICE)
        UNIT.write_text(previous['unit'])
        if previous['current']:
            link(ROOT / 'current', previous['current'])
        else:
            (ROOT / 'current').unlink(missing_ok=True)
        systemctl('daemon-reload')
        systemctl('start', SERVICE)
        healthy()
        if previous.get('deployment'):
            save(ROOT / 'deployed.json', previous['deployment'])
        else:
            (ROOT / 'deployed.json').unlink(missing_ok=True)
        transaction.unlink()
        print('旧服务已恢复。', flush=True)
    FLAG.unlink(missing_ok=True)


def backup_data(destination):
    # The service is stopped; SQLite and uploads now form a consistent filesystem snapshot.
    runtime = LEGACY / '.local-server'
    run('tar', '-czf', destination / 'runtime.tar.gz', '-C', runtime, '.', timeout=300)


def activate(release, sha):
    identity()
    # Nginx closes public admission before checking jobs through the direct loopback API.
    FLAG.touch()
    try:
        for _ in range(3):
            if status()['busy']:
                raise RuntimeError('有视频正在处理，未切换版本；请任务完成后再更新')
            time.sleep(1)
        previous = {'unit': UNIT.read_text(),
            'current': str((ROOT / 'current').resolve()) if (ROOT / 'current').is_symlink() else None,
            'deployment': read(ROOT / 'deployed.json') if (ROOT / 'deployed.json').exists() else None}
        save(ROOT / 'transaction.json', previous)
        backup = ROOT / 'backups' / time.strftime('%Y%m%dT%H%M%S')
        backup.mkdir()
        (backup / 'fremover.service').write_text(previous['unit'])
        systemctl('stop', SERVICE)
        backup_data(backup)
        # Keep the original data tree in place. Both old and new releases share it.
        shared = ROOT / 'shared'
        if shared.is_symlink():
            assert shared.resolve() == LEGACY, '共享数据指向异常'
        elif shared.exists():
            raise RuntimeError('共享数据目录已存在且不是预期链接')
        else:
            shared.symlink_to(LEGACY, target_is_directory=True)
        link(ROOT / 'current', release)
        UNIT.write_text(render_unit(sha))
        systemctl('daemon-reload')
        systemctl('start', SERVICE)
        healthy()
        # Test HTTPS while maintenance is still active, then test public routing after reopening.
        assert run('curl', '-sS', '-o', '/dev/null', '-w', '%{http_code}', '--max-time', '10',
            '--resolve', DOMAIN + ':443:127.0.0.1', 'https://' + DOMAIN + '/', capture=True) == '503'
        FLAG.unlink()
        public_health()
        deployed = {'commit': sha, 'branch': BRANCH, 'release': str(release),
            'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'backup': str(backup)}
        save(ROOT / 'deployed.json', deployed)
        save(ROOT / 'previous.json', previous)
        (ROOT / 'transaction.json').unlink()
        print('部署成功：' + sha, flush=True)
    except BaseException:
        recover()
        raise


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else 'check'
    ROOT.mkdir(exist_ok=True)
    with (ROOT / 'update.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有更新或恢复任务正在运行')
        if action == 'recover':
            recover()
            return
        if action == 'check':
            preflight()
            return
        if action not in {'update', 'rollback'}:
            raise ValueError('Unknown action')
        run_id = sys.argv[2]
        if not re.fullmatch(r'[a-zA-Z0-9-]{1,80}', run_id):
            raise ValueError('Invalid run ID')
        log_path = ROOT / 'logs' / (run_id + '.log')
        with log_path.open('a', buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            result = {'runId': run_id, 'action': action, 'state': 'running', 'log': str(log_path)}
            save(ROOT / 'status.json', result)
            try:
                recover()
                preflight()
                if action == 'update':
                    sha = fetch_target()
                    if (ROOT / 'deployed.json').exists() and read(ROOT / 'deployed.json')['commit'] == sha:
                        healthy()
                        public_health()
                        print('已经运行该提交，无需重复部署。', flush=True)
                    else:
                        release = prepare(sha)
                        activate(release, sha)
                else:
                    previous = read(ROOT / 'previous.json')
                    if not previous['current']:
                        # First rollback targets the legacy service, sharing its original data.
                        FLAG.touch()
                        if status()['busy']:
                            raise RuntimeError('当前有任务，稍后回退')
                        save(ROOT / 'transaction.json', {'unit': UNIT.read_text(),
                            'current': str((ROOT / 'current').resolve()),
                            'deployment': read(ROOT / 'deployed.json')})
                        systemctl('stop', SERVICE)
                        UNIT.write_text(previous['unit'])
                        systemctl('daemon-reload')
                        systemctl('start', SERVICE)
                        healthy()
                        FLAG.unlink()
                        public_health()
                        (ROOT / 'transaction.json').unlink()
                        (ROOT / 'deployed.json').unlink(missing_ok=True)
                        sha = 'legacy-79b42f3-with-ui-patch'
                    else:
                        release = Path(previous['current'])
                        sha = read(release / 'release.json')['commit']
                        activate(release, sha)
                result.update(state='success', commit=sha)
            except BaseException as error:
                print('操作失败：' + str(error), flush=True)
                try:
                    recover()
                except Exception as recovery_error:
                    print('自动恢复失败，需检查服务：' + str(recovery_error), flush=True)
                result.update(state='error', message=str(error))
                save(ROOT / 'status.json', result)
                raise
            save(ROOT / 'status.json', result)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('更新进程收到终止信号'))
    main()
