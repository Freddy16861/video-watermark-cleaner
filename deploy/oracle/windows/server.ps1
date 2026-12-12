param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Start', 'Stop')]
    [string]$Action,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeRoot = Join-Path $projectRoot '.local-server'
New-Item -ItemType Directory -Force $runtimeRoot | Out-Null
$logFile = Join-Path $runtimeRoot 'vps-control.log'
try {
    $connectionRoot = Split-Path -Parent $projectRoot
    $vpsFile = Join-Path $connectionRoot 'vps.json'
    if (-not (Test-Path -LiteralPath $vpsFile -PathType Leaf)) { throw "缺少 $vpsFile：请按 deploy/oracle/windows/vps.example.json 填写 host 和 keyFile" }
    $vps = Get-Content -LiteralPath $vpsFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $keyFile = Join-Path $connectionRoot $vps.keyFile
    $hostFile = Join-Path $connectionRoot 'oracle-known-hosts'
    foreach ($required in @($keyFile, $hostFile)) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
            throw "缺少连接文件：$required"
        }
    }
    $ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $sshArguments = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'ConnectTimeout=15', '-o', "UserKnownHostsFile=$hostFile", '-i', $keyFile,
        $vps.host)
    $identityCheck = 'exec 2>&1; set -eu; exec 9>/home/ubuntu/fremover/update.lock; flock -n 9 || { echo "更新正在进行，请稍后再启动或停止" >&2; exit 43; }; actual=$(systemctl --user show fremover.service -p WorkingDirectory --value); case "$actual" in /home/ubuntu/fremover-79b42f3|/home/ubuntu/fremover/current) ;; *) echo "服务目录与本项目记录不符，已停止操作" >&2; exit 42 ;; esac; '
    if ($Action -eq 'Start') {
        $remote = $identityCheck + 'sudo -n nginx -t; sudo -n systemctl start nginx; systemctl --user start fremover.service; ready=0; for i in $(seq 1 30); do if curl -fsS --max-time 2 http://127.0.0.1:8615/api/status > /dev/null; then ready=1; break; fi; sleep 1; done; test "$ready" = 1; curl -fsS --max-time 10 --resolve fremover.freclcly.cn:443:127.0.0.1 https://fremover.freclcly.cn/api/status > /dev/null; echo "VPS FreMover 已就绪"'
    } else {
        $remote = $identityCheck + 'systemctl --user stop fremover.service; if systemctl --user is-active --quiet fremover.service; then exit 1; fi; echo "VPS FreMover 已停止"'
    }
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & $ssh @sshArguments $remote 2>&1
        $exitCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousPreference }
    $output = @($output | ForEach-Object { $_.ToString() })
    Add-Content -LiteralPath $logFile -Encoding UTF8 -Value "$(Get-Date -Format o) $Action exit=$exitCode"
    $output | Out-String | Add-Content -LiteralPath $logFile -Encoding UTF8
    if ($exitCode -ne 0) {
        throw "VPS 操作失败，退出码 $exitCode。远程信息：$($output | Out-String)"
    }
    if ($Action -eq 'Start') {
        Write-Host 'VPS FreMover 已启动或复用现有健康服务。'
        if (-not $NoBrowser -and $env:PROJECT_LAUNCHER_NO_BROWSER -ne '1') {
            Start-Process 'https://fremover.freclcly.cn/'
        }
    } else {
        Write-Host 'VPS FreMover 已停止；重复停止不会影响其他服务。'
    }
} catch {
    $message = "操作失败：$($_.Exception.Message)`r`n本地日志：$logFile`r`nVPS 服务日志：journalctl --user -u fremover.service -n 80 --no-pager"
    Add-Content -LiteralPath $logFile -Encoding UTF8 -Value $message
    Write-Host $message -ForegroundColor Red
    exit 1
}
