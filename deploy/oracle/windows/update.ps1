param(
    [ValidateSet('Update', 'Rollback', 'Check')][string]$Action = 'Update',
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$connectionRoot = Split-Path -Parent $projectRoot
$runtimeRoot = Join-Path $projectRoot '.local-server'
New-Item -ItemType Directory -Force $runtimeRoot | Out-Null
$logFile = Join-Path $runtimeRoot 'vps-update.log'
$vpsFile = Join-Path $connectionRoot 'vps.json'
if (-not (Test-Path -LiteralPath $vpsFile -PathType Leaf)) { throw "缺少 $vpsFile：请按 deploy/oracle/windows/vps.example.json 填写 host 和 keyFile" }
$vps = Get-Content -LiteralPath $vpsFile -Raw -Encoding UTF8 | ConvertFrom-Json
$sshArguments = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
    '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
    '-o', "UserKnownHostsFile=$(Join-Path $connectionRoot 'oracle-known-hosts')",
    '-i', (Join-Path $connectionRoot $vps.keyFile), $vps.host)
function Invoke-Vps([string]$Command) {
    $previousPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5.1 treats successful native stderr as ErrorRecord.
        $ErrorActionPreference = 'Continue'
        $output = & ssh.exe @sshArguments $Command 2>&1
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousPreference }
    $value = (($output | ForEach-Object { $_.ToString() }) -join "`n").Trim()
    if ($code -ne 0) { throw "SSH 操作失败（$code）：$value" }
    return $value
}
try {
    foreach ($name in @('oracle-known-hosts', $vps.keyFile)) {
        if (-not (Test-Path -LiteralPath (Join-Path $connectionRoot $name))) { throw "缺少连接文件：$name" }
    }
    if ($Action -eq 'Check') {
        Write-Host (Invoke-Vps 'python3 /home/ubuntu/fremover/bin/updater.py check')
        exit 0
    }
    $runId = [guid]::NewGuid().ToString('N')
    $verb = $Action.ToLowerInvariant()
    Write-Host '正在启动 VPS 更新任务；关闭此窗口不会取消服务器任务。'
    # A transient user service owns the task, independently of the local SSH session.
    $remote = "systemd-run --user --unit=fremover-update --collect --property=Type=exec --property=RuntimeMaxSec=2400 --property=TimeoutStopSec=90 '--property=ExecStopPost=/usr/bin/python3 /home/ubuntu/fremover/bin/updater.py recover' /usr/bin/python3 -u /home/ubuntu/fremover/bin/updater.py $verb $runId"
    $started = Invoke-Vps $remote
    Add-Content -LiteralPath $logFile -Encoding UTF8 -Value "$(Get-Date -Format o) $Action $runId`r`n$started"
    Write-Host '正在获取 GitHub 版本、安装依赖和检查服务，首次更新可能需要几分钟。'
    $deadline = (Get-Date).AddMinutes(42)
    $lastProgress = Get-Date
    $completed = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        $raw = Invoke-Vps 'if test -f /home/ubuntu/fremover/status.json; then cat /home/ubuntu/fremover/status.json; else echo "{}"; fi'
        $state = $raw | ConvertFrom-Json
        if ($state.runId -eq $runId -and $state.state -in @('success', 'error')) { $completed = $true; break }
        $active = Invoke-Vps 'systemctl --user is-active fremover-update.service || true'
        if ($active -notin @('active', 'activating', 'deactivating')) {
            # One final read avoids a race between service completion and the previous status read.
            $state = (Invoke-Vps 'cat /home/ubuntu/fremover/status.json') | ConvertFrom-Json
            if ($state.runId -eq $runId -and $state.state -in @('success', 'error')) { $completed = $true; break }
            throw "VPS 更新进程已退出，请查看 /home/ubuntu/fremover/logs/$runId.log 和 fremover-update 日志。"
        }
        if (((Get-Date) - $lastProgress).TotalSeconds -ge 15) {
            Write-Host (Invoke-Vps "tail -n 3 /home/ubuntu/fremover/logs/$runId.log")
            $lastProgress = Get-Date
        }
    }
    if (-not $completed) { throw '等待超时；请检查 VPS 任务状态，不要立即重复更新。' }
    $details = Invoke-Vps "tail -n 100 /home/ubuntu/fremover/logs/$runId.log"
    Add-Content -LiteralPath $logFile -Encoding UTF8 -Value $details
    if ($state.state -eq 'error') { throw "VPS 操作失败：$($state.message)`r`n$details" }
    # Check external HTTPS from this computer, as well as the VPS's own health check.
    $health = Invoke-RestMethod -Uri 'https://fremover.freclcly.cn/api/status' -TimeoutSec 20
    if ($health.public_trial -ne $true) { throw 'VPS 报告完成，但本机公网健康检查未通过，请查看日志。' }
    Write-Host "操作成功，VPS 版本：$($state.commit)" -ForegroundColor Green
    Write-Host "本机日志：$logFile"
    Write-Host "VPS 日志：/home/ubuntu/fremover/logs/$runId.log"
    if (-not $NoBrowser -and $env:PROJECT_LAUNCHER_NO_BROWSER -ne '1') {
        Start-Process 'https://fremover.freclcly.cn/'
    }
} catch {
    $message = "操作未成功：$($_.Exception.Message)`r`n本机日志：$logFile`r`n若 SSH 中断，VPS 任务可能仍在运行；不要据此判断更新失败。"
    Add-Content -LiteralPath $logFile -Encoding UTF8 -Value $message
    Write-Host $message -ForegroundColor Red
    exit 1
}
