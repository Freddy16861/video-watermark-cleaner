param(
  [Parameter(Mandatory=$true)][ValidateSet('Start','Stop')][string]$Action,
  [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$projectRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$runtimeRoot = Join-Path $projectRoot '.local-server'
$statePath = Join-Path $runtimeRoot 'state.json'
$config = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'config.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json
$hash = [Security.Cryptography.SHA256]::Create()
$digest = [BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes($projectRoot.ToLowerInvariant()))).Replace('-','').Substring(0,24)
$hash.Dispose()
$mutex = New-Object Threading.Mutex($false, ('Local\ProjectLauncher-' + $digest))
$locked = $false
$startedHere = @()

function Get-VerifiedProcess($record) {
  $running = Get-Process -Id ([int]$record.processId) -ErrorAction SilentlyContinue
  if (-not $running) { return $null }
  try {
    if ($running.StartTime.ToUniversalTime().Ticks.ToString() -ne [string]$record.startTicks) { return $null }
    $native = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$record.processId)
    if (-not $native -or $native.CommandLine -cne $record.commandLine) { return $null }
    return $running
  } catch { return $null }
}
function Get-State {
  if (-not (Test-Path -LiteralPath $statePath)) { return $null }
  $saved = [IO.File]::ReadAllText($statePath, [Text.Encoding]::UTF8) | ConvertFrom-Json
  if (-not [string]::Equals($saved.root, $projectRoot, [StringComparison]::OrdinalIgnoreCase)) { throw '进程记录属于另一个项目，已停止操作。' }
  return $saved
}
function Save-State($records) {
  $saved = @{ version=1; root=$projectRoot; name=$config.name; processes=@($records) }
  $text = ConvertTo-Json -InputObject $saved -Depth 10
  [IO.File]::WriteAllText($statePath, $text, (New-Object Text.UTF8Encoding($false)))
}
function Get-ProcessTree([int]$rootProcessId) {
  $all = @(Get-CimInstance Win32_Process)
  $found = @($all | Where-Object { $_.ProcessId -eq $rootProcessId })
  $front = @($rootProcessId)
  while ($front.Count -gt 0) {
    $next = @($all | Where-Object { $front -contains [int]$_.ParentProcessId -and $found.ProcessId -notcontains $_.ProcessId })
    $found += $next
    $front = @($next | ForEach-Object { [int]$_.ProcessId })
  }
  return $found
}
function Stop-Owned($record) {
  $owned = Get-VerifiedProcess $record
  if (-not $owned) { return }
  $tree = @(Get-ProcessTree ([int]$record.processId))
  # Verify each creation timestamp before stopping it; never kill by image name or port.
  foreach ($item in $tree) {
    $now = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$item.ProcessId) -ErrorAction SilentlyContinue
    if ($now -and $now.CreationDate -eq $item.CreationDate) {
      Stop-Process -Id ([int]$item.ProcessId) -Force -ErrorAction SilentlyContinue
    }
  }
}
function Get-Listeners([int]$port) {
  return @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
}
function Test-Health($service) {
  if (-not $service.url) { return (Get-Listeners ([int]$service.port)).Count -gt 0 }
  try {
    $response = Invoke-WebRequest -Uri $service.url -UseBasicParsing -TimeoutSec 2
    if ($response.StatusCode -ne 200) { return $false }
    if ($service.marker -and -not $response.Content.Contains([string]$service.marker)) { return $false }
    return $true
  } catch { return $false }
}
function Test-ListenerOwnership($service, $record) {
  if (-not (Get-VerifiedProcess $record)) { return $false }
  $family = @(Get-ProcessTree ([int]$record.processId) | ForEach-Object { [int]$_.ProcessId })
  $listeners = @(Get-Listeners ([int]$service.port))
  return $listeners.Count -gt 0 -and @($listeners | Where-Object { $family -notcontains [int]$_.OwningProcess }).Count -eq 0
}
function Open-Frontend {
  if ($config.frontendUrl -and -not $NoBrowser -and $env:PROJECT_LAUNCHER_NO_BROWSER -ne '1') {
    Start-Process -FilePath ([string]$config.frontendUrl) | Out-Null
  }
}
function Quote-Argument([string]$value) {
  # Windows CommandLineToArgvW quoting, including trailing backslashes.
  $escaped = [regex]::Replace($value, '(\\*)"', '$1$1\"')
  $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
  return '"' + $escaped + '"'
}
try {
  try { $locked = $mutex.WaitOne(10000) } catch [Threading.AbandonedMutexException] { $locked = $true }
  if (-not $locked) { throw '另一个启动或停止操作正在运行，请稍后重试。' }
  $saved = Get-State
  if ($Action -eq 'Stop') {
    if ($saved) {
      foreach ($record in @($saved.processes)) { Stop-Owned $record }
      Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
    }
    Write-Host ('已停止本项目服务（未运行时无需操作）：' + $config.name)
    exit 0
  }
  $live = @()
  if ($saved) { $live = @($saved.processes | Where-Object { $null -ne (Get-VerifiedProcess $_) }) }
  if ($live.Count -gt 0) {
    foreach ($service in @($config.services)) {
      $record = @($live | Where-Object { $_.id -eq $service.id })
      if ($record.Count -ne 1 -or -not (Test-Health $service) -or -not (Test-ListenerOwnership $service $record[0])) {
        throw ('已有服务尚未健康就绪，请查看日志，或先运行 stop-server.bat：' + $runtimeRoot)
      }
    }
    Write-Host ('服务已在后台运行，复用现有进程：' + $config.frontendUrl)
    Open-Frontend
    exit 0
  }
  foreach ($file in @($config.requiredFiles)) {
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $file))) { throw ('缺少必要文件：' + $file + '。请按 README 安装依赖或构建项目。') }
  }
  New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null
  foreach ($service in @($config.services)) {
    if ((Get-Listeners ([int]$service.port)).Count -gt 0) { throw ('端口 ' + $service.port + ' 被其他进程占用。未结束任何无关进程。') }
    $command = ([string]$service.command).Replace('{root}', $projectRoot)
    $executable = Get-Command $command -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $executable) { throw ('找不到运行环境：' + $command + '。请按 README 安装。') }
    $arguments = @($service.arguments | ForEach-Object { Quote-Argument (([string]$_).Replace('{root}', $projectRoot)) }) -join ' '
    $stdout = Join-Path $runtimeRoot ($service.id + '.stdout.log')
    $stderr = Join-Path $runtimeRoot ($service.id + '.stderr.log')
    $oldEnvironment = @{}
    if ($service.environment) {
      foreach ($entry in $service.environment.PSObject.Properties) {
        $oldEnvironment[$entry.Name] = [Environment]::GetEnvironmentVariable($entry.Name, 'Process')
        [Environment]::SetEnvironmentVariable($entry.Name, [string]$entry.Value, 'Process')
      }
    }
    $modalConfig = Join-Path $runtimeRoot 'modal-app.txt'
    $publicConfig = Join-Path $runtimeRoot 'public-host.txt'
    if (Test-Path -LiteralPath $publicConfig) {
      $oldEnvironment['WMC_PUBLIC_HOST'] = [Environment]::GetEnvironmentVariable('WMC_PUBLIC_HOST', 'Process')
      [Environment]::SetEnvironmentVariable('WMC_PUBLIC_HOST', [IO.File]::ReadAllText($publicConfig).Trim(), 'Process')
    }
    if (Test-Path -LiteralPath $modalConfig) {
      $oldEnvironment['WMC_MODAL_APP'] = [Environment]::GetEnvironmentVariable('WMC_MODAL_APP', 'Process')
      $modalApp = [IO.File]::ReadAllText($modalConfig).Trim()
      [Environment]::SetEnvironmentVariable('WMC_MODAL_APP', $modalApp, 'Process')
    }
    try {
      $child = Start-Process -FilePath $executable.Source -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    } finally {
      foreach ($entryName in $oldEnvironment.Keys) { [Environment]::SetEnvironmentVariable($entryName, $oldEnvironment[$entryName], 'Process') }
    }
    Start-Sleep -Milliseconds 200
    $native = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $child.Id)
    if (-not $native -or $child.HasExited) { throw ('服务启动后立即退出，请查看：' + $stderr) }
    $record = @{ id=$service.id; processId=$child.Id; startTicks=$child.StartTime.ToUniversalTime().Ticks.ToString(); commandLine=$native.CommandLine }
    $startedHere += $record
    Save-State $startedHere
    $deadline = [DateTime]::UtcNow.AddSeconds(35)
    $healthy = $false
    while ([DateTime]::UtcNow -lt $deadline) {
      if (-not (Get-VerifiedProcess $record)) { throw ('服务已退出，请查看：' + $stderr) }
      if (Test-Health $service) { $healthy = $true; break }
      Start-Sleep -Milliseconds 300
    }
    if (-not $healthy -or -not (Test-ListenerOwnership $service $record)) { throw ('服务未能就绪或端口不属于本项目，请查看：' + $stderr) }
  }
  Write-Host ('服务已在后台就绪：' + $config.frontendUrl)
  Write-Host ('日志目录：' + $runtimeRoot)
  Open-Frontend
} catch {
  foreach ($record in $startedHere) { Stop-Owned $record }
  if ($startedHere.Count -gt 0) { Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue }
  Write-Host ('操作失败：' + $_.Exception.Message) -ForegroundColor Red
  Write-Host ('日志目录：' + $runtimeRoot)
  exit 1
} finally {
  if ($locked) { $mutex.ReleaseMutex() }
  $mutex.Dispose()
}
