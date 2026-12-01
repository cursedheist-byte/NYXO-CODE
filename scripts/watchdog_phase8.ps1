<#
.SYNOPSIS
    Keep the Phase-8 pretraining supervisor alive.

.DESCRIPTION
    The supervisor (``scripts/run_phase8_pretrain.py``) already restarts the
    trainer when the trainer crashes. It does not help when the *supervisor*
    itself dies, which happens whenever this VM is powered off by the
    hypervisor - the process is gone with the machine.

    This watchdog closes that gap from inside the session: it polls, and if
    no supervisor process is running it starts one with the same arguments.
    The supervisor takes a lock file, so a relaunch while a supervisor is
    still alive is harmless - the second instance exits immediately - and the
    watchdog additionally checks for the process itself before acting.

    This script is *transient*. It is not an operating-system registration: it
    runs while this process lives and it writes nothing outside the project
    directory. A permanent logon-time registration is a separate, explicitly
    authorised step (``scripts/install_autoresume_task.ps1``).

.PARAMETER RunId
    The run id to resume. The supervisor resumes from the newest loadable
    checkpoint, so the run id must be stable across restarts.

.PARAMETER IntervalSeconds
    How long to sleep between polls.

.PARAMETER MaxIterations
    Stop after this many polls. 0 means run until the process is stopped.

.PARAMETER PauseMarker
    A file whose presence tells the watchdog that a deliberate pause is in
    progress - for example a GPU evaluation that must not share the card with
    the trainer. While the marker exists the watchdog does not relaunch the
    supervisor. Remove the file to resume the watchdog's protection.

.PARAMETER StalePauseMinutes
    How old a pause marker may be before the watchdog treats it as stale and
    resumes the trainer. The marker exists so a power-off cannot silence the
    watchdog for good, but a *deliberate* pause is not a power-off: the
    evaluation that writes the marker refreshes it periodically, so a marker
    that is being refreshed is never stale. The default is generous enough
    to cover a full three-suite evaluation of the 322-task held-out suite.

.EXAMPLE
    pwsh -File scripts/watchdog_phase8.ps1 -RunId phase8-multilang-132m-pretrain-v5
#>

[CmdletBinding()]
param(
    [string] $RunId = 'phase8-multilang-132m-pretrain-v5',
    [int] $IntervalSeconds = 60,
    [int] $MaxIterations = 0,
    [string] $DatasetVersion = 'nyxo-code-multilang-corpus-v1',
    [string] $TokenizerVersion = 'phase8_byte_level_bpe_32k_v1',
    [string] $PauseMarker = '',
    [int] $StalePauseMinutes = 240,
    [int] $KeepLastCheckpoints = 8
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Supervisor = Join-Path $Root 'scripts\run_phase8_pretrain.py'
$LogDir = Join-Path $Root 'studio\workspace\supervisor'
$WatchdogLog = Join-Path $LogDir 'watchdog.log'

if (-not (Test-Path $Python)) { throw "project python not found: $Python" }
if (-not (Test-Path $Supervisor)) { throw "supervisor not found: $Supervisor" }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }

function Write-WatchdogLog([string] $Message) {
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    $line = "$stamp $Message"
    Add-Content -Path $WatchdogLog -Value $line -Encoding UTF8
    Write-Output $line
}

function Test-SupervisorRunning {
    try {
        $procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction Stop
    } catch {
        return $false
    }
    foreach ($proc in $procs) {
        if ($proc.CommandLine -and $proc.CommandLine -like "*run_phase8_pretrain.py*") {
            return $true
        }
    }
    return $false
}

$arguments = @(
    $Supervisor,
    '--config', (Join-Path $Root 'configs\model\modern_132m_ctx1024.json'),
    '--dataset-dir', (Join-Path $Root "studio\workspace\datasets\$DatasetVersion"),
    '--tokenizer', (Join-Path $Root "configs\tokenizer\$TokenizerVersion"),
    '--steps', '12000',
    '--run-id', $RunId,
    '--max-tokens-per-batch', '32768',
    '--max-records-per-batch', '512',
    '--bucket-tokens', '64',
    '--learning-rate', '3e-4',
    '--warmup-steps', '300',
    '--checkpoint-interval', '250',
    '--validation-interval', '500',
    '--keep-last-checkpoints', "$KeepLastCheckpoints",
    '--min-free-disk', '4000000000',
    '--max-restarts', '200',
    '--restart-delay', '10'
)

$iteration = 0
if (-not $PauseMarker) {
    $PauseMarker = Join-Path $LogDir 'PAUSED'
}
Write-WatchdogLog "watchdog started for run '$RunId' (dataset $DatasetVersion, tokenizer $TokenizerVersion); pause marker $PauseMarker"

while ($true) {
    $iteration++
    if ($MaxIterations -gt 0 -and $iteration -gt $MaxIterations) {
        Write-WatchdogLog "watchdog reached $MaxIterations polls, exiting"
        break
    }

    if (Test-Path $PauseMarker) {
        # A marker that is older than the pause window is stale - it would
        # otherwise survive a reboot and silence the watchdog for good.
        #
        # The window is measured from the marker's *last write*, and the
        # process that pauses the trainer refreshes it while it works, so a
        # pause in progress is never mistaken for a stale one. The default
        # window is deliberately generous: a full three-suite evaluation of
        # the 322-task held-out suite takes longer than a short window, and
        # a window that expires mid-evaluation puts the trainer back on the
        # card and corrupts the measurement.
        $markerAge = (Get-Date) - (Get-Item $PauseMarker).LastWriteTime
        if ($markerAge.TotalMinutes -le $StalePauseMinutes) {
            Write-WatchdogLog ("poll $iteration : pause marker present ({0:N0} min old), not relaunching" -f $markerAge.TotalMinutes)
        } else {
            # The marker also names the process that owns it. If that
            # process is still running, the pause is live and the age is
            # irrelevant - the owner refreshes the marker and the age only
            # grows because it has not been refreshed recently.
            $ownerPid = $null
            try {
                $ownerLine = Select-String -Path $PauseMarker -Pattern '^pid=(\d+)$' -ErrorAction Stop |
                    Select-Object -First 1
                if ($ownerLine) {
                    $ownerPid = [int]$ownerLine.Matches[0].Groups[1].Value
                }
            } catch {
                $ownerPid = $null
            }
            $ownerAlive = $false
            if ($ownerPid) {
                $ownerAlive = $null -ne (Get-Process -Id $ownerPid -ErrorAction SilentlyContinue)
            }
            if ($ownerAlive) {
                Write-WatchdogLog ("poll $iteration : pause marker is {0:N0} min old but its owner (pid {1}) is alive, not relaunching" -f $markerAge.TotalMinutes, $ownerPid)
            } else {
                Write-WatchdogLog ("poll $iteration : pause marker is stale ({0:N0} min old, limit {1} min), ignoring it" -f $markerAge.TotalMinutes, $StalePauseMinutes)
                Remove-Item $PauseMarker -Force -ErrorAction SilentlyContinue
            }
        }
    } elseif (Test-SupervisorRunning) {
        Write-WatchdogLog "poll $iteration : supervisor alive, nothing to do"
    } else {
        Write-WatchdogLog "poll $iteration : supervisor NOT running, relaunching"
        $out = Join-Path $LogDir 'phase8-watchdog.out.log'
        $err = Join-Path $LogDir 'phase8-watchdog.err.log'
        try {
            Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $Root `
                -WindowStyle Hidden -PassThru `
                -RedirectStandardOutput $out -RedirectStandardError $err | Out-Null
            Write-WatchdogLog "poll $iteration : supervisor launched"
        } catch {
            Write-WatchdogLog "poll $iteration : launch FAILED - $($_.Exception.Message)"
        }
    }

    Start-Sleep -Seconds $IntervalSeconds
}
