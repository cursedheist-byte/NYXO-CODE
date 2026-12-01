<#
.SYNOPSIS
    Launch (or resume) the English-only Phase-8 pretraining run.

.DESCRIPTION
    This is the run that produces the deliverable: a coding-specialist model
    trained on English instructions and code, with no Hindi in the corpus.

    The configuration is the one the Phase-8 pilot was measured with, and the
    one whose checkpoints already carry the best functional results of the
    whole project:

    * the **corpus** is ``nyxo-code-multilang-corpus-v1`` - 638,778 training
      records and 160,235,224 tokens, with **no Hindi pool**. Corpus v2 adds
      66,486 Hindi instruction records (20.7M tokens, 11.46 % of the corpus)
      and a Devanagari-optimised tokenizer; that configuration existed only
      to satisfy a Hindi requirement that the owner has since dropped, so it
      was abandoned at step 1,000 of 12,000 and its artefacts are kept as the
      record of that branch.
    * the **tokenizer** is ``phase8_byte_level_bpe_32k_v1``.
    * the **schedule** is the same 12,000 steps, the same batch shape and the
      same learning rate, so the pilot's measurements remain comparable.

    The run resumes from its newest loadable checkpoint with its optimiser
    state: ``checkpoint_step_0003500.pt``, which is where the run stopped.
    The supervisor takes a lock file, so starting it twice is harmless - the
    second instance exits immediately.

.PARAMETER Steps
    The training schedule. The default matches the Phase-8 pilot so the two
    runs are comparable.

.PARAMETER RunId
    The run id. It must be stable across restarts, because that is what the
    supervisor resumes from.

.PARAMETER KeepLastCheckpoints
    How many step checkpoints to keep. The default is 8 rather than the
    pilot's 24: this machine has about 9 GB free, a checkpoint pair is
    1.49 GB, and the trainer refuses to write a checkpoint below 4 GB free.
    The trainer keeps the optimiser state only for the two newest
    checkpoints, so 8 keeps 8 weights plus 2 optimiser files - about 5.2 GB.

.EXAMPLE
    pwsh -File scripts/launch_phase8_v5_run.ps1
#>

[CmdletBinding()]
param(
    [int] $Steps = 12000,
    [string] $RunId = 'phase8-multilang-132m-pretrain-v5',
    [string] $DatasetVersion = 'nyxo-code-multilang-corpus-v1',
    [string] $TokenizerVersion = 'phase8_byte_level_bpe_32k_v1',
    [int] $KeepLastCheckpoints = 8
)

$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Supervisor = Join-Path $Root 'scripts\run_phase8_pretrain.py'
$LogDir = Join-Path $Root 'studio\workspace\supervisor'

if (-not (Test-Path $Python)) { throw "project python not found: $Python" }
if (-not (Test-Path $Supervisor)) { throw "supervisor not found: $Supervisor" }

$DatasetDir = Join-Path $Root "studio\workspace\datasets\$DatasetVersion"
$TokenizerDir = Join-Path $Root "configs\tokenizer\$TokenizerVersion"
foreach ($path in @($DatasetDir, $TokenizerDir)) {
    if (-not (Test-Path $path)) { throw "missing: $path" }
}

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }

$arguments = @(
    $Supervisor,
    '--config', (Join-Path $Root 'configs\model\modern_132m_ctx1024.json'),
    '--dataset-dir', $DatasetDir,
    '--tokenizer', $TokenizerDir,
    '--steps', "$Steps",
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

$out = Join-Path $LogDir 'phase8-v5.out.log'
$err = Join-Path $LogDir 'phase8-v5.err.log'
$process = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $Root `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err

Write-Output "supervisor pid: $($process.Id)"
Write-Output "run id       : $RunId"
Write-Output "dataset      : $DatasetDir"
Write-Output "tokenizer    : $TokenizerDir"
Write-Output "logs         : $out / $err"
