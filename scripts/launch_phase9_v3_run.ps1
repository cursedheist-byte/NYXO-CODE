<#
.SYNOPSIS
    Launch the Hindi-capable Phase-9 pretraining run.

.DESCRIPTION
    Phase 9 is the same architecture and the same 12,000-step schedule as the
    Phase-8 pilot, run on the corpus that carries the acquired Hindi
    instruction pool and tokenised with the v3 vocabulary.

    Three things change against the Phase-8 run, and each is deliberate:

    * the **corpus** is ``nyxo-code-multilang-corpus-v2`` - 692,192 training
      records and 180,625,424 tokens, against 638,778 records and
      160,235,224 tokens for v1. The difference is the acquired Hindi pool
      (66,486 records, Apache-2.0) plus the near-duplicate and contamination
      re-screening the rebuild applies.
    * the **tokenizer** is ``phase9-32k-v3``, which encodes Devanagari at
      1.6162 chars/token against 0.6778 for v1 - a 2.38x improvement, with
      every one of the fifteen code languages within 1.4 % of the old
      vocabulary.
    * the **special token ids** are unchanged at 0-10, so the prompt format
      and the masking rules are unchanged too.

    Because the vocabulary changes, every Phase-8 checkpoint is invalid for
    this run: it starts from step 0. The Phase-8 checkpoints stay on disk as
    the pilot's record.

    The supervisor takes a lock file, so starting it twice is harmless - the
    second instance exits immediately. It resumes from the newest checkpoint
    that can actually be loaded.

.PARAMETER Steps
    The training schedule. The default matches the Phase-8 pilot so the two
    runs are comparable.

.PARAMETER RunId
    The run id. It must be stable across restarts, because that is what the
    supervisor resumes from.

.PARAMETER KeepLastCheckpoints
    How many step checkpoints to keep. The default is 8 rather than the
    Phase-8 pilot's 24: this machine has 13.2 GB free and a checkpoint pair
    is 1.49 GB, so 24 would leave no headroom for the checkpoint the
    trainer is trying to write. The trainer also refuses to write a
    checkpoint below 4 GB free, so an over-full policy would stop the run
    rather than slow it down.

.EXAMPLE
    pwsh -File scripts/launch_phase9_v3_run.ps1
#>

[CmdletBinding()]
param(
    [int] $Steps = 12000,
    [string] $RunId = 'phase9-multilang-132m-pretrain-v1',
    [string] $DatasetVersion = 'nyxo-code-multilang-corpus-v2',
    [string] $TokenizerVersion = 'phase9_byte_level_bpe_32k_v3',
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

$out = Join-Path $LogDir 'phase9-v3.out.log'
$err = Join-Path $LogDir 'phase9-v3.err.log'
$process = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $Root `
    -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err

Write-Output "supervisor pid: $($process.Id)"
Write-Output "run id       : $RunId"
Write-Output "dataset      : $DatasetDir"
Write-Output "tokenizer    : $TokenizerDir"
Write-Output "logs         : $out / $err"
