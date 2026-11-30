# Extended oracle set chain (task 2.5), detached and resumable. Every step is skipped when its
# output is complete, a step's real exit code is checked (no pipes), and the expected output is
# verified; the first failure stops the chain with its exit code in the log.
#
# Start (detached from any terminal or session; chain.err catches the script's own errors):
#   Invoke-CimMethod Win32_Process Create @{CommandLine='cmd /c powershell -NoProfile -ExecutionPolicy Bypass -File <this> -Repo <worktree> -Data <data\oracle-ext> 2> <data\oracle-ext>\chain.err'}
# Check: Get-Content <Data>\chain.log -Tail 20   (per-step output in <Data>\logs\)
# Stop:  taskkill /PID <pid in chain.pid> /T /F; then docker ps -q --filter name=stackkit-oracle | % { docker rm -f $_ }
# Resume: start it again; finished steps are skipped and the oracle runner skips done positions.
param(
  [Parameter(Mandatory)] [string]$Repo,
  [Parameter(Mandatory)] [string]$Data,
  [int]$Workers = 11,
  [int]$LastBatch = 10
)
$ErrorActionPreference = "Stop"
$root = Split-Path $Data -Parent  # ...\data
$py = Join-Path $Repo ".venv\Scripts\python.exe"
$env:STACKKIT_ENGINE_DIR = Join-Path (Split-Path $root -Parent) "stackrabbit"
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force "$Data\logs", "$Data\oracle", "$Data\ceiling", "$Data\published-e173f46" | Out-Null
$log = "$Data\chain.log"
$PID | Set-Content "$Data\chain.pid"

function Log($msg) {  # a reader (tail, an editor) may hold the file briefly: retry, never die
  $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg`r`n"
  foreach ($i in 1..30) {
    try { [IO.File]::AppendAllText($log, $line); return } catch { Start-Sleep -Milliseconds 500 }
  }
}

function Positions($file) {  # position lines (with "index") in a JSONL file, 0 if missing
  if (-not (Test-Path $file)) { return 0 }
  return (Select-String -Path $file -Pattern '"index":' -SimpleMatch).Count
}

function Run($name, [string[]]$pyArgs) {
  Log "START $name"
  $p = Start-Process -FilePath $py -ArgumentList $pyArgs -WorkingDirectory $Repo -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput "$Data\logs\$name.out" -RedirectStandardError "$Data\logs\$name.err"
  if ($p.ExitCode -ne 0) {
    Log "FAIL $name exit $($p.ExitCode) (see logs\$name.err)"
    exit $p.ExitCode
  }
  Log "DONE $name"
}

function Expect($name, $file, $n) {
  $got = Positions $file
  if ($got -ne $n) { Log "FAIL $name produced $got of $n positions in $file"; exit 90 }
}

function WaitForWriter($dir) {  # another live writer (e.g. a run started by hand) holds the dir
  while ($true) {
    try { $owner = [int](Get-Content "$dir\.writer.lock" -Raw -ErrorAction Stop) } catch { break }  # gone
    if (-not (Get-Process -Id $owner -ErrorAction SilentlyContinue)) { break }
    Log "waiting for writer $owner on $dir"
    Start-Sleep 60
  }
}

Log "chain start (pid $PID, $Workers workers, batches 1..$LastBatch)"

# 1. Teacher positions: new games, seeds 5,000,000+ (resumes; returns at once when the quota is met)
if (-not (Test-Path "$Data\positions.jsonl")) {
  WaitForWriter "$Data\teacher"
  Run "teacher" @("-m", "stackkit_net.data.generate", "$Data\teacher", "--workers", "$Workers",
    "--target", "3500", "--seed-base", "5000000")
  # 2. Student positions: games of the DAgger-r1 student on CPU, seeds 6,000,000+, every 8th move only
  WaitForWriter "$Data\student"
  Run "student" @("-m", "stackkit_net.data.dagger", "play", "$Data\student",
    "--checkpoint", (Join-Path (Split-Path $root -Parent) "runs\dagger-r1-full\c64-s2\best.pt"),
    "--round", "0", "--budget", "1700", "--every", "8", "--margin-below", "0",
    "--height-at-least", "99", "--seed-base", "6000000", "--device", "cpu")
  # 3. Pre-registered order (written once, before any agent is scored)
  Run "sample" @("-m", "stackkit_net.bench.extended", "sample", "$Data", "--teacher", "$Data\teacher",
    "--student", "$Data\student", "--order-seed", "20261201", "--exclude", "$root\v1",
    "$root\v1-quarantine-dup-20261127", "$root\dagger-r1", "$root\dagger-r2")
}
Expect "sample" "$Data\positions.jsonl" 5000

function Oracle($name, $in, $out, [string[]]$extra = @()) {
  $n = Positions $in
  if ((Positions $out) -eq $n) { Log "skip $name (complete)"; return }
  Run $name (@("-m", "stackkit_net.engine.oracle", $in, $out, "--workers", "$Workers") + $extra)
  Expect $name $out $n
}

# 4. Pilot: batch 1 on the canonical sequences
Oracle "oracle-batch-01" "$Data\positions\batch-01.jsonl" "$Data\oracle\batch-01.jsonl"
# 5. Ceiling: batch 1 again on independent playout sequences, then the self-agreement report
Oracle "ceiling-reseed" "$Data\positions\batch-01.jsonl" "$Data\ceiling\batch-01.reseed.jsonl" @("--sequence-seed", "1")
if (-not (Test-Path "$Data\ceiling\report.json")) {
  Run "ceiling-report" @("-m", "stackkit_net.bench.extended", "ceiling", "$Data\oracle\batch-01.jsonl",
    "$Data\ceiling\batch-01.reseed.jsonl", "$Data\ceiling\report.json")
}
# 6. Batches 2..LastBatch in pre-registered order
foreach ($k in 2..$LastBatch) {
  $b = "batch-{0:d2}" -f $k
  Oracle "oracle-$b" "$Data\positions\$b.jsonl" "$Data\oracle\$b.jsonl"
}
# 7. StackRabbit's 400 published positions re-rated at the pin (originals untouched)
$src = Join-Path $env:STACKKIT_ENGINE_DIR "src\benchmark\data"
Oracle "published-standard" "$src\benchmark_positions.jsonl" "$Data\published-e173f46\oracle_positions.jsonl"
Oracle "published-hard" "$src\hard_benchmark_positions.jsonl" "$Data\published-e173f46\hard_oracle_positions.jsonl"
Log "chain done"
