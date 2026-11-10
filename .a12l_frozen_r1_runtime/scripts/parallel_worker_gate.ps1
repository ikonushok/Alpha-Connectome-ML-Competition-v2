<#!
.SYNOPSIS
Host-visible admission check BEFORE Python. Never signals or modifies a process.
.DESCRIPTION
Exit 0: safe to start Python and ask WorkerPool for an atomic reservation.
Exit 75: policy is disabled. Foreign/legacy Python is telemetry only.
Exit 74: telemetry unavailable. Sandbox-local empty process lists are NOT trusted;
rerun this read-only shell command with host visibility if CIM access is denied.
The Python WorkerPool still checks resources, freeze remains a separate gate.
ValidationProbe only permits coordinator synthetic checks with no Python alive;
it does not enable resource leases or scientific fit.
#>
[CmdletBinding()]
param(
    [string]$Policy = '',
    [ValidateRange(0, 45)][int]$WaitSeconds = 0,
    [switch]$ValidationProbe
)
$ErrorActionPreference = 'Stop'
if (-not $Policy) {
    $Policy = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) '../configs/parallel_workers_v1.json'
}
$gateStarted = [Diagnostics.Stopwatch]::StartNew()
try {
    do {
        $policyPath = (Resolve-Path -LiteralPath $Policy).Path
        $root = Split-Path (Split-Path $policyPath -Parent) -Parent
        $contract = Get-Content -Raw -LiteralPath $policyPath | ConvertFrom-Json
        if ($contract.schema -ne 'parallel_workers_v1') { throw 'Unsupported policy schema' }
        $hostOS = Get-CimInstance Win32_OperatingSystem
        if (-not $hostOS.TotalVisibleMemorySize) { throw 'Host process visibility unavailable' }
        $inventory = @(Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name)
        $python = @($inventory | Where-Object { $_.Name -in @('python.exe','pythonw.exe') })
        $created = @{}
        foreach ($process in $python) {
            $native = Get-Process -Id $process.ProcessId -ErrorAction Stop
            $created[[int]$process.ProcessId] = [string]$native.StartTime.ToUniversalTime().ToFileTimeUtc()
        }
        $allowed = [Collections.Generic.HashSet[int]]::new()
        $registryRelative = [string]$contract.registry_directory
        if ([IO.Path]::IsPathRooted($registryRelative) -or $registryRelative -match '(^|[/\\])\.\.([/\\]|$)') {
            throw 'Registry escaped repository'
        }
        $registry = Join-Path (Join-Path $root $registryRelative) 'state.json'
        if (Test-Path -LiteralPath $registry) {
            $state = Get-Content -Raw -LiteralPath $registry | ConvertFrom-Json
            if ($state.schema -ne 'parallel_state_v1') { throw 'Invalid worker registry' }
            foreach ($property in $state.leases.PSObject.Properties) {
                $lease = $property.Value
                if ($lease.closed -or $created[[int]$lease.pid] -ne [string]$lease.created) { continue }
                $members = [Collections.Generic.HashSet[int]]::new()
                [void]$members.Add([int]$lease.pid)
                do {
                    $changed = $false
                    foreach ($process in $inventory) {
                        if ($members.Contains([int]$process.ParentProcessId)) {
                            if ($members.Add([int]$process.ProcessId)) { $changed = $true }
                        }
                    }
                } while ($changed)
                foreach ($member in $members) { [void]$allowed.Add($member) }
                # The venv launcher is a Python ancestor, not another experiment.
                $cursor = [int]$lease.pid
                $visited = [Collections.Generic.HashSet[int]]::new()
                while ($visited.Add($cursor)) {
                    $current = $inventory | Where-Object { $_.ProcessId -eq $cursor } | Select-Object -First 1
                    if (-not $current -or -not $current.ParentProcessId) { break }
                    $cursor = [int]$current.ParentProcessId
                    if ($created.ContainsKey($cursor)) { [void]$allowed.Add($cursor) }
                }
            }
        }
        $legacy = @($contract.protected_legacy.observed_processes | Where-Object {
            $created[[int]$_.pid] -eq [string]$_.created
        })
        $unknown = @($python | Where-Object { -not $allowed.Contains([int]$_.ProcessId) })
        $enabled = $contract.execution_enabled -eq $true -and ([string]$contract.validation_status).StartsWith('passed')
        $safe = $enabled -or $ValidationProbe
        $reason = if (-not $enabled -and -not $ValidationProbe) { 'pending_synthetic_validation' }
            else { 'ready_to_request_atomic_reservation' }
        $result = [ordered]@{
            safe_to_start_python = [bool]$safe
            policy_enabled = [bool]$enabled
            validation_only = [bool]$ValidationProbe
            reason = $reason
            legacy_pids = @($legacy | ForEach-Object { $_.pid })
            unknown_python_pids = @($unknown | ForEach-Object { $_.ProcessId })
            host_visibility_confirmed = $true
            fit_permission = $false
        }
        if ($safe -or $gateStarted.Elapsed.TotalSeconds -ge $WaitSeconds) { break }
        Start-Sleep -Milliseconds ([int][Math]::Min(5000, 1000 * ($WaitSeconds - $gateStarted.Elapsed.TotalSeconds)))
    } while ($true)
    $result | ConvertTo-Json -Depth 5 -Compress
    if ($safe) { exit 0 }
    exit 75
} catch {
    [ordered]@{safe_to_start_python=$false; reason='telemetry_unavailable';
        detail=$_.Exception.Message; host_visibility_confirmed=$false; fit_permission=$false} |
        ConvertTo-Json -Compress
    exit 74
}
