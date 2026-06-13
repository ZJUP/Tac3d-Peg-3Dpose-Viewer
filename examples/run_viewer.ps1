param(
    [Parameter(Mandatory = $true)]
    [string]$PyTac3DDir,

    [string]$LeftSn = "DM1-GWM0066",
    [string]$RightSn = "DM1-GWM0058",
    [int]$Port = 9988
)

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$env:PYTHONPATH = Join-Path $repoRoot "src"

python -m tac3d_peg_3dpose_viewer.viewer `
    --sdk-pytac3d-dir $PyTac3DDir `
    --left-sn $LeftSn `
    --right-sn $RightSn `
    --port $Port `
    --contact-selection weighted `
    --deformed-min-score 0.05 `
    --weight-power 2.0 `
    --axis-filter ema `
    --ema-alpha 0.5
