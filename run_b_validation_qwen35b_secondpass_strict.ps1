$ErrorActionPreference = 'Stop'

$workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
$picture = ([string][char]0x753b) + ([string][char]0x9762)
$imageDir = Join-Path (Join-Path $HOME 'Documents') (Join-Path $picture 'war_recon_klein_round_02_100_each\B_coastal_ground_tanks_variants')
$firstRoot = Join-Path $workspace 'B_validation_qwen35b_20260614'
$summaryCsv = Join-Path $firstRoot 'summary.csv'
$outRoot = Join-Path $workspace 'B_validation_qwen35b_20260614_secondpass_strict'
$xmlDir = Join-Path $outRoot 'xml'
$imageList = Join-Path $outRoot 'zero_failure_images.txt'
$consoleLog = Join-Path $outRoot 'console.log'
$runLog = Join-Path $outRoot 'run.log'

New-Item -ItemType Directory -Force -Path $outRoot | Out-Null
New-Item -ItemType Directory -Force -Path $xmlDir | Out-Null

Import-Csv -LiteralPath $summaryCsv |
    Where-Object { $_.status -eq 'fail_zero_object' } |
    ForEach-Object { Join-Path $imageDir $_.image } |
    Set-Content -LiteralPath $imageList -Encoding UTF8

"start $(Get-Date -Format o)" | Set-Content -LiteralPath $runLog -Encoding UTF8
"image_list $imageList" | Add-Content -LiteralPath $runLog -Encoding UTF8

Push-Location $workspace
try {
    python .\visual_annotation_agent.py run `
        --image-list $imageList `
        --out-dir $outRoot `
        --xml-dir $xmlDir `
        --max-candidates 40 `
        --candidate-pool 180 `
        --coastal-land-prior `
        --dark-land-candidates `
        --min-objects 1 `
        --min-confidence 0.70 `
        --scene-hint 'Coastal UAV view. Accept only visible tanks or armored tracked vehicles on land when the marked rectangle covers the vehicle body itself; reject sea, waves, surf line, beach texture, roads, smoke, shadows, tracks, and nearby-but-outside vehicles.' `
        *> $consoleLog
}
finally {
    Pop-Location
}

"done $(Get-Date -Format o)" | Add-Content -LiteralPath $runLog -Encoding UTF8
