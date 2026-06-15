$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Picture = ([string][char]0x753b) + ([string][char]0x9762)
$ImageDir = Join-Path (Join-Path $HOME 'Documents') (Join-Path $Picture 'war_recon_klein_round_02_100_each\B_coastal_ground_tanks_variants')
$OutRoot = Join-Path $Root 'B_validation_qwen35b_20260614'
$Log = Join-Path $OutRoot 'run.log'

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
"start $(Get-Date -Format o)" | Set-Content -LiteralPath $Log -Encoding UTF8
"image_dir=$ImageDir" | Add-Content -LiteralPath $Log -Encoding UTF8

for ($start = 1; $start -le 100; $start += 5) {
  $end = [Math]::Min($start + 4, 100)
  $BatchName = 'batch_{0:D3}_{1:D3}' -f $start, $end
  $BatchDir = Join-Path $OutRoot $BatchName
  $XmlDir = Join-Path $BatchDir 'xml'
  New-Item -ItemType Directory -Force -Path $BatchDir | Out-Null
  "batch_start $BatchName $(Get-Date -Format o)" | Add-Content -LiteralPath $Log -Encoding UTF8

  & python (Join-Path $Root 'visual_annotation_agent.py') run `
    --image-dir $ImageDir `
    --start-index $start `
    --limit 5 `
    --out-dir $BatchDir `
    --xml-dir $XmlDir `
    --min-objects 1 `
    --max-candidates 16 `
    --max-objects 2 `
    --min-confidence 0.55 `
    --gold-iou-threshold 0.30 `
    --scene-hint 'High-altitude coastal UAV reconnaissance. Sea must be empty; targets are tiny land tanks near smoke, beach, dunes, or churned tracks.' `
    *> (Join-Path $BatchDir 'console.log')

  if ($LASTEXITCODE -ne 0) {
    "batch_fail $BatchName exit=$LASTEXITCODE $(Get-Date -Format o)" | Add-Content -LiteralPath $Log -Encoding UTF8
    exit $LASTEXITCODE
  }

  "batch_done $BatchName $(Get-Date -Format o)" | Add-Content -LiteralPath $Log -Encoding UTF8
}

"done $(Get-Date -Format o)" | Add-Content -LiteralPath $Log -Encoding UTF8
