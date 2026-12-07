$ErrorActionPreference = "Stop"

$srcDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$rootDir = (Resolve-Path (Join-Path $srcDir "..")).Path -replace "\\", "/"
$python = (Resolve-Path (Join-Path $rootDir ".venv-metal-dp3/Scripts/python.exe")).Path

Set-Location $srcDir

& $python -u MultiAgentSystem.py `
    --exp_name deepseek_flash_metal_bar1 `
    --max_iter 1 `
    --model deepseek-flash `
    --data_range 85-86 `
    --dataset_dir "$rootDir/dataset" `
    --working_dir "$rootDir/runs/deepseek_flash_metal_bar1/" `
    --n_process 1 `
    --system Metal `
    --cuda_device 0
