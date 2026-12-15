param(
    [Parameter(Mandatory)]
    [string] $OutputDirectory
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
$destination = New-Item -ItemType Directory -Force -Path $OutputDirectory
$build = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "boiler-lab-$([guid]::NewGuid().ToString('N'))")
$package = New-Item -ItemType Directory -Path (Join-Path $build.FullName 'BoilerForecastLab')
$archive = Join-Path $destination.FullName 'BoilerForecastLab-win-x64.zip'
if (Test-Path -LiteralPath $archive) {
    throw "Choose an output directory without $([IO.Path]::GetFileName($archive))."
}

Push-Location -LiteralPath $repository
try {
    dotnet publish desktop/ForecastDesk.csproj --configuration Release --runtime win-x64 --self-contained true `
        --artifacts-path (Join-Path $build.FullName 'dotnet') --output $package.FullName
    if ($LASTEXITCODE -ne 0) { throw 'The Windows app build failed.' }

    # Package the data read by the lab. Historical copies of the article figure and glossary are excluded.
    $files = git ls-files -- python_scripts outputs/chinese_boiler_dataset/final `
        data/chinese_boiler_dataset/data.csv data/chinese_boiler_dataset/data_AutoReg.csv `
        'data/chinese_boiler_dataset/derived/subset_*.csv' data/chinese_boiler_dataset/PROVENANCE.json `
        README.md LICENSE THIRD_PARTY_NOTICES.md requirements-cpu.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not list the tracked project files.' }
    # Sparse development checkouts can omit datasets that still belong in the Windows package.
    $missing = @($files | Where-Object { !(Test-Path -LiteralPath $_ -PathType Leaf) })
    if ($missing.Count -gt 0) {
        $trackedFiles = Join-Path $build.FullName 'tracked-files.zip'
        git archive --format=zip --output=$trackedFiles HEAD -- $missing
        if ($LASTEXITCODE -ne 0) { throw 'Could not recover tracked files from the checkout.' }
        Expand-Archive -LiteralPath $trackedFiles -DestinationPath $package.FullName
    }
    foreach ($file in $files | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }) {
        $target = Join-Path $package.FullName $file
        New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
        Copy-Item -LiteralPath $file -Destination $target
    }

    $env:UV_PYTHON_INSTALL_DIR = Join-Path $build.FullName 'managed-python'
    uv python install 3.12 --no-bin --no-registry
    if ($LASTEXITCODE -ne 0) { throw 'The packaged Python download failed.' }
    $basePython = uv python find --managed-python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Could not find managed Python 3.12.' }

    $runtime = New-Item -ItemType Directory -Path (Join-Path $package.FullName 'runtime')
    Get-ChildItem -LiteralPath (Split-Path -Parent $basePython) -Force |
        Copy-Item -Destination $runtime.FullName -Recurse
    # This copy belongs to the portable app and is no longer managed by uv.
    $managedMarker = Join-Path $runtime.FullName 'Lib/EXTERNALLY-MANAGED'
    if (Test-Path -LiteralPath $managedMarker -PathType Leaf) {
        Remove-Item -LiteralPath $managedMarker
    }
    $python = Join-Path $runtime.FullName 'python.exe'
    & $python -I -m ensurepip
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare pip in bundled Python.' }
    & $python -I -m pip --isolated install --disable-pip-version-check --no-compile --requirement requirements-cpu.txt
    if ($LASTEXITCODE -ne 0) { throw 'The packaged CPU environment could not be installed.' }

    Push-Location -LiteralPath $package.FullName
    try {
        # The catalog and the MLP workbench must run from the exact layout distributed to reviewers.
        & $python -I -c 'import torch, neuralforecast, statsmodels; assert torch.version.cuda is None'
        if ($LASTEXITCODE -ne 0) { throw 'The packaged CPU model imports failed.' }
        & $python -E -s -B -m python_scripts.desktop model-options stage_3_univariate_mlp_3min data | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'The packaged forecasting workbench smoke test failed.' }
    }
    finally { Pop-Location }

    tar.exe -a -cf $archive -C $build.FullName $package.Name
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the portable ZIP.' }
    Write-Output $archive
}
finally { Pop-Location }
