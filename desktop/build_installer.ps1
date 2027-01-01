$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Existing desktop build collects both embedded logos and all runtime libraries.
& .\build_windows.ps1 -PythonExe ((Get-Command python.exe -ErrorAction Stop).Source)
$python = Join-Path $PSScriptRoot ".venv-build\Scripts\python.exe"
$payload = Join-Path $PSScriptRoot "dist\JRMicroVision"
& $python installer\collect_notices.py (Join-Path $payload "third_party")
if ($LASTEXITCODE -ne 0) { throw "Third-party notice collection failed" }

$iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if ($iscc) { $compiler = $iscc.Source }
else {
    $compiler = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
}
if (-not (Test-Path $compiler)) { throw "Inno Setup 6 compiler not found" }

& $compiler "installer\microvision.iss"
if ($LASTEXITCODE -ne 0) { throw "Installer compilation failed" }
$setup = Join-Path $PSScriptRoot "installer-dist\JR-CORE-MicroVision-0.1.10-beta-Windows-x64-Setup.exe"
if (-not (Test-Path $setup)) { throw "Installer output missing" }

# Install into an isolated temporary directory. No device, PIN or network needed.
$testDir = Join-Path ([System.IO.Path]::GetTempPath()) ("JRMicroVision-test-" + [guid]::NewGuid())
$log = Join-Path $PSScriptRoot "installer-dist\install-test.log"
$testRoot = Join-Path $testDir "test-records"
try {
    $p = Start-Process -FilePath $setup -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", "/DIR=`"$testDir`"", "/LOG=`"$log`"") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Silent installer smoke test failed: $($p.ExitCode)" }
    $installed = Join-Path $testDir "JRMicroVision.exe"
    if (-not (Test-Path $installed)) { throw "Installed executable missing" }
    $p = Start-Process -FilePath $installed -ArgumentList @("--self-test", "--root", "`"$testRoot`"") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Installed application smoke test failed: $($p.ExitCode)" }
    if (-not (Test-Path (Join-Path $testDir "thank_you.txt"))) { throw "Installer thanks missing" }
    if (-not (Test-Path (Join-Path $testDir "third_party\package-versions.txt"))) { throw "Installer dependency notices missing" }
    $uninstall = Join-Path $testDir "unins000.exe"
    $p = Start-Process -FilePath $uninstall -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Uninstall smoke test failed: $($p.ExitCode)" }
    if (Test-Path $installed) { throw "Uninstaller did not remove the installed application" }
} finally {
    if (Test-Path $testDir) { Remove-Item -LiteralPath $testDir -Recurse -Force }
}

$hash = (Get-FileHash -Algorithm SHA256 $setup).Hash.ToLowerInvariant()
$checksum = "$hash  $([System.IO.Path]::GetFileName($setup))"
Set-Content -Path "$setup.sha256" -Value $checksum -Encoding ascii
Write-Host "Installer build and install/uninstall startup test OK: $setup"
