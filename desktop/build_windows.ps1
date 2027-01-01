param([switch]$OneFile, [string]$PythonExe = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($PythonExe) { & $PythonExe -m venv .venv-build }
else { py -3 -m venv .venv-build }
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed" }
$python = ".venv-build\Scripts\python.exe"
& $python -m pip install -r requirements.txt "pyinstaller>=6,<7"
if ($LASTEXITCODE -ne 0) { throw "Dependencies failed" }

& $python brand.py --write-icon ".venv-build\microvision.ico"
if ($LASTEXITCODE -ne 0) { throw "Icon generation failed" }

# Default onedir avoids repeated extraction of Qt/FFmpeg on every startup.
$mode = if ($OneFile) { "--onefile" } else { "--onedir" }
& $python -m PyInstaller --noconfirm --clean --windowed $mode --name JRMicroVision --icon ".venv-build\microvision.ico" --paths ..\edge --exclude-module PySide2 --exclude-module PyQt5 --collect-all imageio_ffmpeg --hidden-import PIL.Image --hidden-import PIL.WebPImagePlugin app.py
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
$exe = if ($OneFile) { "dist\JRMicroVision.exe" } else { "dist\JRMicroVision\JRMicroVision.exe" }
$process = Start-Process -FilePath $exe -ArgumentList "--self-test" -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "Packaged startup smoke test failed" }
Write-Host "Built $exe"
Write-Host "In onedir mode distribute the whole JRMicroVision folder, not just its executable."
