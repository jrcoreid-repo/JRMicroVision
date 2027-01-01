$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
py -3 -m venv .venv-build
$python = ".venv-build\Scripts\python.exe"
& $python -m pip install "pyinstaller>=6,<7" "pywebview>=5,<7" "Pillow>=11,<14" "imageio-ffmpeg>=0.6,<0.7"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
& $python -m PyInstaller --noconfirm --clean --onefile --windowed --name JRMicroVision --add-data "viewer.html;." --add-data "recorder_panel.html;." --collect-all webview --collect-all imageio_ffmpeg --collect-all PIL desktop_app.py
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
$process = Start-Process -FilePath "dist\JRMicroVision.exe" -ArgumentList "--self-test" -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "Bundle self-test failed" }
Write-Host "Built dist\JRMicroVision.exe (requires Windows WebView2 Runtime)"
