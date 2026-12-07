# Sign Reader installer for Windows.
#
# Paste this into PowerShell (no admin needed):
#
#   irm https://raw.githubusercontent.com/The-Sole-King/hand-sign-translator/main/install.ps1 | iex
#
# It downloads the latest release into %LOCALAPPDATA%\Programs\SignReader and
# adds Start Menu and Desktop shortcuts. Run it again to update.
# Your trained signs, combos and faces live in %USERPROFILE%\.sign_reader and
# are never touched.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is very slow with the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$url = 'https://github.com/The-Sole-King/hand-sign-translator/releases/latest/download/SignReader-windows.zip'
$dir = Join-Path $env:LOCALAPPDATA 'Programs\SignReader'
$exe = Join-Path $dir 'SignReader.exe'
$zip = Join-Path $env:TEMP 'SignReader-windows.zip'

Get-Process SignReader -ErrorAction SilentlyContinue | Stop-Process -Force
if ($env:SIGNREADER_ZIP) {
    # Install a local build instead (used by the CI test).
    Copy-Item $env:SIGNREADER_ZIP $zip -Force
} else {
    Write-Host 'Downloading Sign Reader...' -ForegroundColor Cyan
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
}

Write-Host "Installing to $dir"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Expand-Archive -Path $zip -DestinationPath $dir -Force
Remove-Item $zip -Force
Unblock-File -Path $exe  # don't treat it as "downloaded from the internet"

$shell = New-Object -ComObject WScript.Shell
$places = @(
    [Environment]::GetFolderPath('Programs'),        # Start Menu
    [Environment]::GetFolderPath('DesktopDirectory')
)
foreach ($place in $places) {
    $link = $shell.CreateShortcut((Join-Path $place 'Sign Reader.lnk'))
    $link.TargetPath = $exe
    $link.WorkingDirectory = $dir
    $link.IconLocation = "$exe,0"
    $link.Description = 'Read ASL fingerspelling from your webcam'
    $link.Save()
}

Write-Host ''
Write-Host 'Done! Open "Sign Reader" from the Start Menu or your Desktop.' -ForegroundColor Green
Write-Host 'To uninstall, delete the two shortcuts and the folder:' $dir
