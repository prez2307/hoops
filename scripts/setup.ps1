# Sets up Film Room on Windows for the current user. Nothing needs administrator rights.
# It can be run again: what is there already is kept.
#
#     powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

foreach ($folder in @((Join-Path $env:USERPROFILE ".codex"), $env:CODEX_HOME)) {
    if ($folder -and (Test-Path (Join-Path $folder ".env"))) {
        Write-Host "Stopped: $folder\.env exists. Codex reads that file each time it starts, so a"
        Write-Host "paid API key in it would be used instead of the ChatGPT plan. Move or delete the"
        Write-Host "file, then run this again."
        exit 1
    }
}

# Windows PowerShell does not stop by itself when a program fails.
function Invoke-Checked {
    $program, $rest = $args
    & $program @rest
    if ($LASTEXITCODE -ne 0) { throw "$args failed with code $LASTEXITCODE" }
}

function Install-Program($command, $package) {
    if (Get-Command $command -ErrorAction SilentlyContinue) { return }
    Invoke-Checked winget install --id $package --exact --source winget --scope user `
        --accept-package-agreements --accept-source-agreements
    # winget adds the program to the saved PATH, not to the one of this window.
    $env:Path = $env:Path + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "$command was installed but is not found yet. Open a new window and run this again."
    }
}

Install-Program uv astral-sh.uv
Install-Program ffmpeg Gyan.FFmpeg
Install-Program codex OpenAI.Codex
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    # Node's own installer needs an administrator. Node only builds the web pages.
    Install-Program fnm Schniz.fnm
    fnm env --shell powershell | Out-String | Invoke-Expression
    Invoke-Checked fnm use --install-if-missing lts-latest
}

Invoke-Checked uv sync
Invoke-Checked uv run python tools/fetch_models.py
$models = @("people.onnx", "details.onnx", "pose.onnx") | ForEach-Object { "models\$_" }
if ((Test-Path $models) -contains $false) {
    Invoke-Checked uv run --extra export python tools/export_onnx.py
}
Invoke-Checked npm --prefix web ci
Invoke-Checked npm --prefix web run build

Write-Host ""
Write-Host "Done. Two things are left:"
Write-Host "  1. Sign in with ChatGPT, once:  codex login"
Write-Host "  2. Start the app:               uv run python -m film serve"
