<#
.SYNOPSIS
Zero-leak auto-deploy script for the Static WASM HuggingFace Space:
https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$SpaceUrl = "https://huggingface.co/spaces/anish595/indic-fin-edge-v2-demo"
$StaticDir = Join-Path (Split-Path -Parent $PSScriptRoot) "hf_space_static"
$DeployDir = Join-Path $env:TEMP "hf_space_deploy"
$RequiredFiles = @("README.md", "index.html", "style.css", "app.js")

function Get-HfTokenSilent {
    $tok = $env:HF_TOKEN
    if (-not $tok) {
        $tok = [Environment]::GetEnvironmentVariable("HF_TOKEN", "User")
    }
    if (-not $tok) {
        $tok = [Environment]::GetEnvironmentVariable("HF_TOKEN", "Machine")
    }
    if (-not $tok) {
        $cachePath = Join-Path $HOME ".cache\huggingface\token"
        if (Test-Path $cachePath) {
            $tok = (Get-Content $cachePath -Raw -Encoding UTF8).Trim()
        }
    }
    if ($tok) {
        return $tok.Trim()
    }
    return $null
}

function Invoke-GitScrubbed {
    param(
        [string[]]$GitArgs,
        [string]$SecretToScrub
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = & git @GitArgs 2>&1
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    $lines = @()
    foreach ($line in $output) {
        $text = [string]$line
        if ($SecretToScrub) {
            $text = $text.Replace($SecretToScrub, "[REDACTED]")
        }
        $text = [regex]::Replace($text, "hf_[A-Za-z0-9]{10,}", "[REDACTED_HF_TOKEN]")
        $text = [regex]::Replace($text, "Basic\s+[A-Za-z0-9+/=]+", "Basic [REDACTED]")
        $lines += $text
    }
    if ($lines.Count -gt 0) {
        $lines | ForEach-Object { Write-Output $_ }
    }
    return $exitCode
}

$token = Get-HfTokenSilent
if (-not $token) {
    Write-Error "HF_TOKEN is missing from Process/User/Machine env and ~/.cache/huggingface/token. Set `$env:HF_TOKEN and re-run this script."
    exit 1
}

foreach ($f in $RequiredFiles) {
    $src = Join-Path $StaticDir $f
    if (-not (Test-Path $src)) {
        Write-Error "Missing required static Space file: $src"
        exit 1
    }
}

try {
    if (Test-Path $DeployDir) {
        Remove-Item -Path $DeployDir -Recurse -Force
    }

    Write-Output "Cloning $SpaceUrl into temp deploy directory..."
    $rc = Invoke-GitScrubbed -GitArgs @("clone", $SpaceUrl, $DeployDir) -SecretToScrub $token
    if ($rc -ne 0) {
        throw "git clone failed with exit code $rc"
    }

    Push-Location $DeployDir
    try {
        # Remove any stale non-.git files in the Space root
        Get-ChildItem -Force | Where-Object { $_.Name -ne ".git" } | ForEach-Object {
            Remove-Item -Path $_.FullName -Recurse -Force
        }

        # Copy the exact 4 verified static files
        foreach ($f in $RequiredFiles) {
            Copy-Item -Path (Join-Path $StaticDir $f) -Destination (Join-Path $DeployDir $f) -Force
        }

        $null = Invoke-GitScrubbed -GitArgs @("config", "user.name", "Anish Kumar Pandey") -SecretToScrub $token
        $null = Invoke-GitScrubbed -GitArgs @("config", "user.email", "137649887+anishpandey595@users.noreply.github.com") -SecretToScrub $token
        $null = Invoke-GitScrubbed -GitArgs @("add", "-A") -SecretToScrub $token

        $status = & git status --porcelain
        if (-not $status) {
            Write-Output "HF Space is already up to date (0 changes)."
        } else {
            $rc = Invoke-GitScrubbed -GitArgs @("commit", "-m", "chore(space): deploy verified static WASM build") -SecretToScrub $token
            if ($rc -ne 0) {
                throw "git commit failed with exit code $rc"
            }

            $b64 = [Convert]::ToBase64String([System.Text.Encoding]::ASCII.GetBytes("hf_user:$token"))
            $rc = Invoke-GitScrubbed -GitArgs @("-c", "http.extraHeader=Authorization: Basic $b64", "push", "origin", "main") -SecretToScrub $token
            if ($rc -ne 0) {
                throw "git push to HuggingFace Space failed with exit code $rc (check write permission on HF_TOKEN)"
            }
            Write-Output "Successfully pushed 4 verified static files to $SpaceUrl."
        }
    } finally {
        Pop-Location
    }

    # Live HTTP 200 verification
    $spaceResp = Invoke-WebRequest -Uri $SpaceUrl -UseBasicParsing -TimeoutSec 30
    if ($spaceResp.StatusCode -ne 200) {
        throw "Live Space URL returned HTTP $($spaceResp.StatusCode)"
    }
    $appJsResp = Invoke-WebRequest -Uri "$SpaceUrl/raw/main/app.js" -UseBasicParsing -TimeoutSec 30
    if ($appJsResp.StatusCode -ne 200 -or $appJsResp.Content -notmatch "getConfidenceTier") {
        throw "Deployed app.js verification failed (HTTP $($appJsResp.StatusCode))"
    }
    Write-Output "LIVE VERIFIED: Space HTTP $($spaceResp.StatusCode) and getConfidenceTier present in deployed app.js."
} finally {
    if (Test-Path $DeployDir) {
        Remove-Item -Path $DeployDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
