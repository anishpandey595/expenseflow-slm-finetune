<#
.SYNOPSIS
Zero-Ban 1-Click LinkedIn Launch Assist for IndicFin-Edge.

.DESCRIPTION
Copies assets/linkedin/linkedin_post.txt to the Windows Clipboard, opens
assets/linkedin/ in Windows Explorer, opens the LinkedIn post composer in
the user's default logged-in browser, and prints the 3-step checklist.
Never automates LinkedIn login or form submission.
#>

[CmdletBinding()]
param(
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$V2Root = Split-Path -Parent $PSScriptRoot
$LinkedInDir = Join-Path $V2Root "assets\linkedin"
$PostPath = Join-Path $LinkedInDir "linkedin_post.txt"
$CommentPath = Join-Path $LinkedInDir "first_comment.txt"
$CarouselPdfPath = Join-Path $LinkedInDir "IndicFin_Edge_LinkedIn_Carousel.pdf"
$ComposerUrl = "https://www.linkedin.com/feed/?shareActive=true"

foreach ($required in @($PostPath, $CommentPath, $CarouselPdfPath)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required LinkedIn launch asset missing: $required. Run generate_linkedin_pack.py first."
    }
}

$PostContent = Get-Content -LiteralPath $PostPath -Raw -Encoding UTF8
Set-Clipboard -Value $PostContent

if (-not $DryRun) {
    Start-Process -FilePath "explorer.exe" -ArgumentList $LinkedInDir
    Start-Process -FilePath $ComposerUrl
}

Write-Host ""
Write-Host "=== Zero-Ban LinkedIn Launch Assist Ready ===" -ForegroundColor Cyan
Write-Host "Copied linkedin_post.txt to Windows Clipboard." -ForegroundColor Green
Write-Host "Opened folder: $LinkedInDir" -ForegroundColor Green
Write-Host "Opened browser: $ComposerUrl" -ForegroundColor Green
Write-Host ""
Write-Host "10-Second 3-Step Checklist:" -ForegroundColor Yellow
Write-Host "  1. Press Ctrl+V in the LinkedIn Post Composer to paste the post."
Write-Host "  2. Click the Document icon and upload: IndicFin_Edge_LinkedIn_Carousel.pdf"
Write-Host "  3. Click Post, then paste first_comment.txt as Comment 1."
Write-Host ""
