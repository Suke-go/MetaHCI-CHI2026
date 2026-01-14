Param(
  [Parameter(Mandatory = $false)]
  [string]$Prefix = "TDA",

  [Parameter(Mandatory = $false)]
  [string]$OutDir = "..\\chi-tda",

  [Parameter(Mandatory = $false)]
  [string]$Branch = "split/tda"
)

$ErrorActionPreference = "Stop"

function Write-Err([string]$Message) {
  Write-Host $Message -ForegroundColor Red
}

function Write-Info([string]$Message) {
  Write-Host $Message -ForegroundColor Cyan
}

# Ensure we are inside a git repo
git rev-parse --is-inside-work-tree *> $null

# Require clean working tree for reproducibility
$porcelain = git status --porcelain
if ($porcelain) {
  Write-Err "Working tree is not clean. Please commit or stash changes, then re-run."
  Write-Err "Tip: run 'git status' to see pending changes."
  exit 1
}

Write-Info "Splitting subtree: $Prefix -> branch $Branch"
git subtree split --prefix $Prefix -b $Branch

if (Test-Path $OutDir) {
  Write-Err "OutDir already exists: $OutDir"
  exit 1
}

Write-Info "Cloning subtree branch into: $OutDir"
git clone . $OutDir --branch $Branch

Write-Info "Done."
Write-Host ""
Write-Host "Next steps:"
Write-Host "  cd $OutDir"
Write-Host "  git remote add origin <new-repo-url>"
Write-Host "  git push -u origin $Branch"

