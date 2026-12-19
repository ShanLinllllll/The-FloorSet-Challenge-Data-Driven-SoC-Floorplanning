param(
    [switch]$Reports
)

$ErrorActionPreference = 'Stop'
$taskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    throw 'Project environment is missing. See docs/setup.md.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($scriptFile in Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.ps1' -File) {
        $parseTokens = $null
        $parseErrors = $null
        [System.Management.Automation.Language.Parser]::ParseFile(
            $scriptFile.FullName, [ref]$parseTokens, [ref]$parseErrors
        ) | Out-Null
        if ($parseErrors.Count -gt 0) {
            throw "PowerShell syntax error in $($scriptFile.Name): $parseErrors"
        }
    }

    & $taskPython -I -B -m ruff format --check .
    if ($LASTEXITCODE -ne 0) {
        throw 'Python formatting check failed'
    }
    & $taskPython -I -B -m ruff check .
    if ($LASTEXITCODE -ne 0) {
        throw 'Python static checks failed'
    }
    & $taskPython -I -B -X utf8 -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) {
        throw 'Regression tests failed'
    }

    if ($Reports) {
        & $taskPython -I -B -X utf8 scripts/verify_results.py
        if ($LASTEXITCODE -ne 0) {
            throw "Final layout verification failed"
        }
    }
}
finally {
    Pop-Location
}
