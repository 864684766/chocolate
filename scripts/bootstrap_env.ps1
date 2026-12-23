# Chocolate Windows 环境初始化（必须用 Python 3.13）
# 用法（PowerShell）: Set-ExecutionPolicy -Scope Process Bypass; .\scripts\bootstrap_env.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "==> 检查 Python 3.13" -ForegroundColor Cyan
$Py313 = Get-Command py -ErrorAction SilentlyContinue
if (-not $Py313) {
    Write-Error "未找到 py 启动器。请安装 Python 3.13: https://www.python.org/downloads/"
}
py -3.13 --version

Write-Host "==> 配置 Poetry 使用项目内 .venv" -ForegroundColor Cyan
poetry config virtualenvs.create true --local
poetry config virtualenvs.in-project true --local

Write-Host "==> 移除错误的 3.14 环境（若存在）" -ForegroundColor Cyan
poetry env list
poetry env remove python 2>$null
poetry env remove 3.14 2>$null

Write-Host "==> 绑定 Python 3.13" -ForegroundColor Cyan
poetry env use 3.13
poetry env info

Write-Host "==> 安装依赖（仅 .venv，不污染系统 Python）" -ForegroundColor Cyan
poetry install

Write-Host "==> 完成。激活环境:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "  poetry run uvicorn main:app --port 8001" -ForegroundColor Yellow
