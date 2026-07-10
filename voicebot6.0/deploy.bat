@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================
echo   语音实时识别系统 - 一键部署脚本
echo ============================================
echo.

:: 1. 检查 Python 版本
echo [1/5] 检查 Python 环境...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Python 3.11.4 64-bit
    echo        下载地址：https://www.python.org/downloads/release/python-3114/
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PY_VER=%%v
echo         Python 版本: %PY_VER%

:: 2. 创建虚拟环境
echo.
echo [2/5] 创建虚拟环境...
if not exist ".venv" (
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
    echo         虚拟环境已创建
) else (
    echo         虚拟环境已存在，跳过
)

:: 3. 激活虚拟环境并升级 pip
echo.
echo [3/5] 升级 pip 并安装依赖...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple --quiet

:: 4. 安装项目依赖
echo.
echo [4/5] 安装项目依赖（可能需要几分钟）...
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if %errorlevel% neq 0 (
    echo [错误] 依赖安装失败，尝试使用默认源...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [错误] 依赖安装失败
        pause
        exit /b 1
    )
)
echo         依赖安装完成

:: 5. 创建模型目录
echo.
echo [5/5] 创建模型目录...
if not exist "xiaohua\voicebot\model\funasr" mkdir "xiaohua\voicebot\model\funasr"
if not exist "xiaohua\voicebot\model\kws"    mkdir "xiaohua\voicebot\model\kws"
if not exist "xiaohua\voicebot\model\vosk"   mkdir "xiaohua\voicebot\model\vosk"
if not exist "xiaohua\voicebot\audio"        mkdir "xiaohua\voicebot\audio"
if not exist "xiaohua\voicebot\log"          mkdir "xiaohua\voicebot\log"
echo         目录结构已创建

echo.
echo ============================================
echo   部署完成！
echo ============================================
echo.
echo 启动方式：
echo   call .venv\Scripts\activate.bat
echo   python main.py
echo.
echo 首次运行说明：
echo   1. 点击绿色按钮 "FunASR 流式" 或紫色按钮 "FunASR API"
echo   2. 首次运行会自动从 ModelScope 下载模型（约 200MB，需等待几分钟）
echo   3. 模型下载缓存到 xiaohua\voicebot\model\funasr\
echo   4. 后续运行无需再次下载
echo.
echo 备注：
echo   - 绿色和紫色按钮共享同一服务端，识别效果一致
echo   - 确保麦克风设备正常工作
echo.

pause