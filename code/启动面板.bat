@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ============================================
echo  Lattice 面板
echo  仓库根目录: %CD%
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没找到 python，请先安装 Python 3.10-3.12 并加入 PATH
    echo        然后执行: pip install -r requirements.txt
    pause
    exit /b 1
)

echo 正在启动服务，稍后自动打开浏览器...
echo 访问地址: http://127.0.0.1:8780
echo 注意: 这个黑窗口不能关，关掉服务就停了。
echo.

start "" /b cmd /c "timeout /t 5 >nul && start http://127.0.0.1:8780"
python "code\serve_ui.py" 8780

echo.
echo 服务已停止。按任意键关闭。
pause >nul
