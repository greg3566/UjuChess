@echo off
set OUT=dist\UjuChess
if not exist build mkdir build
if exist %OUT%\logs move %OUT%\logs build\logs >nul
if exist dist rmdir /S /Q dist
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/main.py
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/server.py
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/client.py
robocopy ".\config" "%OUT%\config" /E /R:2 /W:1
robocopy ".\docs" "%OUT%\docs" /E /R:2 /W:1
copy /Y LICENSE %OUT%\
%SystemRoot%\System32\tar.exe -a -cf dist\UjuChess.zip -C dist UjuChess
if exist build\logs move build\logs %OUT%\logs >nul
