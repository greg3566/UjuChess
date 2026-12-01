@echo off
set OUT=dist\UjuChess
set AUTO=dist\auto
if not exist build mkdir build
if exist %OUT%\logs move %OUT%\logs build\logs >nul
if exist %AUTO%\logs move %AUTO%\logs build\auto_logs >nul
if exist dist rmdir /S /Q dist
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/main.py
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/server.py
pyinstaller --onefile --noconsole --distpath %OUT% --runtime-hook=apps/hook_log.py apps/client.py
pyinstaller --onedir --noconsole --contents-directory _internal --distpath dist --runtime-hook=apps/hook_log.py apps/auto.py
robocopy ".\config" "%OUT%\config" /E /R:2 /W:1
robocopy ".\docs" "%OUT%\docs" /E /R:2 /W:1
copy /Y LICENSE %OUT%\
robocopy ".\config" "%AUTO%\config" /E /R:2 /W:1
copy /Y LICENSE %AUTO%\
if exist models\best.pt robocopy ".\models" "%AUTO%\models" best.pt /R:2 /W:1
%SystemRoot%\System32\tar.exe -a -cf dist\UjuChess.zip -C dist UjuChess
%SystemRoot%\System32\tar.exe -a -cf dist\auto.zip -C dist auto
if exist build\logs move build\logs %OUT%\logs >nul
if exist build\auto_logs move build\auto_logs %AUTO%\logs >nul
