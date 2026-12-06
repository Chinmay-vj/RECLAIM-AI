"""Launch Qdrant in its own hidden Windows console and send it targeted Ctrl+C."""

import ctypes
from pathlib import Path
import subprocess
import sys
from time import sleep


def launch(executable, runtime):
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    with (runtime / "qdrant.log").open("ab") as log:
        process = subprocess.Popen([executable], cwd=runtime, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, startupinfo=startup,
                                   creationflags=subprocess.CREATE_NEW_CONSOLE)
    print(process.pid, flush=True)


def stop(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.FreeConsole()
    if not kernel.AttachConsole(pid):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetConsoleCtrlHandler(None, True):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.GenerateConsoleCtrlEvent(0, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    sleep(0.5)
    kernel.FreeConsole()


if __name__ == "__main__":
    if sys.argv[1] == "start":
        launch(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "stop":
        stop(int(sys.argv[2]))
    else:
        raise SystemExit("Use start or stop")
