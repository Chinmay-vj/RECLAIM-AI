"""Inspect Windows database prerequisites and listening ports without changing the host."""

import contextlib
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import winreg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.rag.common import ROOT, write_json


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"exit_code": None, "output": type(error).__name__}
    data = result.stdout + result.stderr
    output = data.decode("utf-16-le" if b"\x00" in data else "utf-8", errors="replace").strip()
    return {"exit_code": result.returncode, "output": output}


def registry(root, key, value):
    with contextlib.suppress(OSError), winreg.OpenKey(root, key) as handle:
        return winreg.QueryValueEx(handle, value)[0]
    return None


def inspect():
    docker = shutil.which("docker")
    services = command("sc.exe", "query", "type=", "service", "state=", "all", "bufsize=", "262144")
    targeted = [line.strip() for line in services["output"].splitlines()
                if re.search(r"docker|postgres|qdrant|lxss|wsl", line, re.I)]
    paths = [Path(os.environ["ProgramFiles"]) / "Docker/Docker/Docker Desktop.exe",
             Path(os.environ["LOCALAPPDATA"]) / "Programs/DockerDesktop/Docker Desktop.exe"]
    installations = sorted(str(path) for path in paths if path.is_file())
    with contextlib.suppress(OSError):
        installations.extend(str(path) for path in Path(os.environ["ProgramFiles"]).iterdir()
                             if re.match(r"PostgreSQL|Qdrant", path.name, re.I))
    listeners = command("netstat", "-ano", "-p", "tcp")
    ports = {}
    for port in (5432, 6333, 6334):
        matching = [line.strip() for line in listeners["output"].splitlines()
                    if re.search(rf":{port}\s+\S+\s+LISTENING\s+\d+", line)]
        with socket.socket() as probe:
            probe.settimeout(0.5)
            open_ipv4 = probe.connect_ex(("127.0.0.1", port)) == 0
        ports[str(port)] = {"tcp_ipv4_open": open_ipv4, "listeners": matching,
                            "processes": [command("tasklist", "/FI", "PID eq " + line.split()[-1])
                                          for line in matching]}
    import ctypes
    kernel = ctypes.windll.kernel32
    wsl = {flag: command("wsl.exe", flag) for flag in ("--version", "--status", "--list")}
    for result in wsl.values():
        if "Usage:" in result["output"]:
            result["output"] = "WSL launcher returned usage help"
    return {"paths": {str(path): path.exists() for path in (
                Path("E:/RECLAIM-AI"), Path("C:/RECLAIM-AI-Workspace"),
                *(Path(f"C:/RECLAIM-AI-Workspace/{name}/Scripts/python.exe")
                  for name in (".venv", ".venv-rag", ".venv-ocr")))},
            "free_bytes": {drive: shutil.disk_usage(drive).free for drive in ("C:/", "E:/")},
            "commands": {name: shutil.which(name) for name in ("docker", "wsl", "psql", "qdrant", "winget")},
            "docker_version": command(docker, "version") if docker else None,
            "docker_compose": command(docker, "compose", "version") if docker else None,
            "installations": installations, "services": targeted, "service_query_exit": services["exit_code"],
            "ports": ports, "wsl": wsl,
            "windows_build": sys.getwindowsversion().build,
            "windows_edition": registry(winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Windows NT\CurrentVersion", "EditionID"),
            "virtualization_firmware_enabled": bool(kernel.IsProcessorFeaturePresent(21)),
            "second_level_address_translation": bool(kernel.IsProcessorFeaturePresent(20))}


if __name__ == "__main__":
    receipt = inspect()
    write_json(ROOT / "reports/phase_6_1_1/environment_readiness.json", receipt)
    print("Saved database environment inspection", flush=True)
