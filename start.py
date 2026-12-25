"""One-click launcher: installs what is missing, builds the dashboard if needed, starts the server and opens it.

Double-click start.bat (Windows) or start.command (Mac), or run: python start.py
"""
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "http://localhost:8000/"
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
HAS_PACKAGES = "import sys; from importlib.util import find_spec; sys.exit(not all(map(find_spec, ['tensorflow', 'pandas', 'sklearn', 'regex', 'logparser'])))"


def run(command, problem, **options):
    if subprocess.run([str(part) for part in command], **options).returncode != 0:
        sys.exit(f"\n{problem}")


def page():
    """The text served at URL, or None when nothing is listening there."""
    try:
        with urllib.request.urlopen(URL.replace("localhost", "127.0.0.1"), timeout=5) as response:
            return response.read().decode(errors="ignore")
    except urllib.error.HTTPError:
        return ""  # something answered, just not with a page
    except OSError:
        return None


def node_ok(version):
    """True for Node 20.9 or newer, given text like 'v20.9.0'."""
    match = re.match(r"v(\d+)\.(\d+)", version)
    return bool(match) and (int(match[1]), int(match[2])) >= (20, 9)


def needs_build(dashboard):
    """True when the dashboard was never built, or a source file changed since (for example after git pull)."""
    built = dashboard / "out" / "index.html"
    if not built.exists():
        return True
    for folder, subfolders, files in os.walk(dashboard):
        subfolders[:] = [name for name in subfolders if name not in ("node_modules", ".next", "out")]
        for name in files:
            if name != "next-env.d.ts" and not name.endswith(".tsbuildinfo") and (Path(folder) / name).stat().st_mtime > built.stat().st_mtime:
                return True
    return False


def main():
    running = page()
    if running is not None:
        if "LogInsight" not in running:
            sys.exit("Port 8000 is already used by another program. Close it, then try again.")
        print("LogInsight is already running. Opening it.")
        webbrowser.open(URL)
        return

    dashboard = ROOT / "dashboard"
    build = needs_build(dashboard)
    node, npm = shutil.which("node"), shutil.which("npm")
    if build and not (node and npm and node_ok(subprocess.run([node, "--version"], capture_output=True, text=True).stdout)):
        sys.exit("Node.js 20.9 or newer is needed. Install it from https://nodejs.org, then try again.")

    if not PYTHON.exists():
        print("First run: setting up. This can take several minutes.", flush=True)
        run([sys.executable, "-m", "venv", ROOT / ".venv"], "Could not create the .venv folder.")
    if subprocess.run([str(PYTHON), "-c", HAS_PACKAGES]).returncode != 0:
        print("Installing Python packages...", flush=True)
        pip = [PYTHON, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
        problem = f"Could not install the Python packages. You have Python {sys.version.split()[0]}; LogInsight is tested on 3.13."
        run(pip + ["tensorflow", "pandas", "scikit-learn", "regex"], problem)
        run(pip + ["--no-deps", "logparser3"], problem)  # it pins an old regex that does not build on newer Pythons

    if build:
        print("Building the dashboard...", flush=True)
        run([npm, "ci"], "Could not install the dashboard's packages.", cwd=dashboard)
        run([npm, "run", "build"], "Could not build the dashboard.", cwd=dashboard)

    print("Starting LogInsight. Keep this window open; press Ctrl+C to stop.", flush=True)
    server = subprocess.Popen([str(PYTHON), str(ROOT / "backend" / "server.py")], cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
    try:
        while page() is None:
            if server.poll() is not None:
                sys.exit("LogInsight stopped before it was ready. The error is above.")
            time.sleep(0.5)
        webbrowser.open(URL)
        server.wait()
    except KeyboardInterrupt:
        print("Stopping LogInsight.")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
