#!/bin/bash
cd "$(dirname "$0")" || exit 1
command -v python3 >/dev/null || { echo "Python 3 is needed. Install it from https://www.python.org/downloads/ then try again."; exit 1; }
python3 start.py
