#!/usr/bin/env python3
"""Append a milestone to changelog.jsonl and regenerate EXECUTION_STATUS.md.

Usage: python3 log_milestone.py "文本内容"
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")

def main():
    text = " ".join(sys.argv[1:])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(WORK / "changelog.jsonl", "a") as fh:
        fh.write(json.dumps({"time": now, "text": text}, ensure_ascii=False) + "\n")
    subprocess.run([sys.executable, str(WORK / "gen_doc.py")], check=True)

if __name__ == "__main__":
    main()
