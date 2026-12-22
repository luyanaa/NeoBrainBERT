#!/usr/bin/env python3
"""Watch batch_results.jsonl; on every new result, append changelog + regenerate doc."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
SEEN = WORK / ".doc_watch_seen"


def main():
    seen = int(SEEN.read_text()) if SEEN.exists() else 0
    while True:
        f = WORK / "batch_results.jsonl"
        lines = f.read_text().splitlines() if f.exists() else []
        if len(lines) > seen:
            for line in lines[seen:]:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                ds = e.get("ds")
                if e.get("status") == "ok":
                    text = (f"{ds} 完成：{e.get('recordings')} 记录 / {e.get('windows'):,} 窗 / "
                            f"语料 {e.get('corpus_gb', 0):.2f}GB（原始 {e.get('raw_gb', 0):.2f}GB）；"
                            f"排除导联：{', '.join(e.get('excluded_channels', [])) or '无'}；原文件已删除。")
                else:
                    text = f"{ds} 异常：{e.get('status')}（镜像保留，批处理已停止待介入）。"
                with open(WORK / "changelog.jsonl", "a") as fh:
                    fh.write(json.dumps({"time": now, "text": text}, ensure_ascii=False) + "\n")
            seen = len(lines)
            SEEN.write_text(str(seen))
            subprocess.run([sys.executable, str(WORK / "gen_doc.py")],
                           stdout=subprocess.DEVNULL, check=False)
        time.sleep(20)


if __name__ == "__main__":
    main()
