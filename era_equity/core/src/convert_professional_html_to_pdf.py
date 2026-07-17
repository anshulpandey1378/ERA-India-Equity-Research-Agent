#!/usr/bin/env python
"""Print the canonical Professional HTML report to PDF using local Chrome."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time


CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)


def find_chrome() -> str:
    configured = os.getenv("ERA_CHROME_PATH")
    candidates = [configured] if configured else []
    candidates.extend(CHROME_CANDIDATES)
    candidates.extend(filter(None, (shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"))))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("Google Chrome/Chromium was not found. Set ERA_CHROME_PATH to the browser executable.")


def convert_html_to_pdf(html_file: str, output_file: str, chrome_path: str | None = None) -> Path:
    html_path = Path(html_file).expanduser().resolve()
    output_path = Path(output_file).expanduser().resolve()
    if not html_path.is_file():
        raise FileNotFoundError(f"Professional HTML report not found: {html_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    chrome = chrome_path or find_chrome()
    with tempfile.TemporaryDirectory(prefix="era-chrome-") as profile_dir, tempfile.TemporaryFile(mode="w+") as chrome_log:
        command = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-default-apps",
            "--disable-extensions",
            "--disable-sync",
            "--allow-file-access-from-files",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=10000",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={output_path}",
            html_path.as_uri(),
        ]

        process = subprocess.Popen(
            command,
            stdout=chrome_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=(os.name == "posix"),
        )
        deadline = time.monotonic() + 90
        previous_size = -1
        stable_checks = 0
        pdf_complete = False

        try:
            while time.monotonic() < deadline:
                if output_path.exists() and output_path.stat().st_size > 100:
                    current_size = output_path.stat().st_size
                    stable_checks = stable_checks + 1 if current_size == previous_size else 0
                    previous_size = current_size
                    if stable_checks >= 4:
                        with output_path.open("rb") as pdf_file:
                            header = pdf_file.read(5)
                            pdf_file.seek(max(0, current_size - 2048))
                            trailer = pdf_file.read()
                        if header == b"%PDF-" and b"%%EOF" in trailer:
                            pdf_complete = True
                            break
                if process.poll() is not None:
                    break
                time.sleep(0.5)
        finally:
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                    process.wait(timeout=5)
                except Exception:
                    try:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                    except Exception:
                        pass

        if not pdf_complete:
            chrome_log.seek(0)
            detail = chrome_log.read().strip() or "Chrome did not finish writing the PDF before the 90-second limit"
            return_code = process.poll()
            raise RuntimeError(f"Chrome PDF conversion failed (exit code {return_code}): {detail}")

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Chrome completed without creating a valid PDF: {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert the canonical Professional HTML report to PDF")
    parser.add_argument("--html-file", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()
    try:
        result = convert_html_to_pdf(args.html_file, args.output_file)
        print(f"✅ Generated PDF from Professional HTML: {result}")
        return 0
    except Exception as exc:
        print(f"❌ PDF conversion failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
