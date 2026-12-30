"""Take screenshots of the running app with headless Chrome, into docs/screenshots/.

    python scripts/screenshots.py                       # the four tabs
    python scripts/screenshots.py --dark                # the same in the dark theme
    python scripts/screenshots.py --tab results --name results_tall --height 2200
    python scripts/screenshots.py --tab inspect --name inspect_phone --width 420

Chrome runs with its own throw-away profile, so it does not touch your browser session.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
          Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")]


def shot(base: str, url: str, out: Path, width: int, height: int, dark: bool, profile: str) -> None:
    exe = next((p for p in CHROME if p.exists()), None)
    if exe is None:
        raise SystemExit("Chrome or Edge was not found.")
    cmd = [str(exe), "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
           f"--user-data-dir={profile}", f"--window-size={width},{height}", "--virtual-time-budget=9000",
           f"--screenshot={out}"]
    if dark:
        cmd.append("--blink-settings=preferredColorScheme=0")
    subprocess.run(cmd + [base + url], check=False, capture_output=True, timeout=120)
    print(("wrote " if out.exists() else "FAILED ") + str(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8600")
    ap.add_argument("--tab", default="", help="one tab only: inspect, history, results or failures")
    ap.add_argument("--name", default="")
    ap.add_argument("--width", type=int, default=1320)
    ap.add_argument("--height", type=int, default=1700)
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_dark" if args.dark else ""
    with tempfile.TemporaryDirectory(prefix="food-agent-chrome-") as profile:
        if args.tab:
            shot(args.base, f"/#{args.tab}", out / f"{args.name or args.tab}{suffix}.png", args.width,
                 args.height, args.dark, profile)
        else:
            for tab in ("inspect", "history", "results", "failures"):
                shot(args.base, f"/#{tab}", out / f"{tab}{suffix}.png", args.width, args.height, args.dark,
                     profile)


if __name__ == "__main__":
    main()
