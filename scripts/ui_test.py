"""Drive the page in a real browser: attach photos, click Inspect, wait for the verdict.

Start the app first (python server.py), then:

    python scripts/ui_test.py

It runs headless Chrome with a throw-away profile and talks to it over the DevTools protocol,
so nothing needs installing. It uploads a real label photo and a real food photo through the
page's own file inputs, checks the verdict that appears, opens the saved inspection from the
History tab, and fails if the page logged any JavaScript error. Screenshots of each stage go to
docs/screenshots/.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from datetime import date
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from food_agent.samples import expected_on, test_cases  # noqa: E402

CHROME = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
          Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")]
SHOTS = ROOT / "docs" / "screenshots"


class Page:
    def __init__(self, ws):
        self.ws, self.n, self.errors = ws, 0, []

    async def call(self, method: str, **params):
        self.n += 1
        mine = self.n
        await self.ws.send(json.dumps({"id": mine, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("method") == "Runtime.exceptionThrown":
                self.errors.append(msg["params"]["exceptionDetails"].get("text", "") + " " + str(
                    msg["params"]["exceptionDetails"].get("exception", {}).get("description", ""))[:300])
            elif msg.get("method") == "Log.entryAdded" and msg["params"]["entry"]["level"] == "error":
                self.errors.append(msg["params"]["entry"]["text"][:300])
            if msg.get("id") == mine:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def js(self, expression: str):
        r = await self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")

    async def wait_for(self, expression: str, timeout: float, what: str):
        t0 = time.time()
        while time.time() - t0 < timeout:
            value = await self.js(expression)
            if value:
                return value
            await asyncio.sleep(0.5)
        raise TimeoutError(f"timed out waiting for {what}")

    async def set_file(self, selector: str, path: str):
        doc = await self.call("DOM.getDocument")
        node = await self.call("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector=selector)
        await self.call("DOM.setFileInputFiles", nodeId=node["nodeId"], files=[path])

    async def shot(self, name: str):
        size = await self.js("JSON.stringify([document.documentElement.scrollWidth, "
                             "document.documentElement.scrollHeight])")
        w, h = json.loads(size)
        r = await self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                            clip={"x": 0, "y": 0, "width": w, "height": min(h, 5000), "scale": 1})
        SHOTS.mkdir(parents=True, exist_ok=True)
        (SHOTS / f"{name}.png").write_bytes(base64.b64decode(r["data"]))
        print(f"  screenshot docs/screenshots/{name}.png")


async def run(base: str, port: int) -> int:
    case = next(c for c in test_cases() if c["title"] == "Expired, mouldy apple")
    request = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(request, timeout=10) as resp:
        target = json.loads(resp.read())
    async with websockets.connect(target["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
        page = Page(ws)
        for domain in ("Page", "Runtime", "DOM", "Log"):
            await page.call(f"{domain}.enable")
        await page.call("Page.navigate", url=f"{base}/#inspect")
        await page.wait_for("document.querySelectorAll('.sample').length > 0", 20, "the sample cards")
        await page.wait_for("document.querySelector('#status').classList.contains('ready')", 600,
                            "the models to be ready")
        checks = []

        def check(name: str, ok: bool, detail: str = ""):
            checks.append(ok)
            print(f"  {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

        check("Inspect is disabled before a photo is chosen", await page.js("document.querySelector('#go').disabled"))

        # ---- upload through the page's own file inputs -----------------------------------
        await page.set_file("#drop-label input", case["label_path"])
        await page.set_file("#drop-food input", case["food_path"])
        today = date.today()
        expected = expected_on(case, today)
        check("the page has no box for another compare date", await page.js("!document.querySelector('#compare')"))
        check("the page says it checks against today",
              await page.js("document.querySelector('#today').textContent") == today.isoformat(), today.isoformat())
        check("both photos show a preview",
              await page.js("document.querySelectorAll('.drop.has img:not([hidden])').length === 2"))
        check("Inspect is enabled", await page.js("!document.querySelector('#go').disabled"))
        await page.shot("ui_1_photos_chosen")

        await page.js("document.querySelector('#go').click()")
        await page.wait_for("!document.querySelector('#progress').hidden", 15, "the progress steps")
        await asyncio.sleep(4)
        await page.shot("ui_2_inspecting")
        verdict = await page.wait_for(
            "(() => { const s = document.querySelector('#report:not([hidden]) .stamp'); "
            "const e = document.querySelector('#report:not([hidden]) .err'); "
            "return s ? s.textContent : e ? 'ERROR: ' + e.textContent : ''; })()", 400, "the verdict")
        check("a verdict appeared", not verdict.startswith("ERROR"), verdict)
        check("the verdict is the expected one against today", verdict == expected,
              f"got {verdict!r}, expected {expected!r} (label {case['label_answer']}, today {today})")
        check("the report says it compared with today",
              await page.js("[...document.querySelectorAll('#report .fact')].some(f => "
                            f"f.textContent.includes('day of the check') && f.textContent.includes('{today.isoformat()}'))"))
        check("no test-run banner on a normal inspection", await page.js("!document.querySelector('#report .test-banner')"))
        check("the reasons are listed", await page.js("document.querySelectorAll('#report .why li').length >= 2"))
        check("two marked-up photos are shown",
              await page.js("[...document.querySelectorAll('#report .shot img')].filter(i => i.naturalWidth > 0).length === 2"))
        check("the agent's steps are listed",
              await page.js("document.querySelectorAll('#report .trace li').length >= 2"))
        check("the limits line is shown",
              await page.js("document.querySelector('#report').textContent.includes('does not say the food is safe')"))
        await page.js("document.querySelector('#report details').open = true")
        await page.shot("ui_3_result")

        # ---- the saved copy, from the History tab -------------------------------------------
        link = await page.js("(document.querySelector('#report a[href^=\"#history/\"]') || {}).hash || ''")
        check("the result links to its saved copy", link.startswith("#history/"), link)
        await page.js("location.hash = 'history'")
        cards = await page.wait_for("document.querySelectorAll('#history .hcard').length", 20, "the history cards")
        check("History lists saved inspections", cards >= 1, f"{cards} cards")
        await page.js(f"location.hash = '{link[1:]}'")
        await page.wait_for("!document.querySelector('#history-detail').hidden && "
                            "!!document.querySelector('#history-detail .stamp')", 20, "the saved report")
        check("the saved report shows the same verdict",
              await page.js("document.querySelector('#history-detail .stamp').textContent") == verdict)
        on_disk = ROOT / "results" / "inspections" / link.split("/")[1] / "report.json"
        check("its report.json is on disk", on_disk.exists(), str(on_disk.relative_to(ROOT)))

        # ---- the other tabs render ------------------------------------------------------------
        await page.js("location.hash = 'results'")
        blocks = await page.wait_for("document.querySelectorAll('#results .block').length", 20, "the results")
        check("Measured results shows its blocks", blocks >= 2, f"{blocks} blocks")
        await page.js("location.hash = 'failures'")
        await page.wait_for("document.querySelectorAll('#failures .block').length", 20, "the failure cases")
        check("Failure cases renders", True)
        await asyncio.sleep(1)
        check("no JavaScript errors were logged", not page.errors, "; ".join(page.errors[:3]))
        print(f"\n{sum(checks)}/{len(checks)} checks passed")
        return 0 if all(checks) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8600")
    ap.add_argument("--port", type=int, default=9333, help="DevTools port for the headless browser")
    args = ap.parse_args()
    exe = next((p for p in CHROME if p.exists()), None)
    if exe is None:
        raise SystemExit("Chrome or Edge was not found.")
    with tempfile.TemporaryDirectory(prefix="food-agent-chrome-") as profile:
        proc = subprocess.Popen([str(exe), "--headless=new", "--disable-gpu", "--no-first-run",
                                 f"--user-data-dir={profile}", f"--remote-debugging-port={args.port}",
                                 "--remote-allow-origins=*", "--window-size=1320,1000", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(40):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{args.port}/json/version", timeout=2).read()
                    break
                except OSError:
                    time.sleep(0.5)
            code = asyncio.run(run(args.base, args.port))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    sys.exit(code)


if __name__ == "__main__":
    main()
