"""Exercise the real static app in Chromium locally or on a public deployment."""

import argparse
import csv
import io
import math
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def serve(url):
    if url:
        yield url
        return
    handler = partial(QuietHandler, directory=str(Path("docs").resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}/"
        finally:
            httpd.shutdown()
            thread.join()


def exercise(browser, url, preview=None, offline=False):
    page = browser.new_page(viewport={"width": 1440, "height": 940})
    if offline:
        page.context.set_offline(True)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def request(req):
        if req.method != "GET" or urlsplit(req.url).netloc != urlsplit(url).netloc:
            errors.append(f"Unexpected request {req.method} {req.url}")

    def response(res):
        if res.status >= 400:
            errors.append(f"HTTP {res.status}: {res.url}")

    page.on("request", request)
    page.on("response", response)
    page.goto(url)
    find = page.locator
    expect(find("#lab")).to_have_attribute("aria-busy", "false", timeout=25_000)
    page.evaluate("document.fonts.ready")
    expect(find("#error")).to_have_text("0.455")
    expect(find("#active")).to_have_text("16")
    expect(find("#week option")).to_have_count(417)
    expect(find("#layout")).to_have_value("integrated")
    if preview:
        page.mouse.move(0, 0)
        page.screenshot(path=preview, full_page=True, animations="disabled")

    field = find("#field")
    rect = field.bounding_box()
    # The initial site's location is 0°N 120°W.
    page.mouse.click(
        rect["x"] + rect["width"] * 125 / 170, rect["y"] + rect["height"] * 0.5
    )
    expect(find("#active")).to_have_text("15")
    expect(find("#hint")).to_contain_text("120°W")
    page.mouse.click(
        rect["x"] + rect["width"] * 125 / 170, rect["y"] + rect["height"] * 0.5
    )
    expect(find("#active")).to_have_text("16")
    expect(find("#error")).to_have_text("0.455")
    find("#clear").click()
    expect(find("#active")).to_have_text("0")
    expect(find("#error")).to_have_text("0.952")
    find("#recommend").click()
    expect(find("#active")).to_have_text("1", timeout=10_000)
    expect(find("#hint")).to_contain_text("108°W")
    find("#undo").click()
    expect(find("#active")).to_have_text("0")
    find("#reset").click()
    find("#recommend").click()
    expect(find("#active")).to_have_text("17", timeout=10_000)
    expect(find("#hint")).to_contain_text("116°W")
    print("Verified station placement, removal, undo and two recommendations.")

    find("#station-list").click()
    expect(find("[data-remove]")).to_have_count(17)
    find("[data-remove]").first.click()
    expect(find("[data-remove]")).to_have_count(16)
    find("#available").select_option("341")
    find("#manual button").click()
    expect(find("[data-remove]")).to_have_count(17)
    page.keyboard.press("Escape")
    for key in (
        "even_16",
        "random",
        "farthest",
        "uncertainty",
        "refined",
        "resilient",
        "monthly",
        "integrated",
    ):
        find("#layout").select_option(key)
        expect(find("#active")).to_have_text("16")
    find("#week").select_option("43")
    expect(find("#error")).to_have_text("0.468")
    find("#next").click()
    expect(find("#week")).to_have_value("44")
    find("#prev").click()
    expect(find("#week")).to_have_value("43")
    find("#play").click()
    page.wait_for_function("document.querySelector('#week').value !== '43'")
    find("#play").click()
    expect(find("#play")).to_have_attribute("aria-label", "Play weeks")
    find("#scrub").focus()
    page.keyboard.press("End")
    expect(find("#week")).to_have_value("416")
    find("#next").click()
    expect(find("#week")).to_have_value("0")
    print(
        "Verified all eight layouts, accessible station editor, timeline and playback."
    )

    hashes = set()
    for key in ("estimate", "reference", "sd", "difference", "compare"):
        find(f'[data-mode="{key}"]').click()
        expect(find(f'[data-mode="{key}"]')).to_have_attribute("aria-pressed", "true")
        hashes.add(field.evaluate("canvas => canvas.toDataURL().length"))
    assert len(hashes) == 5
    find("#splitter").focus()
    page.keyboard.press("End")
    expect(find("#splitter")).to_have_attribute("aria-valuenow", "100")
    page.keyboard.press("Home")
    expect(find("#splitter")).to_have_attribute("aria-valuenow", "0")
    find("#markers").click()
    expect(find("#markers")).to_have_attribute("aria-pressed", "false")
    find("#reset").click()
    with page.expect_download() as action:
        find("#csv").click()
    rows = list(csv.DictReader(io.StringIO(action.value.path().read_text())))
    assert len(rows) == 2611 and sum(bool(r["reading_c"]) for r in rows) == 16
    assert sum(float(r["evaluation_weight"]) > 0 for r in rows) == 1971
    rms = math.sqrt(
        sum(
            float(r["evaluation_weight"]) * float(r["absolute_error_c"]) ** 2
            for r in rows
        )
    )
    assert abs(rms - float(find("#error").inner_text())) < 0.00051
    print("Verified five map views, split controls and the downloadable score.")

    find("#guide").click()
    find("#to-results").click()
    expect(find("#finding")).to_contain_text("10.3%")
    for n in (4, 8, 16, 32, 48):
        find(f'[data-n="{n}"]').click()
        expect(find("#finding")).to_contain_text(f"With {n} buoys")
    page.keyboard.press("Escape")
    for width, height in [
        (1280, 800),
        (1024, 768),
        (768, 1024),
        (390, 844),
        (320, 700),
    ]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
    find("#results").click()
    assert find("#benchmark").evaluate("d=>d.scrollWidth<=d.clientWidth+1")
    page.keyboard.press("Escape")
    find("#station-list").click()
    assert find("#stations").evaluate("d=>d.scrollWidth<=d.clientWidth+1")
    page.keyboard.press("Escape")
    print("Verified dialogs and layouts down to 320 pixels.")

    page.goto(url.split("#")[0] + "#w=2015-11-01&s=341%2C327&mode=sd&pins=0")
    page.reload()
    expect(find("#week")).to_have_value("43", timeout=15_000)
    expect(find("#active")).to_have_text("2")
    expect(find('[data-mode="sd"]')).to_have_attribute("aria-pressed", "true")
    expect(find("#markers")).to_have_attribute("aria-pressed", "false")
    find("#reset").click()
    expect(find("#active")).to_have_text("16")
    page.close()
    assert not errors, errors
    print("Verified saved layout and no cross-origin requests.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel", help="Use chrome for an installed Google Chrome")
    cli.add_argument("--url", help="Defaults to a temporary local server")
    cli.add_argument("--preview", type=Path)
    cli.add_argument(
        "--offline",
        action="store_true",
        help="Test a bundled file with networking disabled",
    )
    args = cli.parse_args()
    with serve(args.url) as url, sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True)
        try:
            exercise(browser, url, args.preview, args.offline)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
