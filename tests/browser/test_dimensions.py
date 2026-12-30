from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[2] / "web"
HOME = "http://127.0.0.1:8080/"


def serve(route):
    url = urlsplit(route.request.url)
    path = (ROOT / (url.path.lstrip("/") or "index.html")).resolve()
    if url.netloc != "127.0.0.1:8080" or ROOT not in path.parents or not path.is_file():
        return route.abort()
    route.fulfill(path=str(path))


def test_analysis_dimensions():
    # Exercise decoding, canvas scaling and export without downloading model weights.
    import json
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        context = browser.new_context(service_workers="block")
        context.route("**/*", serve)
        page = context.new_page()
        page.add_init_script("""window.Worker = class {
            postMessage() {
                this.onmessage({data:{output:[{label:'fixture', score:1}]}});
            }
        }""")
        page.goto(HOME)
        page.locator('[data-task="classify"]').click()
        for width, height, expected in [(1, 4096, [1, 768]), (4096, 1, [768, 1]),
                                        (1600, 900, [768, 432]), (64, 32, [64, 32])]:
            page.evaluate("""async ([w,h]) => {
                const canvas = document.createElement('canvas');
                canvas.width = w;
                canvas.height = h;
                const blob = await new Promise(resolve => canvas.toBlob(resolve));
                const input = document.querySelector('#image');
                const files = new DataTransfer();
                files.items.add(new File([blob], 'test.png', {type:'image/png'}));
                input.files = files.files;
                input.dispatchEvent(new Event('change', {bubbles:true}));
            }""", [width, height])
            page.locator('#run').click()
            expect(page.locator('#run')).to_be_enabled()
            with page.expect_download() as download:
                page.locator('#jsondownload').click()
            assert json.loads(download.value.path().read_text())['size'] == expected
        browser.close()
