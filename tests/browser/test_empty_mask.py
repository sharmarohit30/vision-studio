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


def test_matching_label_requires_visible_pixels():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        context = browser.new_context(service_workers="block")
        context.route("**/*", serve)
        page = context.new_page()
        page.add_init_script("""window.Worker = class {
            postMessage() {
                const mask = {data: new Uint8Array([window.alpha]), width: 1, height: 1, channels: 1};
                this.onmessage({data: {output: [{label: 'person', mask}]}});
            }
        }""")
        page.goto(HOME)
        page.locator('[data-task="segment"]').click()
        page.evaluate("""async () => {
            const canvas = document.createElement('canvas');
            canvas.getContext('2d').fillRect(0, 0, canvas.width, canvas.height);
            const blob = await new Promise(resolve => canvas.toBlob(resolve));
            const input = document.querySelector('#image');
            const files = new DataTransfer();
            files.items.add(new File([blob], 'test.png', {type:'image/png'}));
            input.files = files.files;
            input.dispatchEvent(new Event('change', {bubbles:true}));
        }""")
        for alpha in (0, 255, 0):
            page.evaluate("value => window.alpha = value", alpha)
            page.locator("#run").click()
            if alpha:
                expect(page.locator("#result")).to_be_visible()
                expect(page.locator("#jsondownload")).to_be_visible()
            else:
                expect(page.locator("#status")).to_have_text("No matching foreground detected")
                expect(page.locator("#result")).to_be_hidden()
                expect(page.locator("#jsondownload")).to_be_hidden()
        browser.close()
