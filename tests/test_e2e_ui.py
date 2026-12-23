from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from zipfile import ZipFile

import pytest
from playwright.sync_api import APIRequestContext, BrowserContext, Error, Page

from e2e_ui import browser_session


@pytest.fixture
def browser_args(tmp_path, monkeypatch):
    new_page = BrowserContext.new_page

    def routed_page(context):
        page = new_page(context)

        def serve(route):
            if route.request.url.endswith("/scripts/app.js"):
                route.fulfill(content_type="application/javascript", body="export const app = {};")
            else:
                route.fulfill(content_type="text/html", body='<button data-testid="queue-button">Run</button>')

        page.route("**/*", serve)
        return page

    monkeypatch.setattr(BrowserContext, "new_page", routed_page)
    monkeypatch.setattr(APIRequestContext, "post", lambda *args, **kwargs: None)
    return Namespace(base_url="http://inspire.test", browser_channel="chrome", headed=False,
                     timeout=5, artifacts=tmp_path)


def test_closed_page_preserves_original_failure_and_trace(browser_args, caplog):
    with pytest.raises(AssertionError, match="workflow failed"):
        with browser_session(browser_args) as ui:
            ui.page.close()
            raise AssertionError("workflow failed")

    assert "screenshot failed" in caplog.text
    with ZipFile(browser_args.artifacts / "trace.zip") as trace:
        assert any(name.endswith(".trace") for name in trace.namelist())


def test_artifact_failure_fails_an_otherwise_successful_run(browser_args, monkeypatch):
    def fail_screenshot(self, **kwargs):
        raise Error("screenshot unavailable")

    monkeypatch.setattr(Page, "screenshot", fail_screenshot)
    with pytest.raises(Error, match="screenshot unavailable"):
        with browser_session(browser_args):
            pass
    with ZipFile(browser_args.artifacts / "trace.zip") as trace:
        assert any(name.endswith(".trace") for name in trace.namelist())


def test_javascript_error_during_artifact_saving_fails_run(browser_args, monkeypatch):
    screenshot = Page.screenshot

    def late_error(page, **kwargs):
        with page.expect_event("pageerror"):
            page.evaluate("() => { setTimeout(() => { throw new Error('late render failure'); }, 0); }")
        return screenshot(page, **kwargs)

    monkeypatch.setattr(Page, "screenshot", late_error)
    with pytest.raises(AssertionError, match="late render failure"):
        with browser_session(browser_args):
            pass
    assert (browser_args.artifacts / "final.png").is_file()
    with ZipFile(browser_args.artifacts / "trace.zip") as trace:
        assert any(name.endswith(".trace") for name in trace.namelist())


class ThePageTheDriverWaitsFor(BaseHTTPRequestHandler):
    def do_GET(self):
        script = self.path.endswith("/scripts/app.js")
        body = b"export const app = {};" if script else b'<button data-testid="queue-button">Run</button>'
        self.send_response(200)
        self.send_header("Content-Type", "application/javascript" if script else "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format, *args):
        pass


def test_the_browser_reaches_the_test_server_and_no_other_host(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ThePageTheDriverWaitsFor)
    Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    args = Namespace(base_url=f"http://127.0.0.1:{port}", browser_channel="chrome", headed=False, timeout=5, artifacts=tmp_path)
    answers = "url => fetch(url, {mode: 'no-cors'}).then(() => true, () => false)"
    try:
        with browser_session(args) as ui:
            assert ui.page.evaluate(answers, f"http://127.0.0.1:{port}/")
            # the same server under another host name: without the rule Chrome reaches it
            assert not ui.page.evaluate(answers, f"http://localhost:{port}/")
    finally:
        server.shutdown()
        server.server_close()
