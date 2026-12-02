from collections import namedtuple
from uuid import uuid4

import pytest

from e2e_ui import ui as ui

BRIDGE = "CacheBridge //Inspire"
Run = namedtuple("Run", ["preview_width", "node_before_ran"])


@pytest.fixture
def key_removed_so_the_catalog_suite_finds_the_backend_cache_as_at_server_start(ui):
    browser, _ = ui
    key = f"e2e cache bridge {uuid4()}"
    yield key
    browser.page.request.get(f"{browser.base_url}/inspire/cache/remove", params={"key": key})


def test_cache_bridge_keeps_its_data_until_its_trigger_is_flipped(ui, key_removed_so_the_catalog_suite_finds_the_backend_cache_as_at_server_start):
    browser, _ = ui
    page = browser.page
    key = key_removed_so_the_catalog_suite_finds_the_backend_cache_as_at_server_start
    browser.new_workflow()
    before = browser.add_node("Empty Image", "EmptyImage", 350, 250)
    browser.add_node("Cache Bridge (Inspire)", BRIDGE, 700, 250)
    preview = browser.add_node("Preview Image", "PreviewImage", 1050, 250)
    data = browser.app.evaluate("(app, type) => app.graph._nodes.find(n => n.type === type).inputs.findIndex(i => i.name === 'data')", BRIDGE)
    browser.connect("EmptyImage", BRIDGE, data)
    browser.connect(BRIDGE, "PreviewImage")
    browser.set_number(BRIDGE, "key", key)
    browser.set_number(BRIDGE, "tag", "image")
    browser.set_number("EmptyImage", "width", 64)
    page.evaluate("""async () => {
        const {api} = await import('/scripts/api.js');
        api.addEventListener('executing', ({detail}) => window.cacheBridgeRan.push(detail));
    }""")

    def run():
        page.evaluate("() => { window.cacheBridgeRan = []; }")
        shown = browser.images(browser.run())[preview][0]
        return Run(preview_width=shown.width, node_before_ran=before in page.evaluate("window.cacheBridgeRan"))

    def flip(value):
        page.mouse.click(*browser.point(BRIDGE, widget="trigger"))
        page.wait_for_function("({app, type, value}) => app.graph._nodes.find(n => n.type === type).widgets.find(w => w.name === 'trigger').value === value",
                               arg={"app": browser.app, "type": BRIDGE, "value": value})

    assert run() == Run(preview_width=64, node_before_ran=True)

    browser.set_number("EmptyImage", "width", 72)
    assert run() == Run(preview_width=64, node_before_ran=False)

    flip(True)
    assert run() == Run(preview_width=72, node_before_ran=True)

    browser.set_number("EmptyImage", "width", 80)
    flip(False)
    assert run() == Run(preview_width=80, node_before_ran=True)

    title = browser.app.evaluate("""(app, id) => {
        const node = app.graph.getNodeById(id);
        return app.canvasPosToClientPos([node.pos[0] + node.size[0] / 2, node.pos[1] - LiteGraph.NODE_TITLE_HEIGHT / 2]);
    }""", before)
    page.mouse.click(*title)
    page.keyboard.press("Control+m")
    page.wait_for_function("({app, id}) => app.graph.getNodeById(id).mode === 2", arg={"app": browser.app, "id": before})
    assert run() == Run(preview_width=80, node_before_ran=False)
