import json
import time

from playwright.sync_api import expect
import pytest

from e2e_ui import ui as ui

APPLY = "ApplyRegionalAdapters //Inspire"
ADAPTER = "RegionalAdapter //Inspire"
COLOR_ADAPTER = "RegionalAdapterColorMask //Inspire"
WILDCARD_ENCODE = "RegionalWildcardEncode //Inspire"
LORA_BLOCK_WEIGHT = "RegionalLBW //Inspire"
FIXED = [["model", "MODEL"], ["positive", "CONDITIONING"], ["negative", "CONDITIONING"]]


@pytest.fixture(params=[False, True], ids=["canvas", "nodes2"])
def renderer(ui, request):
    browser, _ = ui
    setting = "(app, value) => app.extensionManager.setting.set('Comfy.VueNodes.Enabled', value)"
    before = browser.app.evaluate("app => app.extensionManager.setting.get('Comfy.VueNodes.Enabled')")
    browser.app.evaluate(setting, request.param)
    yield browser, request.param
    browser.app.evaluate(setting, before)


def inputs_as_drawn(browser, node):
    return browser.app.evaluate("""(app, id) => {
        const node = app.graph.getNodeById(id);
        const inputs = node.inputs.map((input, slot) => [!!input.widget, input.name, input.type, node.getInputNode(slot)?.id.toString() ?? null]);
        return [...inputs.filter(([widget]) => !widget), ...inputs.filter(([widget]) => widget)].map(([, ...input]) => input);
    }""", node)


def assert_inputs(browser, node, entries, fixed=(None, None, None), scope=None):
    expected = [[*socket, linked] for socket, linked in zip(FIXED, fixed)]
    expected += [[f"regional_adapter{i}", "REGIONAL_ADAPTER", linked] for i, linked in enumerate([*entries, None], 1)]
    expected.append(["adapter_scope", "COMBO", scope])
    assert_drawn(browser, node, expected)


def assert_drawn(browser, node, expected):
    deadline = time.monotonic() + 5
    while inputs_as_drawn(browser, node) != expected and time.monotonic() < deadline:
        browser.page.wait_for_timeout(100)
    assert inputs_as_drawn(browser, node) == expected


def position(browser, node, name=None):
    return browser.app.evaluate("""(app, [id, name]) => {
        const node = app.graph.getNodeById(id);
        return app.canvasPosToClientPos(name ? node.getInputPos(node.inputs.findIndex(input => input.name === name)) : node.getOutputPos(0));
    }""", [node, name])


def drag(browser, start, end):
    mouse = browser.page.mouse
    mouse.move(*start)
    mouse.down()
    mouse.move(*end, steps=12)
    mouse.up()


def link(browser, source, node, name):
    drag(browser, position(browser, source), position(browser, node, name))


def unlink(browser, node, name):
    x, y = position(browser, node, name)
    drag(browser, (x, y), (x - 80, y + 60))
    browser.page.keyboard.press("Escape")
    expect(browser.page.get_by_placeholder("Add a node...", exact=True)).not_to_be_visible()


def click_title(browser, node):
    browser.page.mouse.click(*browser.app.evaluate("""(app, id) => {
        const [x, y] = app.graph.getNodeById(id).pos;
        return app.canvasPosToClientPos([x + 60, y - LiteGraph.NODE_TITLE_HEIGHT / 2]);
    }""", node))


def delete(browser, node):
    click_title(browser, node)
    browser.page.keyboard.press("Delete")


def click_canvas_and_undo(browser):
    browser.page.mouse.click(1150, 800)
    browser.page.keyboard.press("Control+z")


def widgets(browser, node):
    return browser.app.evaluate("(app, id) => app.graph.getNodeById(id).widgets.map(w => [w.name, w.value])", node)


def serialized(browser):
    return browser.app.evaluate("app => app.graph.serialize()")


def inputs_values_and_links(workflow):
    nodes = {node["id"]: ([(i["name"], i["type"], i["link"]) for i in node["inputs"]], node.get("widgets_values")) for node in workflow["nodes"]}
    return nodes, sorted(workflow["links"])


def reload(browser, path):
    workflow = serialized(browser)
    path.write_text(json.dumps(workflow))
    browser.load_workflow(str(path), len(workflow["nodes"]))
    assert inputs_values_and_links(serialized(browser)) == inputs_values_and_links(workflow)


def new_node_with_two_entries(browser):
    browser.new_workflow()
    node = browser.add_node("Apply Regional Adapters (Inspire)", APPLY, 900, 200)
    adapters = [browser.add_node("Regional Adapter (Inspire)", ADAPTER, 300, 150),
                browser.add_node("Regional Adapter By Color Mask (Inspire)", COLOR_ADAPTER, 300, 500)]
    assert_inputs(browser, node, [])
    for i, adapter in enumerate(adapters, 1):
        link(browser, adapter, node, f"regional_adapter{i}")
        assert_inputs(browser, node, adapters[:i])
    return node, adapters


def test_entries_grow_and_go_away_next_to_the_widget(renderer, tmp_path):
    browser, nodes2 = renderer
    page = browser.page
    node, (first, second) = new_node_with_two_entries(browser)
    page.keyboard.press("Control+z")
    assert_inputs(browser, node, [first])
    page.keyboard.press("Control+y")
    assert_inputs(browser, node, [first, second])
    assert widgets(browser, node) == [["adapter_scope", "model"]]
    if nodes2:
        page.locator(f'[data-node-id="{node}"] [data-widget-name="adapter_scope"]').get_by_role("combobox").click()
        page.get_by_role("option", name="region", exact=True).click()
        shown = page.locator(f'[data-node-id="{node}"] .lg-slot--input').all_inner_texts()
        assert [name for name in shown if name] == ["model", "positive", "negative", "regional_adapter1", "regional_adapter2", "regional_adapter3"]
    else:
        browser.choose(APPLY, "adapter_scope", "region")
    assert widgets(browser, node) == [["adapter_scope", "region"]]
    reload(browser, tmp_path / "linked.json")

    unlink(browser, node, "regional_adapter1")
    assert_inputs(browser, node, [second])
    reload(browser, tmp_path / "unlinked.json")
    assert_inputs(browser, node, [second])
    assert widgets(browser, node) == [["adapter_scope", "region"]]


def test_a_link_dropped_on_a_linked_entry_replaces_the_link_of_that_entry_only(renderer, tmp_path):
    browser, _ = renderer
    page = browser.page
    node, sources = new_node_with_two_entries(browser)
    sources.append(browser.add_node("Regional Wildcard Encode (Inspire)", WILDCARD_ENCODE, 750, 550))
    link(browser, sources[2], node, "regional_adapter3")
    assert_inputs(browser, node, sources)
    new = browser.add_node("Regional LoRA Block Weight (Inspire)", LORA_BLOCK_WEIGHT, 1250, 450)
    for i in range(3):
        replaced = [*sources[:i], new, *sources[i + 1:]]
        link(browser, new, node, f"regional_adapter{i + 1}")
        assert_inputs(browser, node, replaced)
        click_canvas_and_undo(browser)
        assert_inputs(browser, node, sources)
    page.keyboard.press("Control+y")
    assert_inputs(browser, node, replaced)
    reload(browser, tmp_path / "replaced.json")

    drag(browser, position(browser, node, "regional_adapter1"), position(browser, node, "regional_adapter3"))
    assert_inputs(browser, node, [sources[1], sources[0]])


def test_one_undo_brings_back_an_entry_whose_node_was_deleted_or_whose_link_was_dragged_off(renderer):
    browser, _ = renderer
    node, (first, second) = new_node_with_two_entries(browser)
    for take_away in (lambda: delete(browser, first), lambda: unlink(browser, node, "regional_adapter1")):
        take_away()
        assert_inputs(browser, node, [second])
        click_canvas_and_undo(browser)
        assert_inputs(browser, node, [first, second])
        browser.page.keyboard.press("Control+y")
        assert_inputs(browser, node, [second])
        browser.page.keyboard.press("Control+z")
        assert_inputs(browser, node, [first, second])


def test_one_undo_brings_back_the_deleted_node_with_its_links(renderer):
    browser, _ = renderer
    page = browser.page
    node, adapters = new_node_with_two_entries(browser)
    is_there = "({app, node, there}) => !!app.graph.getNodeById(node) === there"
    delete(browser, node)
    page.wait_for_function(is_there, arg={"app": browser.app, "node": node, "there": False})
    page.evaluate("() => new Promise(requestAnimationFrame)")
    page.keyboard.press("Control+z")
    page.wait_for_function(is_there, arg={"app": browser.app, "node": node, "there": True})
    assert_inputs(browser, node, adapters)
    page.keyboard.press("Control+y")
    page.wait_for_function(is_there, arg={"app": browser.app, "node": node, "there": False})


def test_a_link_dropped_on_a_linked_entry_of_the_deprecated_node_replaces_the_link_of_that_entry_only(renderer, tmp_path):
    browser, _ = renderer
    type = "REGIONAL_IPADAPTER"
    apply = {"id": 4, "type": "ApplyRegionalIPAdapters //Inspire", "pos": [600, 100], "size": [270, 150], "properties": {},
             "inputs": [{"name": "ipadapter_pipe", "type": "IPADAPTER_PIPE", "link": None}]
             + [{"name": f"regional_ipadapter{i}", "type": type, "link": link} for i, link in enumerate([1, 2, None], 1)],
             "outputs": [{"name": "MODEL", "type": "MODEL", "links": None}]}
    path = tmp_path / "deprecated.json"
    path.write_text(json.dumps({"version": 0.4, "last_node_id": 4, "last_link_id": 2, "nodes": [apply] + [
        {"id": i, "type": "RegionalIPAdapterMask //Inspire", "pos": [100, 400 * i], "size": [270, 300], "properties": {},
         "outputs": [{"name": type, "type": type, "links": links}]} for i, links in enumerate([[1], [2], None], 1)
    ], "links": [[1, 1, 0, 4, 1, type], [2, 2, 0, 4, 2, type]]}))
    browser.load_workflow(str(path), 4)
    link(browser, "3", "4", "regional_ipadapter1")
    assert_drawn(browser, "4", [["ipadapter_pipe", "IPADAPTER_PIPE", None], ["regional_ipadapter1", type, "3"], ["regional_ipadapter2", type, "2"],
                                ["regional_ipadapter3", type, None]])


def test_a_copy_pasted_with_its_links_has_entries_of_its_own(renderer):
    browser, _ = renderer
    page = browser.page
    node, adapters = new_node_with_two_entries(browser)
    click_title(browser, node)
    page.keyboard.press("Control+c")
    page.mouse.move(900, 600)
    page.keyboard.press("Control+Shift+v")
    copy = page.wait_for_function("({app, type, node}) => app.graph._nodes.find(n => n.type === type && String(n.id) !== node)?.id.toString()",
                                  arg={"app": browser.app, "type": APPLY, "node": node}).json_value()
    assert_inputs(browser, copy, adapters)
    unlink(browser, copy, "regional_adapter1")
    assert_inputs(browser, copy, adapters[1:])
    assert_inputs(browser, node, adapters)


def test_adapter_scope_linked_from_a_primitive_leaves_the_entries(renderer, tmp_path):
    browser, _ = renderer
    node, (first, second) = new_node_with_two_entries(browser)
    primitive = browser.add_node("Primitive", "PrimitiveNode", 900, 600)
    link(browser, primitive, node, "adapter_scope")
    assert_inputs(browser, node, [first, second], scope=primitive)
    reload(browser, tmp_path / "linked.json")
    unlink(browser, node, "regional_adapter1")
    assert_inputs(browser, node, [second], scope=primitive)
    unlink(browser, node, "adapter_scope")
    assert_inputs(browser, node, [second])


def workflow_from_before_the_widget():
    sources = [("ModelSamplingSD3", "MODEL"), ("CLIPTextEncode", "CONDITIONING"), ("ConditioningZeroOut", "CONDITIONING")] + [(ADAPTER, "REGIONAL_ADAPTER")] * 3
    names = ["model", "positive", "negative", "regional_adapter1", "regional_adapter2", "regional_adapter3"]
    apply = {"id": 7, "type": APPLY, "pos": [600, 100], "size": [270, 150], "properties": {},
             "inputs": [{"name": name, "type": type, "link": i} for i, (name, (_, type)) in enumerate(zip(names, sources), 1)]
             + [{"name": "regional_adapter4", "type": "REGIONAL_ADAPTER", "link": None}],
             "outputs": [{"name": name, "type": type, "links": None} for name, type in (("MODEL", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"))]}
    return {"version": 0.4, "last_node_id": 7, "last_link_id": 6, "nodes": [apply] + [
        {"id": i, "type": node, "pos": [100, 220 * i], "size": [270, 150], "properties": {}, "outputs": [{"name": type, "type": type, "links": [i]}]}
        for i, (node, type) in enumerate(sources, 1)
    ], "links": [[i, i, 0, 7, i - 1, type] for i, (_, type) in enumerate(sources, 1)]}


def test_a_workflow_from_before_the_widget_keeps_its_links_and_runs_with_the_scope_model(renderer, tmp_path):
    browser, _ = renderer
    page = browser.page
    path = tmp_path / "before.json"
    path.write_text(json.dumps(workflow_from_before_the_widget()))
    browser.load_workflow(str(path), 7)
    assert_inputs(browser, "7", ["4", "5", "6"], ("1", "2", "3"))
    assert widgets(browser, "7") == [["adapter_scope", "model"]]
    reload(browser, tmp_path / "after.json")

    page.route("**/prompt", lambda route: route.fulfill(json={"prompt_id": "not run", "number": 1, "node_errors": {}}))
    with page.expect_request(lambda request: request.url.endswith("/prompt") and request.method == "POST") as submitted:
        page.get_by_test_id("queue-button").click()
    assert submitted.value.post_data_json["prompt"]["7"]["inputs"] == {
        "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "adapter_scope": "model",
        "regional_adapter1": ["4", 0], "regional_adapter2": ["5", 0], "regional_adapter3": ["6", 0],
    }
