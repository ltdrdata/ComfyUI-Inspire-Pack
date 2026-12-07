import json
import time

import pytest

from e2e_ui import ui as ui

GLOBAL = "GlobalSeed //Inspire"
LOGGER = "SeedLogger //Inspire"


def widget(browser, node_type, name):
    return browser.app.evaluate("(app, [type, name]) => app.graph._nodes.find(n => n.type === type).widgets.find(w => w.name === name).value",
                                [node_type, name])


def global_seed_at_100_counting_up(browser):
    browser.new_workflow()
    browser.add_node("Global Seed (Inspire)", GLOBAL, 300, 200)
    logger = browser.add_node("Seed Logger (Inspire)", LOGGER, 800, 200)
    browser.set_number(GLOBAL, "value", 100)
    browser.choose(GLOBAL, "action", "increment")
    return logger


def test_a_seed_widget_shows_the_seed_of_global_seed_whatever_its_own_control_after_generate(ui):
    browser, _ = ui
    logger = global_seed_at_100_counting_up(browser)
    assert widget(browser, LOGGER, "control_after_generate") == "randomize"

    entry = browser.run()

    assert entry["prompt"][2][logger]["inputs"]["seed"] == 101
    browser.page.wait_for_function("app => !app.processingQueue", arg=browser.app)
    assert widget(browser, LOGGER, "seed") == 101


def test_a_seed_linked_from_a_primitive_is_left_to_the_primitive(ui):
    browser, _ = ui
    page = browser.page
    logger = global_seed_at_100_counting_up(browser)
    browser.add_node("Primitive", "PrimitiveNode", 300, 500)
    page.mouse.move(*browser.point("PrimitiveNode"))
    page.mouse.down()
    page.mouse.move(*browser.point(LOGGER, widget="seed"), steps=12)
    page.mouse.up()
    page.wait_for_function("({app, type}) => app.graph._nodes.find(n => n.type === type).inputs.some(i => i.widget?.name === 'seed' && i.link != null)",
                           arg={"app": browser.app, "type": LOGGER})
    browser.set_number("PrimitiveNode", "seed", 7)

    entry = browser.run()

    assert entry["prompt"][2][logger]["inputs"]["seed"] == 7
    assert widget(browser, GLOBAL, "value") == 101


def seeds_of_the_loggers(entry):
    return sorted(node["inputs"]["seed"] for node in entry["prompt"][2].values() if node["class_type"] == LOGGER)


@pytest.mark.parametrize("restore_by_name", [False, True])
def test_a_picture_of_a_run_for_each_node_gives_the_same_seeds_when_it_is_run_again(ui, tmp_path, restore_by_name):
    browser, _ = ui
    setting = "(app, value) => app.extensionManager.setting.set('Comfy.Workflow.NamedValuesRestore', value)"
    before = browser.app.evaluate("app => app.extensionManager.setting.get('Comfy.Workflow.NamedValuesRestore')")
    browser.app.evaluate(setting, restore_by_name)
    try:
        global_seed_at_100_counting_up(browser)
        browser.add_node("Seed Logger (Inspire)", LOGGER, 800, 600)
        browser.choose(GLOBAL, "action", "increment for each node")

        entry = browser.run()
        assert seeds_of_the_loggers(entry) == [101, 102]
        picture = tmp_path / "workflow.json"
        picture.write_text(json.dumps(entry["prompt"][3]["extra_pnginfo"]["workflow"]))

        browser.new_workflow()
        browser.load_workflow(str(picture), 3)
        assert seeds_of_the_loggers(browser.run()) == [101, 102]
    finally:
        browser.app.evaluate(setting, before)


def test_seed_logger_keeps_the_seed_of_every_prompt_of_a_batch(ui):
    browser, _ = ui
    global_seed_at_100_counting_up(browser)
    # ComfyUI does not run a node again with the inputs of the prompt before: seeds that no other test of this file logs
    browser.set_number(GLOBAL, "value", 200)
    started = time.time()

    browser.app.evaluate("app => app.queuePrompt(0, 3)")

    def ran():
        history = browser.page.request.get(f"{browser.base_url}/history").json().values()
        return [entry for entry in history if entry["prompt"][3].get("create_time", 0) >= started * 1000 and entry["status"]["completed"]]
    deadline = time.monotonic() + 30
    while len(ran()) < 3:
        assert time.monotonic() < deadline, "the three prompts did not finish"
        time.sleep(0.2)
    browser.page.wait_for_function("app => !app.processingQueue", arg=browser.app)
    assert widget(browser, LOGGER, "seeds") == "203\n202\n201"
