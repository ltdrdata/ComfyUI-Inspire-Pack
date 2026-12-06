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
