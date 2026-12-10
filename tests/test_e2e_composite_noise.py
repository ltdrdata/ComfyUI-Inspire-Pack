from e2e_ui import ui as ui

COMPOSITE = "CompositeNoise //Inspire"
EXPLORER = "SeedExplorer //Inspire"


def test_composite_noise_runs_with_the_cells_typed_into_x_and_y(ui):
    browser, _ = ui
    browser.new_workflow()
    browser.add_node("Empty Latent Image", "EmptyLatentImage", 250, 250)
    browser.add_node("Seed Explorer (Inspire)", EXPLORER, 600, 250)
    composite = browser.add_node("Composite Noise (Inspire)", COMPOSITE, 950, 250)
    browser.add_node("Preview as Text", "PreviewAny", 1300, 250)
    browser.connect("EmptyLatentImage", EXPLORER)
    browser.connect(EXPLORER, COMPOSITE, 0)
    browser.connect(EXPLORER, COMPOSITE, 1)
    browser.connect(COMPOSITE, "PreviewAny")
    browser.choose(COMPOSITE, "mode", "xy")
    browser.set_number(COMPOSITE, "x", 3)
    browser.set_number(COMPOSITE, "y", 5)

    inputs = browser.run()["prompt"][2][composite]["inputs"]

    assert (inputs["x"], inputs["y"]) == (3, 5)
