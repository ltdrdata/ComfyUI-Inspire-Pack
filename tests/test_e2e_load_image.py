from PIL import Image

from e2e_ui import ui as ui

LOAD = "LoadImage //Inspire"
NAME = "inspire-e2e-transparent.png"
QUARTERS = {(0, 0): (255, 0, 0, 255), (4, 0): (0, 255, 0, 0), (0, 4): (0, 0, 255, 128), (4, 4): (200, 100, 50, 1)}


def test_load_image_gives_the_colors_of_transparent_pixels(ui, tmp_path):
    browser, _ = ui
    page = browser.page
    picture = Image.new("RGBA", (8, 8))
    for (x, y), color in QUARTERS.items():
        picture.paste(color, (x, y, x + 4, y + 4))
    picture.save(tmp_path / NAME)
    browser.new_workflow()
    browser.add_node("Load Image (Inspire)", LOAD, 350, 250)
    preview = browser.add_node("Preview Image", "PreviewImage", 800, 250)
    browser.connect(LOAD, "PreviewImage")
    with page.expect_file_chooser() as chooser:
        page.mouse.click(*browser.point(LOAD, widget="upload"))
    chooser.value.set_files(tmp_path / NAME)
    page.wait_for_function("({app, type, name}) => app.graph._nodes.find(n => n.type === type).imgs?.[0]?.src.includes(name)",
                           arg={"app": browser.app, "type": LOAD, "name": NAME})

    image = browser.images(browser.run())[preview][0]

    assert {at: image.getpixel(at) for at in QUARTERS} == {at: color[:3] for at, color in QUARTERS.items()}
