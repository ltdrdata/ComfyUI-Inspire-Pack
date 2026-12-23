import base64
import io
import json
import logging
import random

import pytest
import torch
from PIL import Image, PngImagePlugin

RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)
WHITE, YELLOW = (255, 255, 255), (255, 255, 0)
EXIF_ORIENTATION, QUARTER_TURN_CLOCKWISE = 0x0112, 6


def data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_load_image_inspire_reads_the_picture_from_its_data(pack):
    image, mask = pack.image_util.LoadImageInspire().load_image("#DATA", data_url(Image.new("RGB", (6, 4), RED)))
    assert image.shape == (1, 4, 6, 3) and image[0, 0, 0].tolist() == [1.0, 0.0, 0.0]
    assert mask.shape == (1, 64, 64) and not mask.any()


def test_load_image_inspire_gives_the_transparency_as_mask(pack):
    picture = Image.new("RGBA", (4, 2), (0, 0, 255, 255))
    picture.putpixel((1, 0), (0, 0, 255, 0))
    _, mask = pack.image_util.LoadImageInspire().load_image("#DATA", data_url(picture))
    assert mask.tolist() == [[[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]


@pytest.fixture
def folder(tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-2.png")
    Image.new("RGB", (8, 8), GREEN).save(tmp_path / "unit-10.png")
    Image.new("RGB", (16, 4), BLUE).save(tmp_path / "unit-1.png")
    (tmp_path / "unit-notes.txt").write_text("not a picture")
    return tmp_path


def colors(images):
    return [tuple(round(value * 255) for value in image.reshape(-1, 3)[0].tolist()) for image in images]


@pytest.mark.parametrize("method,expected", [
    ("Alphabetical (ASC)", [BLUE, GREEN, RED]),
    ("Alphabetical (DESC)", [RED, GREEN, BLUE]),
    ("Numerical (ASC)", [BLUE, RED, GREEN]),
    ("Numerical (DESC)", [GREEN, RED, BLUE]),
])
def test_load_image_list_from_dir_keeps_each_picture_as_it_is_in_the_order_asked_for(pack, folder, method, expected):
    images, masks, paths = pack.image_util.LoadImagesFromDirList().load_images(str(folder), sort_method=method)
    assert colors(images) == expected
    assert [image.shape[1:3] for image in images] == [(4, 16) if color == BLUE else (8, 8) for color in expected]
    names = {BLUE: "unit-1.png", RED: "unit-2.png", GREEN: "unit-10.png"}
    assert paths == [str(folder / names[color]) for color in expected]
    assert all(mask.shape == (64, 64) and not mask.any() for mask in masks)


def test_load_image_list_from_dir_starts_at_the_index_and_stops_at_the_cap(pack, folder):
    images, _, _ = pack.image_util.LoadImagesFromDirList().load_images(str(folder), 1, 1, sort_method="Numerical (ASC)")
    assert colors(images) == [RED]


def test_load_image_batch_from_dir_resizes_every_picture_to_the_first(pack, folder):
    image, mask, count, paths = pack.image_util.LoadImagesFromDirBatch().load_images(str(folder), sort_method="Numerical (DESC)")
    assert count == 3 and image.shape == (3, 8, 8, 3)
    assert colors(image) == [GREEN, RED, BLUE]
    assert mask.shape == (3, 64, 64)
    assert json.loads(paths) == [str(folder / name) for name in ("unit-10.png", "unit-2.png", "unit-1.png")]


def test_load_image_batch_from_dir_gives_the_transparency_of_each_picture_at_its_size(pack, tmp_path):
    Image.new("RGB", (4, 4), RED).save(tmp_path / "unit-1.png")
    clear = Image.new("RGBA", (4, 4), (0, 0, 255, 0))
    clear.save(tmp_path / "unit-2.png")
    image, mask, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path), sort_method="Alphabetical (ASC)")
    assert count == 2 and mask.shape == (2, 4, 4)
    assert not mask[0].any() and bool((mask[1] == 1).all())


def test_load_image_batch_from_dir_cuts_each_mask_as_it_cuts_its_picture(pack, tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.png")
    kept_by_the_centre_crop = range(6, 10)
    transparent = kept_by_the_centre_crop[:2]
    wide = Image.new("RGBA", (16, 4))
    for x in range(16):
        for y in range(4):
            wide.putpixel((x, y), (x * 16, 0, 0, 0 if x in transparent else 255))
    wide.save(tmp_path / "unit-2.png")
    image, mask, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path), sort_method="Alphabetical (ASC)")
    assert count == 2 and image.shape == (2, 8, 8, 3) and mask.shape == (2, 8, 8)
    reds = [round(value * 255) for value in image[1, 0, :, 0].tolist()]
    assert min(reds) >= kept_by_the_centre_crop[0] * 16 and max(reds) <= kept_by_the_centre_crop[-1] * 16
    assert mask[1, 0, :3].tolist() == [1.0, 1.0, 1.0] and not mask[1, 0, 5:].any()


def test_load_image_batch_from_dir_says_when_nothing_is_left_to_load(pack, folder):
    node = pack.image_util.LoadImagesFromDirBatch()
    with pytest.raises(FileNotFoundError):
        node.load_images(str(folder), start_index=5)
    text_only = folder / "unit-text-only"
    text_only.mkdir()
    (text_only / "unit-notes.txt").write_text("not a picture")
    with pytest.raises(FileNotFoundError):
        node.load_images(str(text_only))


def test_load_image_batch_from_dir_gives_a_single_picture_with_its_own_size(pack, folder):
    image, mask, count, paths = pack.image_util.LoadImagesFromDirBatch().load_images(str(folder), 1, sort_method="Alphabetical (ASC)")
    assert count == 1 and image.shape == (1, 4, 16, 3)
    assert json.loads(paths) == [str(folder / "unit-1.png")]


def test_load_image_batch_from_dir_names_the_pictures_it_loaded_from_the_index_to_the_cap(pack, folder):
    _, _, count, paths = pack.image_util.LoadImagesFromDirBatch().load_images(str(folder), 2, 1, sort_method="Numerical (ASC)")
    assert count == 2
    assert json.loads(paths) == [str(folder / name) for name in ("unit-2.png", "unit-10.png")]


def loaded_names(pack, folder):
    _, _, _, batch = pack.image_util.LoadImagesFromDirBatch().load_images(str(folder), sort_method="Alphabetical (ASC)")
    _, _, listed = pack.image_util.LoadImagesFromDirList().load_images(str(folder), sort_method="Alphabetical (ASC)")
    assert json.loads(batch) == listed
    return [path[len(str(folder)) + 1:] for path in listed]


@pytest.mark.parametrize("plugin,expected", [
    (True, ["unit-1.png", "unit-10.png", "unit-2.png", "unit-3.jxl"]),
    (False, ["unit-1.png", "unit-10.png", "unit-2.png"]),
])
def test_the_directory_loaders_take_jxl_files_with_the_jxl_plugin_and_no_other_file(pack, folder, monkeypatch, plugin, expected):
    monkeypatch.setattr(pack.image_util, "jxl", plugin)
    Image.new("RGB", (8, 8), RED).save(folder / "unit-3.jxl", format="PNG")
    for name in ("unit-page.html", "unit-scene.fbx", "unit-data.obj", "unit-trailing."):
        (folder / name).write_text("not a picture")
    assert loaded_names(pack, folder) == expected


def test_the_directory_loaders_skip_a_folder_named_like_a_picture(pack, folder):
    (folder / "unit-3.png").mkdir()
    assert loaded_names(pack, folder) == ["unit-1.png", "unit-10.png", "unit-2.png"]


def test_the_directory_loaders_say_what_is_missing(pack, tmp_path):
    missing = tmp_path / "unit-missing"
    for node in (pack.image_util.LoadImagesFromDirBatch(), pack.image_util.LoadImagesFromDirList()):
        with pytest.raises(FileNotFoundError) as error:
            node.load_images(str(missing))
        assert str(error.value) == f"Directory '{missing}' cannot be found."
        with pytest.raises(FileNotFoundError):
            node.load_images(str(tmp_path))


def pixels(image):
    return [[tuple(round(value * 255) for value in pixel) for pixel in row] for row in image.tolist()]


def test_the_directory_loaders_give_a_palette_picture_no_mask_and_turn_a_still_by_its_exif_orientation(pack, tmp_path):
    palette = Image.new("P", (2, 4))
    palette.putpalette(BLUE + RED)
    palette.putpixel((1, 0), 1)
    palette.save(tmp_path / "unit-1.png", transparency=0)
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = QUARTER_TURN_CLOCKWISE
    still = Image.new("RGBA", (4, 2), RED + (255,))
    still.putpixel((0, 0), WHITE + (255,))
    still.putpixel((3, 1), RED + (0,))
    still.save(tmp_path / "unit-2.png", exif=exif)
    # a mask comes only from an alpha channel, and turns with its still
    expected_pictures = [[[BLUE, RED]] + [[BLUE, BLUE]] * 3, [[RED, WHITE]] + [[RED, RED]] * 3]
    expected_mask = [[0.0, 0.0]] * 3 + [[1.0, 0.0]]
    images, masks, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path), sort_method="Alphabetical (ASC)")
    assert [pixels(image[0]) for image in images] == expected_pictures
    assert masks[0].shape == (64, 64) and not masks[0].any() and masks[1].tolist() == expected_mask
    batch, mask, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path), sort_method="Alphabetical (ASC)")
    assert count == 2 and [pixels(picture) for picture in batch] == expected_pictures
    assert mask.tolist() == [[[0.0, 0.0]] * 4, expected_mask]


@pytest.fixture(params=["webp", "png"])
def animated_folder(tmp_path, request):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.png")
    pictures = [Image.new("RGB", (8, 8), color) for color in (GREEN, BLUE, WHITE)]
    pictures[0].save(tmp_path / f"unit-2.{request.param}", save_all=True, append_images=pictures[1:], lossless=True)
    Image.new("RGB", (8, 8), YELLOW).save(tmp_path / "unit-3.png")
    return tmp_path


def test_load_image_batch_from_dir_takes_every_frame_of_an_animated_picture_in_its_place(pack, animated_folder):
    image, mask, count, paths = pack.image_util.LoadImagesFromDirBatch().load_images(str(animated_folder), sort_method="Alphabetical (ASC)")
    assert count == 5 and image.shape == (5, 8, 8, 3)
    assert colors(image) == [RED, GREEN, BLUE, WHITE, YELLOW]
    assert mask.shape == (5, 64, 64) and not mask.any()
    assert json.loads(paths) == [str(path) for path in sorted(animated_folder.iterdir())]


def test_load_image_list_from_dir_gives_an_animated_picture_as_one_item_that_holds_its_frames(pack, animated_folder):
    images, masks, paths = pack.image_util.LoadImagesFromDirList().load_images(str(animated_folder), sort_method="Alphabetical (ASC)")
    assert [image.shape for image in images] == [(1, 8, 8, 3), (3, 8, 8, 3), (1, 8, 8, 3)]
    assert [colors(image) for image in images] == [[RED], [GREEN, BLUE, WHITE], [YELLOW]]
    assert [mask.shape for mask in masks] == [(64, 64), (3, 64, 64), (64, 64)] and not any(mask.any() for mask in masks)
    assert paths == [str(path) for path in sorted(animated_folder.iterdir())]


def test_image_load_cap_and_start_index_of_the_directory_loaders_count_files_not_frames(pack, animated_folder):
    image, _, count, paths = pack.image_util.LoadImagesFromDirBatch().load_images(str(animated_folder), 2, 1, sort_method="Alphabetical (ASC)")
    images, _, listed = pack.image_util.LoadImagesFromDirList().load_images(str(animated_folder), 2, 1, sort_method="Alphabetical (ASC)")
    assert count == 4 and colors(image) == [GREEN, BLUE, WHITE, YELLOW]
    assert [colors(image) for image in images] == [[GREEN, BLUE, WHITE], [YELLOW]]
    assert json.loads(paths) == listed == [str(path) for path in sorted(animated_folder.iterdir())[1:]]


@pytest.mark.parametrize("extension", ["webp", "png"])
def test_the_directory_loaders_give_each_frame_its_own_transparency(pack, tmp_path, extension):
    pictures = [Image.new("RGBA", (4, 2), RED + (255,)) for _ in range(3)]
    for index, picture in enumerate(pictures):
        picture.putpixel((index, 0), RED + (0,))
    pictures[0].save(tmp_path / f"unit-1.{extension}", save_all=True, append_images=pictures[1:], lossless=True)
    expected = [[[1.0 if x == index else 0.0 for x in range(4)], [0.0] * 4] for index in range(3)]
    _, mask, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    _, masks, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 3 and mask.tolist() == expected
    assert [mask.tolist() for mask in masks] == [expected]


def test_the_directory_loaders_blend_a_frame_of_an_animated_png_over_the_frame_before_it(pack, tmp_path):
    # half transparent blue over opaque red is opaque, in the APNG spec and in core Load Image
    Image.new("RGBA", (4, 2), RED + (255,)).save(tmp_path / "unit-1.png", save_all=True, append_images=[Image.new("RGBA", (4, 2), BLUE + (128,))], blend=PngImagePlugin.Blend.OP_OVER)
    image, mask, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    images, masks, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 2 and colors(image) == colors(images[0]) == [RED, (127, 0, 128)]
    assert mask.shape == masks[0].shape == (2, 2, 4)
    assert [round(value * 255) for value in mask.amax(dim=(1, 2)).tolist() + masks[0].amax(dim=(1, 2)).tolist()] == [0, 0, 0, 0]


def test_the_directory_loaders_leave_out_the_default_image_of_an_animated_png_that_is_not_one_of_its_frames(pack, tmp_path):
    pictures = [Image.new("RGB", (8, 8), color) for color in (WHITE, GREEN, BLUE)]
    pictures[0].save(tmp_path / "unit-1.png", save_all=True, append_images=pictures[1:], default_image=True)
    image, _, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    images, _, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 2 and colors(image) == [GREEN, BLUE]
    assert [colors(image) for image in images] == [[GREEN, BLUE]]


def turned_frames(path):
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = QUARTER_TURN_CLOCKWISE
    pictures = [Image.new("RGB", (8, 4), color) for color in (RED, GREEN, BLUE)]
    for picture in pictures:
        picture.putpixel((0, 0), WHITE)
    pictures[0].save(path, save_all=True, append_images=pictures[1:], lossless=True, exif=exif)


def test_the_directory_loaders_turn_every_frame_of_an_animated_webp_by_the_exif_orientation_of_its_file(pack, tmp_path):
    turned_frames(tmp_path / "unit-1.webp")
    image, _, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    images, _, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 3 and image.shape == images[0].shape == (3, 8, 4, 3)
    assert colors(image) == colors(images[0]) == [RED, GREEN, BLUE]
    assert [frame[0, 3].tolist() for frame in image] == [[1.0, 1.0, 1.0]] * 3


def test_the_directory_loaders_give_an_animated_png_with_an_exif_orientation_as_load_image_of_this_comfyui_does_or_stop_at_it_too(pack, tmp_path, monkeypatch):
    # Load Image of ComfyUI 0.46.0 stops with an error at this file, that of 0.48.0 turns its frames
    import nodes
    turned_frames(tmp_path / "unit-1.png")
    monkeypatch.setattr(pack.folder_paths, "input_directory", str(tmp_path))

    def frames_and_masks(load, name):
        try:
            outputs = load(name)[:2]
        except Exception:
            return "an error"
        return [(output[0] if isinstance(output, list) else output).tolist() for output in outputs]

    expected = frames_and_masks(nodes.LoadImage().load_image, "unit-1.png")
    assert frames_and_masks(pack.image_util.LoadImagesFromDirBatch().load_images, str(tmp_path)) == expected
    assert frames_and_masks(pack.image_util.LoadImagesFromDirList().load_images, str(tmp_path)) == expected


def test_the_directory_loaders_name_the_file_whose_frames_cannot_be_read(pack, tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.png")
    buffer = io.BytesIO()
    pictures = [Image.new("RGB", (8, 8), color) for color in (GREEN, BLUE, WHITE)]
    pictures[0].save(buffer, format="WEBP", save_all=True, append_images=pictures[1:], lossless=True)
    data = bytearray(buffer.getvalue())
    at = data.rfind(b"VP8L") + 13  # the picture data of the last frame, after its header
    data[at:at + 4] = bytes(value ^ 0xFF for value in data[at:at + 4])
    (tmp_path / "unit-2.webp").write_bytes(data)
    for node in (pack.image_util.LoadImagesFromDirBatch(), pack.image_util.LoadImagesFromDirList()):
        with pytest.raises(OSError) as error:
            node.load_images(str(tmp_path))
        assert f"'{tmp_path / 'unit-2.webp'}'" in str(error.value)


def test_the_directory_loaders_name_a_png_with_a_broken_chunk_name(pack, tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.png")
    buffer = io.BytesIO()
    Image.frombytes("L", (300, 300), random.Random(1).randbytes(300 * 300)).save(buffer, format="PNG")  # noise, so that the picture data takes two chunks
    data = bytearray(buffer.getvalue())
    data[data.index(b"IDAT", data.index(b"IDAT") + 4)] = 0x1F
    (tmp_path / "unit-2.png").write_bytes(data)
    for node in (pack.image_util.LoadImagesFromDirBatch(), pack.image_util.LoadImagesFromDirList()):
        with pytest.raises(OSError) as error:
            node.load_images(str(tmp_path))
        assert f"'{tmp_path / 'unit-2.png'}'" in str(error.value)


def test_the_directory_loaders_stop_on_an_animated_png_cut_in_its_first_frame_and_name_it(pack, tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.png")
    buffer = io.BytesIO()
    pictures = [Image.new("RGB", (8, 8), color) for color in (GREEN, BLUE, WHITE)]
    pictures[0].save(buffer, format="PNG", save_all=True, append_images=pictures[1:])
    data = buffer.getvalue()
    at = data.find(b"IDAT")
    (tmp_path / "unit-2.png").write_bytes(data[:at + 4 + int.from_bytes(data[at - 4:at], "big") // 2])  # cut in the data of the first frame
    Image.new("RGB", (8, 8), YELLOW).save(tmp_path / "unit-3.png")
    for node in (pack.image_util.LoadImagesFromDirBatch(), pack.image_util.LoadImagesFromDirList()):
        with pytest.raises(OSError) as error:
            node.load_images(str(tmp_path))
        assert f"'{tmp_path / 'unit-2.png'}'" in str(error.value)


def test_the_directory_loaders_take_only_the_first_picture_of_an_mpo_file(pack, tmp_path):
    Image.new("RGB", (8, 8), RED).save(tmp_path / "unit-1.jpg", format="MPO", save_all=True, append_images=[Image.new("RGB", (8, 8), BLUE)])
    image, _, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    images, _, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 1 and image.shape == (1, 8, 8, 3) and [image.shape for image in images] == [(1, 8, 8, 3)]
    assert [round(value) for value in image[0, 0, 0].tolist()] == [round(value) for value in images[0][0, 0, 0].tolist()] == [1, 0, 0]


def test_the_directory_loaders_leave_out_a_frame_of_another_size_than_the_first(pack, tmp_path):
    # no WEBP or PNG holds frames of two sizes; a TIFF under a .png name does
    pages = [Image.new("RGB", (8, 8), RED), Image.new("RGB", (4, 4), BLUE), Image.new("RGB", (8, 8), GREEN)]
    pages[0].save(tmp_path / "unit-1.png", format="TIFF", save_all=True, append_images=pages[1:])
    image, _, count, _ = pack.image_util.LoadImagesFromDirBatch().load_images(str(tmp_path))
    images, _, _ = pack.image_util.LoadImagesFromDirList().load_images(str(tmp_path))
    assert count == 2 and colors(image) == [RED, GREEN]
    assert [colors(image) for image in images] == [[RED, GREEN]]


def frames(count):
    return torch.arange(count, dtype=torch.float32).reshape(count, 1, 1, 1).expand(count, 2, 2, 3).clone()


def test_change_image_batch_size_repeats_the_last_picture_or_cuts_the_batch(pack):
    node = pack.image_util.ChangeImageBatchSize
    assert node.doit(frames(2), 4, "simple")[0][:, 0, 0, 0].tolist() == [0, 1, 1, 1]
    assert node.doit(frames(4), 2, "simple")[0][:, 0, 0, 0].tolist() == [0, 1]


def test_change_latent_batch_size_repeats_the_last_latent_or_cuts_the_batch(pack):
    latent = {"samples": frames(2).movedim(-1, 1), "unit": "kept"}
    out = pack.image_util.ChangeLatentBatchSize.doit(latent, 3, "simple")[0]
    assert out["samples"][:, 0, 0, 0].tolist() == [0, 1, 1] and out["unit"] == "kept"
    assert latent["samples"].shape[0] == 2


def masks_in_sampling(latent):
    """The noise mask the sampler applies to each latent of the batch."""
    import comfy.utils
    return comfy.utils.reshape_mask(latent["noise_mask"], latent["samples"].shape)[:, 0, 0, 0].tolist()


@pytest.mark.parametrize("noise_mask", [frames(2)[..., :1].movedim(-1, 1), frames(2)[..., 0]], ids=["batch of 1 x h x w", "batch of h x w"])
def test_change_latent_batch_size_gives_each_latent_the_noise_mask_of_its_picture(pack, noise_mask):
    latent = {"samples": frames(2).movedim(-1, 1), "noise_mask": noise_mask}
    node = pack.image_util.ChangeLatentBatchSize
    assert masks_in_sampling(node.doit(latent, 4, "simple")[0]) == [0, 1, 1, 1]
    assert masks_in_sampling(node.doit(latent, 1, "simple")[0]) == [0]
    one_for_all = {"samples": frames(2).movedim(-1, 1), "noise_mask": torch.ones(1, 1, 2, 2)}
    assert node.doit(one_for_all, 4, "simple")[0]["noise_mask"] is one_for_all["noise_mask"]


def test_change_latent_batch_size_cuts_the_batch_indexes_with_the_latents(pack):
    latent = {"samples": frames(4).movedim(-1, 1), "batch_index": [3, 4, 5, 6]}
    assert pack.image_util.ChangeLatentBatchSize.doit(latent, 2, "simple")[0]["batch_index"] == [3, 4]


@pytest.mark.parametrize("count,split,expected", [
    (5, 2, [[0], [1], [2, 3, 4]]),
    (3, 3, [[0], [1], [2], ["empty"]]),
    (2, 4, [[0], [1], ["empty"], ["empty"], ["empty"]]),
])
def test_image_batch_splitter_gives_split_count_pictures_and_the_remainder(pack, count, split, expected):
    out = pack.image_util.ImageBatchSplitter().doit(frames(count), split)
    assert len(out) == split + 1
    for image, items in zip(out, expected):
        if items == ["empty"]:
            assert image.shape == (1, 64, 64, 3) and not image.any()
        else:
            assert image[:, 0, 0, 0].tolist() == items


def test_latent_batch_splitter_keeps_the_other_entries_of_the_latent(pack):
    latent = {"samples": frames(3).movedim(-1, 1), "unit": "kept"}
    out = pack.image_util.LatentBatchSplitter().doit(latent, 2)
    assert [item["samples"][:, 0, 0, 0].tolist() for item in out] == [[0], [1], [2]]
    assert all(item["unit"] == "kept" for item in out)
    padded = pack.image_util.LatentBatchSplitter().doit(latent, 4)
    assert len(padded) == 5 and padded[3]["samples"].shape == (1, 4, 8, 8) and not padded[4]["samples"].any()


def test_latent_batch_splitter_gives_each_latent_its_own_noise_mask_and_batch_index(pack):
    latent = {"samples": frames(3).movedim(-1, 1), "noise_mask": frames(3)[..., :1].movedim(-1, 1), "batch_index": [4, 5, 6]}
    out = pack.image_util.LatentBatchSplitter().doit(latent, 1)
    assert [masks_in_sampling(item) for item in out] == [[0], [1, 2]]
    assert [item["batch_index"] for item in out] == [[4], [5, 6]]


def color_map():
    image = torch.zeros(1, 10, 10, 3)
    image[0, :6, :, 0] = 1.0
    image[0, 6:9, :, 1] = 1.0
    return image


def test_color_map_to_masks_gives_a_mask_for_each_color_by_its_area(pack):
    (masks,) = pack.image_util.ColorMapToMasks().doit(color_map(), max_count=5, min_pixels=5)
    assert masks.shape == (3, 10, 10)
    assert [int(mask.sum()) for mask in masks] == [60, 30, 10]
    assert bool(masks[0, :6].all()) and bool(masks[1, 6:9].all()) and bool(masks[2, 9].all())


def test_color_map_to_masks_leaves_out_small_areas_and_keeps_to_max_count(pack):
    node = pack.image_util.ColorMapToMasks()
    assert node.doit(color_map(), max_count=5, min_pixels=20)[0].shape == (2, 10, 10)
    assert [int(mask.sum()) for mask in node.doit(color_map(), max_count=1, min_pixels=5)[0]] == [60]


def test_color_map_to_masks_warns_only_about_a_batch_of_more_than_one(pack, caplog):
    node = pack.image_util.ColorMapToMasks()
    with caplog.at_level(logging.WARNING):
        node.doit(color_map(), max_count=5, min_pixels=5)
        assert caplog.messages == []
        node.doit(torch.cat((color_map(), color_map())), max_count=5, min_pixels=5)
    assert len(caplog.messages) == 1 and "single image" in caplog.messages[0]


def test_color_map_to_masks_makes_the_masks_of_the_first_picture_only(pack):
    node = pack.image_util.ColorMapToMasks()
    (masks,) = node.doit(torch.cat((color_map(), 1 - color_map())), max_count=5, min_pixels=5)
    assert masks.shape == (3, 10, 10)
    assert torch.equal(masks, node.doit(color_map(), max_count=5, min_pixels=5)[0])


@pytest.mark.parametrize("max_count,min_pixels", [(5, 1000), (0, 5)])
def test_color_map_to_masks_gives_one_empty_mask_when_no_color_fits(pack, max_count, min_pixels):
    (masks,) = pack.image_util.ColorMapToMasks().doit(color_map(), max_count=max_count, min_pixels=min_pixels)
    assert masks.shape == (1, 10, 10) and not masks.any()
    assert pack.image_util.SelectNthMask().doit(masks, 0)[0].shape == (1, 10, 10)


def test_select_nth_mask(pack):
    masks = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1).expand(3, 2, 2)
    assert pack.image_util.SelectNthMask().doit(masks, 1)[0].tolist() == [[[1.0, 1.0], [1.0, 1.0]]]


@pytest.mark.parametrize("color,expected", [("#FF0000", (0.0, 1.0, 1.0)), ("00FF00", (120.0, 1.0, 1.0)), ("#0000FF", (240.0, 1.0, 1.0)),
                                            ("#808080", (0.0, 0.0, 128 / 255))])
def test_rgb_hex_to_hsv(pack, color, expected):
    assert pack.util_nodes.RGB_HexToHSV().doit(color) == pytest.approx(expected)
