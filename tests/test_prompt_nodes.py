import json
import logging
import os
from types import SimpleNamespace

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

FILE = """positive:a fox in the snow,
at dawn

negative:blurry
name:fox
-----
positive:a cat
negative:dark
----
positive:a dog
negative:noisy
name:dog
"""


@pytest.fixture
def prompts(pack, tmp_path, monkeypatch):
    (tmp_path / "unit").mkdir()
    (tmp_path / "unit" / "b.txt").write_text(FILE, encoding="utf-8")
    (tmp_path / "unit" / "a.txt").write_text("positive:a tree\nnegative:fog\n", encoding="utf-8")
    (tmp_path / "unit" / "notes.md").write_text("positive:not a prompt file\nnegative:x\n", encoding="utf-8")
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "inspire_prompts", ([str(tmp_path)], {".txt"}))
    return tmp_path


FROM_FILE = [("a fox in the snow,\nat dawn", "blurry", "fox"), ("a cat", "dark", "unit/b.txt"), ("a dog", "noisy", "dog")]


def test_load_prompts_from_file_reads_each_prompt_with_its_name(pack, prompts):
    node = pack.prompt_support.LoadPromptsFromFile
    assert "unit/b.txt" in node.INPUT_TYPES()["required"]["prompt_file"][0]
    assert node.doit("unit/b.txt", load_cap=0, start_index=0) == (FROM_FILE, 3, 0)


@pytest.mark.parametrize("start_index,load_cap,expected,remaining", [
    (1, 0, FROM_FILE[1:], 0),
    (0, 2, FROM_FILE[:2], 1),
    (-1, 0, FROM_FILE[2:], 0),
    (1, 1, FROM_FILE[1:2], 1),
])
def test_load_prompts_from_file_loads_the_slice_asked_for(pack, prompts, start_index, load_cap, expected, remaining):
    node = pack.prompt_support.LoadPromptsFromFile
    assert node.doit("unit/b.txt", load_cap=load_cap, start_index=start_index) == (expected, 3, remaining)


def test_load_prompts_from_file_takes_text_data_in_place_of_the_file(pack, prompts):
    node = pack.prompt_support.LoadPromptsFromFile
    assert node.doit("unit/b.txt", text_data_opt="positive:given\nnegative:none\n", load_cap=0, start_index=0) == ([("given", "none", "unit/b.txt")], 1, 0)


def test_load_prompts_from_dir_reads_the_text_files_in_name_order(pack, prompts):
    node = pack.prompt_support.LoadPromptsFromDir
    assert "unit" in node.INPUT_TYPES()["required"]["prompt_dir"][0]
    loaded, count, _ = node.doit("unit", load_cap=0, start_index=0)
    assert loaded == [("a tree", "fog", "a.txt"), FROM_FILE[0], (FROM_FILE[1][0], FROM_FILE[1][1], "b.txt"), FROM_FILE[2]]
    assert count == 4


def test_load_prompts_from_dir_names_a_prompt_without_name_by_its_file_in_the_folder(pack, prompts, tmp_path):
    (prompts / "unit" / "birds").mkdir()
    (prompts / "unit" / "birds" / "c.txt").write_text("positive:a bird\nnegative:rain\n", encoding="utf-8")
    loaded, _, _ = pack.prompt_support.LoadPromptsFromDir.doit("unit", load_cap=0, start_index=0)
    names = [prompt[2] for prompt in loaded]
    assert names == ["a.txt", "fox", "b.txt", "dog", os.path.join("birds", "c.txt")]
    for name in names:
        pack.folder_paths.get_save_image_path(name, str(tmp_path / "output"), 8, 8)


def test_load_prompts_from_dir_with_reload_on_changes_only_when_a_file_changes(pack, prompts):
    node = pack.prompt_support.LoadPromptsFromDir
    unchanged = node.IS_CHANGED("unit", reload=True)
    assert node.IS_CHANGED("unit", reload=True) == unchanged
    (prompts / "unit" / "a.txt").write_text("positive:a rock\nnegative:fog\n", encoding="utf-8")
    assert node.IS_CHANGED("unit", reload=True) != unchanged


def test_load_prompts_from_dir_gives_remaining_count_as_a_number(pack, prompts):
    node = pack.prompt_support.LoadPromptsFromDir
    assert node.doit("unit", load_cap=3, start_index=0)[1:] == (4, 1)
    remaining = node.doit("unit", load_cap=0, start_index=0)[2]
    assert (remaining, type(remaining)) == (0, int)


@pytest.mark.parametrize("index,expected", [(0, FROM_FILE[0]), (2, FROM_FILE[2]), (9, FROM_FILE[2])])
def test_load_single_prompt_picks_one_by_index_and_the_last_beyond_the_end(pack, prompts, index, expected):
    assert pack.prompt_support.LoadSinglePromptFromFile.doit("unit/b.txt", index) == ([expected],)


@pytest.mark.parametrize("ending", ["---", "---\n", "  ---  \n\n"], ids=["without a line end", "with a line end", "with spaces and an empty line"])
def test_a_separator_line_at_the_end_of_the_file_ends_the_last_prompt(pack, prompts, caplog, ending):
    (prompts / "unit" / "end.txt").write_text(FILE + ending, encoding="utf-8")
    (prompts / "end").mkdir()
    (prompts / "end" / "end.txt").write_text(FILE + ending, encoding="utf-8")
    expected = [prompt[:2] for prompt in FROM_FILE]

    with caplog.at_level(logging.WARNING):
        loaded, count, _ = pack.prompt_support.LoadPromptsFromFile.doit("unit/end.txt", load_cap=0, start_index=0)
        assert ([prompt[:2] for prompt in loaded], count) == (expected, 3)
        loaded, count, _ = pack.prompt_support.LoadPromptsFromDir.doit("end", load_cap=0, start_index=0)
        assert ([prompt[:2] for prompt in loaded], count) == (expected, 3)
        for index in (2, 3, 9):
            assert pack.prompt_support.LoadSinglePromptFromFile.doit("unit/end.txt", index) == ([FROM_FILE[2]],)
    assert caplog.messages == []


HAND_WRITTEN = [
    ("a block without a negative", "positive:a cat\nnegative:dark\n---\npositive:a dog\n---\npositive:a bird\nnegative:noisy\n",
     [("a cat", "dark"), ("a dog", ""), ("a bird", "noisy")]),
    ("a block without a positive", "negative:dark\n---\npositive:a dog\nnegative:noisy\n", [("", "dark"), ("a dog", "noisy")]),
    ("a byte order mark", "\ufeffpositive:a cat\nnegative:dark\n---\npositive:a dog\nnegative:noisy\n", [("a cat", "dark"), ("a dog", "noisy")]),
    ("an empty first line", "\npositive:a cat\nnegative:dark\n---\npositive:a dog\nnegative:noisy\n", [("a cat", "dark"), ("a dog", "noisy")]),
    ("capital letters in the keys", "Positive:a cat\nNegative:dark\n---\nPOSITIVE:a dog\nNEGATIVE:noisy\n", [("a cat", "dark"), ("a dog", "noisy")]),
    ("a separator line at the end", "positive:a cat\nnegative:dark\n---\npositive:a dog\nnegative:noisy\n---", [("a cat", "dark"), ("a dog", "noisy")]),
    ("// lines above the first key", "// 1\n// c:/imagefolder\npositive:a cat\nnegative:dark\n-----\n// 2\n// c:/imagefolder\npositive:a dog\nnegative:noisy\n-----",
     [("a cat", "dark"), ("a dog", "noisy")]),
    ("# lines above the first key, indented and with empty lines", "# animals\n\n  # 1\n\npositive:a cat\nnegative:dark\n---\n#2\nnegative:noisy\npositive:a dog\n",
     [("a cat", "dark"), ("a dog", "noisy")]),
    ("a # in front of the first key, which leaves out that key only", "# positive:a cat\nnegative:dark\n---\npositive:a dog\nnegative:noisy\n", [("", "dark"), ("a dog", "noisy")]),
    ("# and // lines below a key and a # right after a key, kept as text", "positive:a cat\n# 1\n// soft light\nnegative:dark\n---\npositive:# a dog\nnegative:noisy\n// 2\n",
     [("a cat\n# 1\n// soft light", "dark"), ("# a dog", "noisy\n// 2")]),
    ("a key in a # or // line below a key, read as that key", "positive:a cat\n# negative:dark\n---\npositive:a dog\n// name:dog\nnegative:noisy\n",
     [("a cat\n#", "dark"), ("a dog\n//", "noisy")]),
]


@pytest.mark.parametrize("text,expected", [case[1:] for case in HAND_WRITTEN], ids=[case[0] for case in HAND_WRITTEN])
def test_the_prompt_loaders_read_a_file_written_by_hand(pack, prompts, text, expected):
    (prompts / "unit" / "hand.txt").write_text(text, encoding="utf-8")
    (prompts / "hand").mkdir()
    (prompts / "hand" / "hand.txt").write_text(text, encoding="utf-8")

    loaded, count, _ = pack.prompt_support.LoadPromptsFromFile.doit("unit/hand.txt", load_cap=0, start_index=0)
    assert ([prompt[:2] for prompt in loaded], count) == (expected, len(expected))

    loaded, count, _ = pack.prompt_support.LoadPromptsFromDir.doit("hand", load_cap=0, start_index=0)
    assert ([prompt[:2] for prompt in loaded], count) == (expected, len(expected))

    for index, prompt in enumerate(expected):
        assert pack.prompt_support.LoadSinglePromptFromFile.doit("unit/hand.txt", index)[0][0][:2] == prompt


def test_comment_lines_above_the_first_key_give_no_name_and_no_log_line(pack, prompts, caplog):
    (prompts / "unit" / "memo.txt").write_text("// 1\n# name:folder\npositive:a cat\n---\n// 2\nname:dog\npositive:a dog\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        loaded, _, _ = pack.prompt_support.LoadPromptsFromFile.doit("unit/memo.txt", load_cap=0, start_index=0)
    assert loaded == [("a cat", "", "unit/memo.txt"), ("a dog", "", "dog")]
    assert caplog.messages == []


@pytest.mark.parametrize("block", ["# positive:a cat\n# negative:dark", "cats\npositive:a cat\nnegative:dark"], ids=["# in front of every line", "a line without # or // above the first key"])
def test_a_block_that_is_not_in_the_prompt_form_is_skipped_with_a_log_line_that_names_the_file(pack, prompts, caplog, block):
    (prompts / "unit" / "skip.txt").write_text(block + "\n---\npositive:a dog\nnegative:noisy\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        loaded, count, _ = pack.prompt_support.LoadPromptsFromFile.doit("unit/skip.txt", load_cap=0, start_index=0)
    assert (loaded, count) == ([("a dog", "noisy", "unit/skip.txt")], 1)
    assert len(caplog.messages) == 1 and "unit/skip.txt" in caplog.messages[0]


def test_the_prompt_loaders_say_which_file_holds_no_prompt(pack, prompts):
    (prompts / "unit" / "lines.txt").write_text("a cat\na dog\na bird\n", encoding="utf-8")
    (prompts / "lines").mkdir()
    (prompts / "lines" / "lines.txt").write_text("a cat\na dog\na bird\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unit/lines.txt"):
        pack.prompt_support.LoadPromptsFromFile.doit("unit/lines.txt", load_cap=0, start_index=0)
    with pytest.raises(ValueError, match="unit/lines.txt"):
        pack.prompt_support.LoadSinglePromptFromFile.doit("unit/lines.txt", 0)
    with pytest.raises(ValueError, match="lines"):
        pack.prompt_support.LoadPromptsFromDir.doit("lines", load_cap=0, start_index=0)


def test_unzip_gives_back_what_zip_was_given(pack, run):
    zipped = run(pack.prompt_support.ZipPrompt, positive=["a fox", "a cat"], negative=["blurry", "dark"], name_opt=["fox", "cat"])
    assert run(pack.prompt_support.UnzipPrompt, zipped_prompt=zipped[0]) == [["a fox", "a cat"], ["blurry", "dark"], ["fox", "cat"]]
    assert pack.prompt_support.ZipPrompt().doit("a fox", "blurry") == (("a fox", "blurry", ""),)


def picture(path, prompt):
    info = PngInfo()
    info.add_text("prompt", json.dumps(prompt))
    info.add_text("workflow", json.dumps({"nodes": []}))
    Image.new("RGB", (8, 8)).save(path, pnginfo=info)


def test_prompt_extractor_lists_the_text_inputs_of_the_prompt_in_the_picture(pack, tmp_path, monkeypatch):
    monkeypatch.setattr(pack.folder_paths, "input_directory", str(tmp_path))
    picture(tmp_path / "unit-extract.png", {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["4", 1]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]}},
        "4": {"class_type": "unit node of a pack that is not installed", "inputs": {"text": "x"}},
    })
    pack.prompt_support.PromptExtractor().doit("unit-extract.png", "6.text", "7.text", "", "12")
    assert pack.prompt_server.sent == [("inspire-node-feedback", {
        "node_id": "12", "widget_name": "info", "type": "text",
        "data": "6.text [CLIPTextEncode] ==> a fox\n7.text [CLIPTextEncode] ==> blurry\n"})]


def test_prompt_extractor_says_so_when_the_picture_holds_no_prompt(pack, tmp_path, monkeypatch):
    monkeypatch.setattr(pack.folder_paths, "input_directory", str(tmp_path))
    Image.new("RGB", (8, 8)).save(tmp_path / "unit-plain.png")
    assert pack.prompt_support.PromptExtractor().doit("unit-plain.png", "6.text", "7.text", "", "12") == ("", "")
    assert pack.prompt_server.sent[0][1]["data"] == "There is no prompt information within the image."


def test_prompt_extractor_gives_texts_that_clip_text_encode_takes(pack, tmp_path, monkeypatch):
    import comfy.sd1_clip
    import nodes
    monkeypatch.setattr(pack.folder_paths, "input_directory", str(tmp_path))
    picture(tmp_path / "unit-extract.png", {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["4", 1]}},
    })
    positive, negative = pack.prompt_support.PromptExtractor().doit("unit-extract.png", "6.text", "7.text", "", "12")
    assert (positive, negative) == ("a fox", "blurry")
    tokenizer = comfy.sd1_clip.SD1Tokenizer()
    clip = SimpleNamespace(tokenize=tokenizer.tokenize_with_weights, encode_from_tokens_scheduled=lambda tokens: tokens)
    assert nodes.CLIPTextEncode().encode(clip, positive) == (tokenizer.tokenize_with_weights("a fox"),)


def test_prompt_extractor_gives_an_empty_text_for_a_linked_text_and_an_unknown_id(pack, tmp_path, monkeypatch):
    monkeypatch.setattr(pack.folder_paths, "input_directory", str(tmp_path))
    picture(tmp_path / "unit-linked.png", {"8": {"class_type": "CLIPTextEncode", "inputs": {"text": ["12", 0], "clip": ["4", 1]}}})
    assert pack.prompt_support.PromptExtractor().doit("unit-linked.png", "8.text", "9.text", "", "12") == ("", "")
    assert pack.prompt_server.sent[0][1]["data"] == "8.text [CLIPTextEncode] ==> ['12', 0]\n"


def prompt_pictures(folder, texts):
    folder.mkdir()
    for name, text in texts.items():
        picture(folder / name, {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["4", 1]}},
                                "7": {"class_type": "CLIPTextEncode", "inputs": {"text": f"not {text}", "clip": ["4", 1]}}})


def test_prompt_extractor_from_dir_gives_the_texts_of_each_picture_of_a_folder(pack, tmp_path):
    prompt_pictures(tmp_path / "pictures", {"unit-1.png": "a cat", "unit-0.png": "a fox"})

    result = pack.prompt_support.PromptExtractorFromDir().doit(str(tmp_path / "pictures"), 0, 0, False, "Alphabetical (ASC)", "6.text", "7.text", "", "12")

    assert result == (["a fox", "a cat"], ["not a fox", "not a cat"])
    assert pack.prompt_server.sent == [("inspire-node-feedback", {"node_id": "12", "widget_name": "info", "type": "text", "data": (
        "unit-0.png\n6.text [CLIPTextEncode] ==> a fox\n7.text [CLIPTextEncode] ==> not a fox\n\n"
        "unit-1.png\n6.text [CLIPTextEncode] ==> a cat\n7.text [CLIPTextEncode] ==> not a cat\n\n")})]


@pytest.mark.parametrize("settings", [(0, 0, "Alphabetical (ASC)"), (0, 0, "Alphabetical (DESC)"), (2, 1, "Numerical (ASC)"), (1, 3, "Numerical (DESC)")])
def test_prompt_extractor_from_dir_lines_up_with_load_image_list_from_dir(pack, tmp_path, settings):
    folder = tmp_path / "pictures"
    prompt_pictures(folder, {f"unit-{i}.png": f"picture {i}" for i in range(4)})
    Image.new("RGB", (8, 8)).save(folder / "unit-9.png")
    (folder / "notes.txt").write_text("a fox", encoding="utf-8")
    (folder / "unit-5.png").mkdir()
    cap, start, sort_method = settings

    positive, negative = pack.prompt_support.PromptExtractorFromDir().doit(str(folder), cap, start, False, sort_method, "6.text", "7.text", "", "12")
    _, _, paths = pack.image_util.LoadImagesFromDirList().load_images(str(folder), cap, start, sort_method=sort_method)

    names = {f"unit-{i}.png": f"picture {i}" for i in range(4)}
    assert positive == [names.get(os.path.basename(path), "") for path in paths]
    assert len(negative) == len(paths) > 0


def test_prompt_extractor_from_dir_gives_a_list_that_runs_the_next_node_for_each_picture(pack, comfyui, tmp_path):
    prompt_pictures(tmp_path / "pictures", {"unit-0.png": "a fox", "unit-1.png": "a cat"})
    prompt = {
        "1": {"class_type": "PromptExtractorFromDir //Inspire", "inputs": {
            "directory": str(tmp_path / "pictures"), "image_load_cap": 0, "start_index": 0, "load_always": False, "sort_method": "Alphabetical (ASC)",
            "positive_id": "6.text", "negative_id": "7.text", "info": ""}},
        "2": {"class_type": "CacheBackendDataList //Inspire", "inputs": {"key": "unit prompts", "tag": "text", "data": ["1", 0]}},
    }
    assert comfyui.validate(prompt)
    comfyui.execute(prompt, ["2"])
    assert pack.backend_support.cache["unit prompts"][1][1] == ["a fox", "a cat"]


def test_prompt_extractor_from_dir_reads_the_folder_again_only_with_load_always(pack):
    changed = pack.prompt_support.PromptExtractorFromDir.IS_CHANGED
    settings = dict(directory="pictures", image_load_cap=0, start_index=0, sort_method="None", positive_id="6.text", negative_id="7.text", info="")
    assert changed(load_always=False, **settings) == changed(load_always=False, **settings)
    assert changed(load_always=True, **settings) != changed(load_always=True, **settings)


def test_prompt_extractor_from_dir_names_a_folder_that_is_missing_or_empty(pack, tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        pack.prompt_support.PromptExtractorFromDir().doit(str(tmp_path / "missing"), 0, 0, False, "None", "6.text", "7.text", "", "12")
    with pytest.raises(FileNotFoundError, match="No files"):
        pack.prompt_support.PromptExtractorFromDir().doit(str(tmp_path), 0, 0, False, "None", "6.text", "7.text", "", "12")


def test_seed_logger_reports_its_seed_and_leaves_the_box_to_the_page(pack):
    pack.prompt_support.SeedLogger().doit(seed=103, seeds="101\n", limit=5, unique_id="7")
    assert pack.prompt_server.sent == [("inspire-seed-logger", {"node_id": "7", "seed": 103, "limit": 5})]
