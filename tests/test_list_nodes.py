import pytest
import torch
from PIL import Image

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]


@pytest.mark.parametrize("start,stop,step,limit,ensure_end,expected", [
    (0.0, 1.0, 0.25, 100, True, [0.0, 0.25, 0.5, 0.75, 1.0]),
    (0.0, 1.0, 0.3, 100, True, [0.0, 0.3, 0.6, 0.9, 1.0]),
    (0.0, 1.0, 0.3, 100, False, [0.0, 0.3, 0.6, 0.9]),
    (1.0, 0.0, 0.25, 100, True, [1.0, 0.75, 0.5, 0.25, 0.0]),
    (0.0, 1.0, 0.25, 3, True, [0.0, 0.25, 1.0]),
    (0.0, 1.0, 0.25, 3, False, [0.0, 0.25, 0.5]),
    (0.5, 0.5, 0.1, 100, True, [0.5]),
    (0.0, 1.0, 0.0, 100, True, [0.0]),
    (0.0, 1.0, 0.3, 5, True, [0.0, 0.3, 0.6, 0.9, 1.0]),
    (1.0, 0.0, 0.3, 8, True, [1.0, 0.7, 0.4, 0.1, 0.0]),
    (1.0, 0.0, 0.3, 100, False, [1.0, 0.7, 0.4, 0.1]),
    (1.0, 0.0, 0.25, 3, True, [1.0, 0.75, 0.0]),
    (1.0, 0.0, 0.25, 3, False, [1.0, 0.75, 0.5]),
    (0.0, 1.0, 0.1, 100, True, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
    (0.0, 0.3, 0.1, 100, False, [0.0, 0.1, 0.2, 0.3]),
])
def test_float_range(pack, run, start, stop, step, limit, ensure_end, expected):
    (values,) = run(pack.list_nodes.FloatRange, start=[start], stop=[stop], step=[step], limit=[limit], ensure_end=[ensure_end])
    assert values == pytest.approx(expected)


def test_random_generator_for_list_draws_from_the_seed(pack):
    node = pack.prompt_support.RandomGeneratorForList()

    def values(seed):
        pack.prompt_support.counts_of_running_prompt.clear()
        return [node.doit("signal", seed, "1")[1] for _ in range(3)]

    assert values(1234) == values(1234)
    assert values(4321) != values(1234)


def test_random_generator_for_list_gives_each_item_of_a_list_a_value_of_its_own(pack, run):
    _, values = run(pack.prompt_support.RandomGeneratorForList, signal=["a", "b", "c"], seed=[1234], unique_id=["1"])
    assert len(values) == len(set(values)) == 3


class NoItems:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("ITEM_LIST",)
    FUNCTION = "make"
    CATEGORY = "unit"

    def make(self):
        return ([],)


def pictures(folder):
    for index, color in enumerate(COLORS):
        Image.new("RGB", (8, 8), color).save(folder / f"unit-{index}.png")


def loop(folder, initial=None, drop=False):
    prompt = {
        "1": {"class_type": "LoadImageListFromDir //Inspire", "inputs": {"directory": str(folder), "image_load_cap": 0, "start_index": 0,
                                                                         "load_always": False, "sort_method": "Alphabetical (ASC)"}},
        "2": {"class_type": "WorklistToItemList //Inspire", "inputs": {"item": ["1", 0]}},
        "3": {"class_type": "ForeachListBegin //Inspire", "inputs": {"item_list": ["2", 0]}},
        "4": {"class_type": "ImageBatch", "inputs": {"image1": ["3", 3], "image2": ["3", 2]}},
        "5": {"class_type": "ForeachListEnd //Inspire", "inputs": {"flow_control": ["3", 0], "remained_list": ["3", 1], "intermediate_output": ["4", 0]}},
        "6": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit loop", "tag": "image", "data": ["5", 0]}},
    }
    if initial is not None:
        prompt["7"] = {"class_type": "EmptyImage", "inputs": {"width": 8, "height": 8, "batch_size": 1, "color": initial}}
        prompt["3"]["inputs"]["initial_input"] = ["7", 0]
    if drop:
        prompt["8"] = {"class_type": "DropItems //Inspire", "inputs": {"item_list": ["3", 1]}}
        prompt["5"]["inputs"]["remained_list"] = ["8", 0]
    return prompt


def colors(images):
    return [tuple(round(float(value) * 255) for value in image[0, 0]) for image in images]


def test_foreach_list_without_initial_input_starts_from_the_first_item(pack, comfyui, tmp_path):
    pictures(tmp_path)
    comfyui.execute(loop(tmp_path), ["6"])
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == COLORS


def test_foreach_list_with_initial_input_runs_once_for_every_item(pack, comfyui, tmp_path):
    pictures(tmp_path)
    comfyui.execute(loop(tmp_path, initial=0xFFFFFF), ["6"])
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == [(255, 255, 255)] + COLORS


def test_foreach_list_of_one_item_without_initial_input_gives_that_item_and_runs_nothing_inside(pack, comfyui, tmp_path):
    Image.new("RGB", (8, 8), COLORS[0]).save(tmp_path / "unit-0.png")
    prompt = loop(tmp_path)
    prompt["9"] = {"class_type": "PreviewImage", "inputs": {"images": ["3", 2]}}
    comfyui.execute(prompt, ["6", "9"])
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == COLORS[:1]
    assert [event for event, _ in pack.prompt_server.sent if event == "inspire/update_status"] == []


def test_foreach_list_without_items_gives_its_initial_input(pack, comfyui, monkeypatch):
    import nodes
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitNoItems", NoItems)
    prompt = loop("unused", initial=0xFFFFFF)
    del prompt["1"]
    prompt["2"] = {"class_type": "UnitNoItems", "inputs": {}}
    comfyui.execute(prompt, ["6"])
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == [(255, 255, 255)]


def test_drop_items_ends_the_loop_after_the_current_item(pack, comfyui, tmp_path):
    pictures(tmp_path)
    comfyui.execute(loop(tmp_path, drop=True), ["6"])
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == COLORS[:2]


@pytest.mark.parametrize("drop,badges", [(False, ["1/3 steps", "2/3 steps", "3/3 steps"]), (True, ["1/3 steps"])], ids=["to-the-end", "drop-items"])
def test_the_badge_of_foreach_list_counts_the_turns_that_ran(pack, comfyui, tmp_path, drop, badges):
    pictures(tmp_path)
    comfyui.execute(loop(tmp_path, initial=0xFFFFFF, drop=drop), ["6"])
    assert [data["text"] for event, data in pack.prompt_server.sent if event == "inspire/update_status"] == badges


def test_two_loops_on_one_item_list_each_report_their_own_progress(pack, comfyui, tmp_path):
    pictures(tmp_path)
    prompt = loop(tmp_path)
    prompt.update({
        "13": {"class_type": "ForeachListBegin //Inspire", "inputs": {"item_list": ["2", 0]}},
        "14": {"class_type": "ImageBatch", "inputs": {"image1": ["13", 3], "image2": ["13", 2]}},
        "15": {"class_type": "ForeachListEnd //Inspire", "inputs": {"flow_control": ["13", 0], "remained_list": ["13", 1], "intermediate_output": ["14", 0]}},
        "16": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit second loop", "tag": "image", "data": ["15", 0]}},
    })
    comfyui.execute(prompt, ["6", "16"])
    assert colors(pack.backend_support.cache["unit second loop"][1][1]) == COLORS
    assert {data["node"] for event, data in pack.prompt_server.sent if event == "inspire/update_status"} == {"5", "15"}


def test_a_loop_that_no_page_queued_runs_and_reports_its_progress_to_no_page(pack, comfyui, tmp_path):
    pictures(tmp_path)
    comfyui.execute(loop(tmp_path), ["6"], client_id=None)
    assert colors(pack.backend_support.cache["unit loop"][1][1]) == COLORS
    assert [event for event, _ in pack.prompt_server.sent if event == "inspire/update_status"] == []


class Pair:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("*",), "index": ("INT", {"default": 0})}}

    RETURN_TYPES = ("*",)
    FUNCTION = "make"
    CATEGORY = "unit"

    def make(self, name, index):
        return ([str(name), index],)


def test_foreach_list_carries_a_value_that_looks_like_a_node_link(pack, comfyui, monkeypatch):
    import nodes
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitPair", Pair)
    prompt = {
        "1": {"class_type": "FloatRange //Inspire", "inputs": {"start": 0.0, "stop": 3.0, "step": 1.0, "limit": 100, "ensure_end": False}},
        "2": {"class_type": "WorklistToItemList //Inspire", "inputs": {"item": ["1", 0]}},
        "3": {"class_type": "ForeachListBegin //Inspire", "inputs": {"item_list": ["2", 0]}},
        "4": {"class_type": "UnitPair", "inputs": {"name": ["3", 2], "index": 7}},
        "5": {"class_type": "ForeachListEnd //Inspire", "inputs": {"flow_control": ["3", 0], "remained_list": ["3", 1], "intermediate_output": ["4", 0]}},
        "6": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit pair", "tag": "unit", "data": ["5", 0]}},
    }
    comfyui.execute(prompt, ["6"])
    assert pack.backend_support.cache["unit pair"] == ("unit", (False, ["3.0", 7]))


def images(count):
    return [torch.full((1, 4, 4, 3), index / 10) for index in range(count)]


def test_bind_fills_missing_prompts_with_the_default(pack, run):
    prompts = [("a fox", "blurry", "first"), ("a cat", "dark", "second")]
    out = run(pack.prompt_support.BindImageListPromptList, images=images(3), zipped_prompts=prompts,
              default_positive=["a dog"], default_negative=["noisy"])
    assert [image[0, 0, 0, 0].item() for image in out[0]] == pytest.approx([0.0, 0.1, 0.2])
    assert out[1:3] == [["a fox", "a cat", "a dog"], ["blurry", "dark", "noisy"]]


def test_bind_gives_a_label_for_each_image_and_the_next_node_can_take_it(pack, run, comfyui):
    prompts = [("a fox", "blurry", "first"), ("a cat", "dark", "second")]
    out = run(pack.prompt_support.BindImageListPromptList, images=images(3), zipped_prompts=prompts,
              default_positive=["a dog"], default_negative=["noisy"])
    assert out[3] == ["first", "second", "default"]

    comfyui.execute({
        "1": {"class_type": "EmptyImage", "inputs": {"width": 8, "height": 8, "batch_size": 1, "color": 0}},
        "2": {"class_type": "ZipPrompt //Inspire", "inputs": {"positive": "a fox", "negative": "blurry", "name_opt": "first"}},
        "3": {"class_type": "BindImageListPromptList //Inspire",
              "inputs": {"images": ["1", 0], "zipped_prompts": ["2", 0], "default_positive": "", "default_negative": ""}},
        "4": {"class_type": "ZipPrompt //Inspire", "inputs": {"positive": ["3", 1], "negative": ["3", 2], "name_opt": ["3", 3]}},
    }, ["4"])


def test_bind_leaves_out_prompts_beyond_the_images(pack, run):
    prompts = [("a fox", "blurry", "first"), ("a cat", "dark", "second"), ("a dog", "noisy", "third")]
    out = run(pack.prompt_support.BindImageListPromptList, images=images(2), zipped_prompts=prompts,
              default_positive=[""], default_negative=[""])
    assert len(out[0]) == 2
    assert out[1:3] == [["a fox", "a cat"], ["blurry", "dark"]]
