import copy
import itertools
import math
import re
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from test_lora_block_weight import HOOK_VECTOR, OUTSIDE, SD15_BLOCKS_IN_VECTOR_ORDER, SIZE, assert_same_weights, make_lbw, saved_lora, tiny_models
from test_prompt_handlers import events


def color_image():
    image = torch.zeros(1, 2, 16, 3)
    image[0, :, 0:4] = torch.tensor([1.0, 0.0, 0.0])
    image[0, :, 4:8] = torch.tensor([0.0, 1.0, 0.0])
    image[0, :, 8:12] = 1.0
    return image


def columns(*spans, width=16, height=2):
    mask = torch.zeros(1, height, width)
    for start, stop, value in spans:
        mask[:, :, start:stop] = value
    return mask


def test_color_to_mask_refuses_what_is_not_a_color(pack):
    with pytest.raises(Exception, match="Invalid mask_color"):
        pack.regional_nodes.color_to_mask(color_image(), "#XYZ")


@pytest.mark.parametrize("method,expected", [
    ("override", columns((0, 4, 1.0), (4, 8, 0.5), (8, 12, 0.1), (12, 16, 0.2))),
    ("max", columns((0, 4, 1.0), (4, 8, 0.5), (8, 16, 0.2))),
    ("sum", columns((0, 4, 1.0), (4, 8, 0.7), (8, 12, 0.3), (12, 16, 0.2))),
])
def test_color_mask_to_depth_mask_flattens_the_layers_over_the_base_value(pack, method, expected):
    spec = "#FF0000:1.0\n#00FF00:0.5\n#FFFFFF:0.1"
    (mask,) = pack.regional_nodes.ColorMaskToDepthMask().doit(color_image(), spec, 0.2, 0, method)
    torch.testing.assert_close(mask, expected)


@pytest.mark.parametrize("spec", ["#FF0000:1.0", "#ff0000:1.0", "  #FF0000:1.0  ", "a note:1\n#ff0000:1.0"])
def test_color_mask_to_depth_mask_reads_a_layer_in_either_case_or_indented(pack, spec):
    (mask,) = pack.regional_nodes.ColorMaskToDepthMask().doit(color_image(), spec, 0.2, 0, "max")
    torch.testing.assert_close(mask, columns((0, 4, 1.0), (4, 16, 0.2)))


@pytest.mark.parametrize("line", ["red:1.0", "#FF0000 1.0", "#FF0000:.5"])
def test_color_mask_to_depth_mask_names_a_line_of_spec_it_skips_in_the_log(pack, caplog, line):
    with caplog.at_level("WARNING"):
        (mask,) = pack.regional_nodes.ColorMaskToDepthMask().doit(color_image(), f"#00FF00:0.5\n{line}\n", 0.2, 0, "max")
    torch.testing.assert_close(mask, columns((0, 4, 0.2), (4, 8, 0.5), (8, 16, 0.2)))
    assert [record.getMessage() for record in caplog.records] == [f"[Inspire Pack] Color Mask To Depth Mask: skipped '{line}' of spec, which is not '#RRGGBB:value'."]


def test_color_mask_to_depth_mask_logs_nothing_for_its_layers_and_empty_lines(pack, caplog):
    with caplog.at_level("WARNING"):
        pack.regional_nodes.ColorMaskToDepthMask().doit(color_image(), "\n#FF0000:1.0\n\n  #00ff00:0.5  \n", 0.2, 0, "max")
    assert caplog.records == []


def test_color_mask_to_depth_mask_override_lets_an_upper_layer_win(pack):
    image = color_image()
    (mask,) = pack.regional_nodes.ColorMaskToDepthMask().doit(image, "#FFFFFF:0.3\n#FFFFFF:0.9", 0.0, 0, "override")
    torch.testing.assert_close(mask, columns((8, 12, 0.9)))


def test_color_mask_to_depth_mask_dilates_each_layer(pack):
    (mask,) = pack.regional_nodes.ColorMaskToDepthMask().doit(color_image(), "#FF0000:1.0\n#00FF00:0.5", 0.0, 1, "override")
    torch.testing.assert_close(mask, columns((0, 3, 1.0), (3, 9, 0.5)))


def noise():
    return torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1))


def variation(seed):
    return torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(seed))


def test_regional_seed_explorer_varies_the_noise_inside_the_mask_only(pack):
    mask = torch.zeros(1, 64, 64)
    mask[:, :, :32] = 1.0
    start = noise()
    (out,) = pack.regional_nodes.RegionalSeedExplorerMask.doit(mask, start.clone(), "", True, 9, 1.0, "CPU")
    torch.testing.assert_close(out[..., :4], variation(9)[..., :4])
    assert torch.equal(out[..., 4:], start[..., 4:])
    (half,) = pack.regional_nodes.RegionalSeedExplorerMask.doit(mask, start.clone(), "9:0.3", False, 0, 0.0, "CPU")
    assert not torch.allclose(half[..., :4], start[..., :4]) and torch.equal(half[..., 4:], start[..., 4:])


def test_regional_seed_explorer_mixes_the_variation_in_by_the_value_of_the_mask(pack):
    start = noise()
    (out,) = pack.regional_nodes.RegionalSeedExplorerMask.doit(torch.full((1, 64, 64), 0.5), start.clone(), "", True, 9, 1.0, "CPU")
    torch.testing.assert_close(out, 0.5 * variation(9) + 0.5 * start)


def test_regional_seed_explorer_by_color_mask_varies_the_region_of_its_color(pack):
    image = torch.zeros(1, 64, 64, 3)
    image[0, :, 32:] = 1.0
    start = noise()
    out, mask = pack.regional_nodes.RegionalSeedExplorerColorMask.doit(image, "#FFFFFF", start.clone(), "", True, 9, 1.0, "CPU")
    assert mask.shape == (1, 64, 64) and bool(mask[0, :, 32:].all()) and not mask[0, :, :32].any()
    torch.testing.assert_close(out[..., 4:], variation(9)[..., 4:])
    assert torch.equal(out[..., :4], start[..., :4])


def test_regional_seed_explorer_names_an_entry_without_a_strength_in_the_log(pack, caplog):
    start = noise()
    (out,) = pack.regional_nodes.RegionalSeedExplorerMask.doit(torch.ones(1, 64, 64), start.clone(), "7, 9:1.0", False, 0, 0.0, "CPU")
    torch.testing.assert_close(out, variation(9))
    assert [record.getMessage() for record in caplog.records] == ["[Inspire Pack] Seed Explorer: skipped '7' of seed_prompt. A variation needs a strength: write it as 'seed:strength', such as '8:0.1'."]


@pytest.mark.parametrize("node", ["RegionalSeedExplorerMask", "RegionalSeedExplorerColorMask"])
def test_a_regional_seed_explorer_that_cannot_vary_the_noise_names_itself_and_passes_the_noise_on(pack, monkeypatch, caplog, node):
    def fail(*args, **kwargs):
        raise RuntimeError("unit")
    monkeypatch.setattr(pack.prompt_support.SeedExplorer, "apply_variation", fail)
    start = noise()
    if node == "RegionalSeedExplorerMask":
        (out,) = pack.regional_nodes.RegionalSeedExplorerMask.doit(torch.ones(1, 64, 64), start.clone(), "", True, 9, 1.0, "CPU")
    else:
        out, _ = pack.regional_nodes.RegionalSeedExplorerColorMask.doit(torch.ones(1, 64, 64, 3), "#FFFFFF", start.clone(), "", True, 9, 1.0, "CPU")
    assert torch.equal(out, start)
    assert [record.getMessage() for record in caplog.records] == [f"[Inspire Pack] IGNORED: {node} is failed."]


def denoise_a_step(patched, cfg):
    import comfy.conds
    import comfy.samplers
    asked = []

    def apply_model(x, t, value, transformer_options):
        asked.extend(value.flatten().tolist())
        return value.expand_as(x)

    def prompt(value):
        return [{"model_conds": {"value": comfy.conds.CONDRegular(torch.full((1, 1, 1, 1), value))}, "uuid": None}]
    model = SimpleNamespace(apply_model=apply_model, memory_required=lambda *args, **kwargs: 0, current_patcher=patched)
    negative, positive = prompt(0.5), prompt(2.0)
    out = comfy.samplers.sampling_function(model, torch.zeros(1, 4, 4, 4), torch.ones(1), negative, positive, cfg, patched.model_options)
    return out, sorted(asked)


@pytest.mark.parametrize("cfg", [7.0, 1.0])
@pytest.mark.parametrize("values", [(1.0, 0.5, 0.0, 0.0), (1.0, 1.0, 0.5, 0.5), (1.0, 1.0, 1.5, 1.5)], ids=["1, 0.5 and 0", "1 and 0.5", "1 and 1.5"])
def test_regional_cfg_denoises_each_part_of_the_mask_at_the_cfg_times_its_value(pack, values, cfg):
    model = model_patcher()
    mask = torch.tensor(values).repeat_interleave(4).expand(16, 16)
    (patched,) = pack.regional_nodes.RegionalCFG.doit(model, mask)
    out, _ = denoise_a_step(patched, cfg)
    assert out[0, 0, 0].tolist() == [0.5 + 1.5 * cfg * value for value in values]
    assert "sampler_cfg_function" not in model.model_options


def test_regional_cfg_with_a_mask_of_ones_leaves_a_run_at_cfg_1_without_the_negative_prompt(pack):
    (patched,) = pack.regional_nodes.RegionalCFG.doit(model_patcher(), torch.ones(16, 16))
    out, asked = denoise_a_step(patched, 1.0)
    assert out[0, 0, 0].tolist() == [2.0] * 4 and asked == [2.0]


def test_apply_regional_ipadapters_applies_each_entry_with_the_models_of_the_pipe(pack, monkeypatch):
    import nodes
    calls = []

    def stand_in(name):
        class Node:
            def apply_ipadapter(self, model, **inputs):
                calls.append((name, model, inputs))
                return (model + (name,),)
        return Node

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterAdvanced", stand_in("advanced"))
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterEmbeds", stand_in("embeds"))
    regional = pack.regional_nodes
    (by_image,) = regional.RegionalIPAdapterMask.doit("left", "picture", 0.7, 0.5, "linear", 0.1, 0.9, False, False, 1.2, "average", "negative")
    (by_embeds,) = regional.RegionalIPAdapterEncodedMask.doit("right", "embeds", 0.4, "ease in", 0.2, 0.8, False, "negative embeds")
    pipe = ("IPADAPTER", unit_model("base"), "CLIP_VISION", "INSIGHTFACE", lambda model: model)
    (model,) = regional.ApplyRegionalIPAdapters.doit(ipadapter_pipe=pipe, regional_ipadapter1=by_image, regional_ipadapter2=by_embeds)
    assert model == ("base", "advanced", "embeds")
    assert calls == [
        ("advanced", unit_model("base"), dict(ipadapter="IPADAPTER", weight=0.7, weight_type="linear", start_at=0.1, end_at=0.9, combine_embeds="average",
                                     clip_vision="CLIP_VISION", image="picture", image_negative="negative", attn_mask="left",
                                     insightface="INSIGHTFACE", weight_faceidv2=1.2)),
        ("embeds", ("base", "advanced"), dict(ipadapter="IPADAPTER", pos_embed="embeds", weight=0.4, weight_type="ease in", start_at=0.2, end_at=0.8,
                                              neg_embed="negative embeds", attn_mask="right", clip_vision="CLIP_VISION")),
    ]


def test_apply_regional_adapters_has_adapter_scope_after_its_other_inputs_and_at_model_by_default(pack):
    inputs = pack.mappings["ApplyRegionalAdapters //Inspire"].INPUT_TYPES()
    assert list(inputs["required"]) == ["model"] and list(inputs["optional"]) == ["positive", "negative", "regional_adapter1", "adapter_scope"]
    values, options = inputs["optional"]["adapter_scope"]
    assert values == ["model", "region"] and options["default"] == "model"


@pytest.mark.parametrize("scope", [{}, {"adapter_scope": "model"}, {"adapter_scope": "region"}], ids=["a prompt without adapter_scope", "model", "region"])
def test_apply_regional_adapters_applies_the_model_parts_without_a_mask_in_the_order_of_its_inputs_and_passes_the_prompts_on(pack, comfyui, monkeypatch, scope):
    import nodes

    class Model:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {}}
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "doit"

        def doit(self):
            return (unit_model("base"),)

    class Prompt:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"text": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "doit"

        def doit(self, text):
            return ([[text, {}]],)

    class Entry:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"name": ("STRING", {"default": ""})}}
        RETURN_TYPES = ("REGIONAL_ADAPTER",)
        FUNCTION = "doit"

        def doit(self, name):
            return (pack.regional_nodes.RegionalAdapter(None, apply_model=lambda model, mask: model + (name,)),)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitModel", Model)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitPrompt", Prompt)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitRegionalAdapter", Entry)
    prompt = {
        "1": {"class_type": "UnitModel", "inputs": {}},
        "2": {"class_type": "UnitRegionalAdapter", "inputs": {"name": "face of the left person"}},
        "3": {"class_type": "UnitRegionalAdapter", "inputs": {"name": "face of the right person"}},
        "4": {"class_type": "UnitRegionalAdapter", "inputs": {"name": "background"}},
        "5": {"class_type": "UnitPrompt", "inputs": {"text": "two people in a park"}},
        "6": {"class_type": "UnitPrompt", "inputs": {"text": "blurry"}},
        "7": {"class_type": "ApplyRegionalAdapters //Inspire", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "regional_adapter1": ["3", 0],
                                                                          "regional_adapter2": ["2", 0], "regional_adapter3": ["4", 0], **scope}},
    }
    for index, key in enumerate(("unit model", "unit positive", "unit negative")):
        prompt[str(8 + index)] = {"class_type": "CacheBackendData //Inspire", "inputs": {"key": key, "tag": "unit", "data": ["7", index]}}
    assert comfyui.validate(prompt)
    comfyui.execute(prompt, ["8", "9", "10"])
    cached = {key: data for key, (_, (_, data)) in pack.backend_support.cache.items()}
    assert cached == {"unit model": ("base", "face of the right person", "face of the left person", "background"),
                      "unit positive": [["two people in a park", {}]], "unit negative": [["blurry", {}]]}


def region(pack, name, mask, changes_prompt=True):
    def region_conditioning(positive, negative):
        return tuple([[c, d | {"region": name}] for c, d in prompt] for prompt in (positive, negative))
    return pack.regional_nodes.RegionalAdapter(mask, apply_model=lambda model, mask: model + (name,), region_conditioning=region_conditioning if changes_prompt else None)


def test_apply_regional_adapters_gives_each_region_its_copy_of_the_prompt_and_the_plain_prompt_where_no_such_region_lies(pack):
    left = columns((0, 24, 1.0), width=64, height=64)
    middle = columns((24, 40, 1.0), width=64, height=64)
    right_at_half_size = columns((20, 32, 1.0), width=32, height=32)
    positive, negative = [[torch.ones(1), {"text": "two people in a park"}]], [[torch.zeros(1), {"text": "blurry"}]]
    model, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), positive, negative, regional_adapter1=region(pack, "left", left), regional_adapter2=region(pack, "middle", middle, changes_prompt=False),
        regional_adapter3=region(pack, "right", right_at_half_size))
    assert model == ("base", "left", "middle", "right")
    assert [(d.get("region"), d["text"]) for _, d in positives] == [("left", "two people in a park"), ("right", "two people in a park"), (None, "two people in a park")]
    assert [d["region"] for _, d in negatives] == ["left", "right"]
    rest = positives[2][1]["mask"]
    assert rest.shape[-2:] == (64, 64)
    assert (rest[..., :24] == 0).all() and (rest[..., 24:39] == 1).all() and (rest[..., 41:] == 0).all()
    assert positive == [[torch.ones(1), {"text": "two people in a park"}]]


@pytest.mark.parametrize("right", [columns((8, 16, 1.0)), None], ids=["the other half", "no mask"])
def test_apply_regional_adapters_adds_no_plain_prompt_when_the_regions_cover_the_picture(pack, right):
    positive, negative = [[torch.ones(1), {"text": "two people in a park"}]], [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), positive, negative, regional_adapter1=region(pack, "left", columns((0, 8, 1.0))), regional_adapter2=region(pack, "right", right))
    assert [d["region"] for _, d in positives] == ["left", "right"]


def blurred(mask, kernel=9, sigma=3.0):
    offsets = torch.arange(kernel) - kernel // 2
    bell = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    bell = bell / bell.sum()
    padded = torch.nn.functional.pad(mask[None], (kernel // 2,) * 4, mode="replicate")
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(padded, bell.view(1, 1, 1, -1)), bell.view(1, 1, -1, 1))[0]


def soft_parts(*edges):
    return [blurred(columns((start, stop, 1.0), width=64, height=64)) for start, stop in zip(edges, edges[1:])]


def halves_that_leave(share):
    left = blurred(columns((0, 32, 1.0), width=64, height=64))
    return [left, (1.0 - left) * (1.0 - share)]


@pytest.mark.parametrize("parts", [soft_parts(0, 32, 64), soft_parts(0, 20, 44, 64), halves_that_leave(0.00002)],
                         ids=["two halves", "three channels of a colour map", "the rounding of a wide blur"])
def test_apply_regional_adapters_adds_no_plain_prompt_when_regions_with_soft_edges_cover_the_picture(pack, parts):
    assert all(((part > 0) & (part < 1)).any() for part in parts)
    positive, negative = [[torch.ones(1), {"text": "two people in a park"}]], [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), positive, negative, **{f"regional_adapter{i}": region(pack, f"part {i}", part) for i, part in enumerate(parts, 1)})
    assert [d.get("region") for _, d in positives] == [f"part {i}" for i in range(1, len(parts) + 1)]


def covered_but_for_one_cell():
    mask = torch.ones(1, 128, 128)
    mask[0, 5, 7] = 0.0
    return mask


@pytest.mark.parametrize("parts", [soft_parts(0, 32), soft_parts(0, 20, 44), [columns((0, 64, 254 / 255), width=64, height=64)], [covered_but_for_one_cell()],
                                   [torch.cat([torch.ones(1, 64, 64), columns((0, 32, 1.0), width=64, height=64)])]],
                         ids=["a soft edge beside an open half", "two soft regions beside an open third", "regions that leave one step of an 8 bit mask everywhere",
                              "one open cell of 128 x 128", "an open half in the second frame only"])
def test_apply_regional_adapters_gives_the_plain_prompt_what_regions_with_soft_edges_leave(pack, parts):
    positive, negative = [[torch.ones(1), {"text": "two people in a park"}]], [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), positive, negative, **{f"regional_adapter{i}": region(pack, f"part {i}", part) for i, part in enumerate(parts, 1)})
    assert [d.get("region") for _, d in positives] == [f"part {i}" for i in range(1, len(parts) + 1)] + [None]
    left = 1.0
    for part in parts:
        left = left - part
    assert torch.equal(positives[-1][1]["mask"], left.clamp(0.0, 1.0))


def test_apply_regional_adapters_copies_a_prompt_with_a_mask_of_its_own_only_where_the_regions_leave_a_part_of_that_mask(pack):
    under_the_regions, beside_the_regions = columns((0, 20, 1.0), width=64, height=64), columns((48, 64, 1.0), width=64, height=64)
    positive = [[torch.ones(1), {"text": "a fox", "mask": under_the_regions}], [torch.ones(1), {"text": "a hare", "mask": beside_the_regions}]]
    regions = {f"regional_adapter{i}": region(pack, f"part {i}", part) for i, part in enumerate(soft_parts(0, 20, 44), 1)}
    _, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, [[torch.zeros(1), {"text": "blurry"}]], **regions)
    assert [d["text"] for _, d in positives if d.get("region") is None] == ["a hare"]


def test_apply_regional_adapters_adds_no_plain_prompt_and_no_plain_negative_prompt_when_lora_regions_with_soft_edges_cover_the_picture(pack, tiny_two_loras):
    regions = {f"regional_adapter{i}": region_with_a_lora(pack, tiny_two_loras.lora, 0.8, REGION_PROMPT, part) for i, part in enumerate(soft_parts(0, 32, 64), 1)}
    _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(tiny_two_loras.model, PLAIN_PROMPT, NEGATIVE_PROMPT, **regions)
    assert ["hooks" in values for _, values in positives] == [True, True]
    assert ["hooks" in values for _, values in negatives] == [True, True]


@pytest.mark.parametrize("positive,negative", [(None, None), ([[torch.ones(1), {}]], None), (None, [[torch.ones(1), {}]])])
def test_apply_regional_adapters_names_the_entry_that_needs_both_prompts_before_it_applies_anything(pack, positive, negative):
    applied = []
    model_only = pack.regional_nodes.RegionalAdapter(None, apply_model=lambda model, mask: applied.append(model))
    copying = pack.regional_nodes.RegionalAdapter(columns((0, 8, 1.0)), apply_model=lambda model, mask: applied.append(model), region_conditioning=lambda positive, negative: (positive, negative))
    with pytest.raises(Exception, match="regional_adapter2 needs `positive` and `negative` linked, because it changes the prompt"):
        pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=model_only, regional_adapter2=copying)
    assert applied == []


@pytest.mark.parametrize("negative", [None, [[torch.ones(1), {}]]])
def test_apply_regional_adapters_names_the_entry_that_adds_to_the_prompt_when_positive_is_not_linked(pack, negative):
    applied = []
    model_only = pack.regional_nodes.RegionalAdapter(None, apply_model=lambda model, mask: applied.append(model))
    with pytest.raises(Exception, match="regional_adapter2 needs `positive` linked, because it changes the prompt"):
        pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), None, negative, regional_adapter1=model_only, regional_adapter2=adding(pack, " in a park"))
    assert applied == []


def adding(pack, words):
    def apply_conditioning(positive):
        return [[c, d | {"text": d["text"] + words}] for c, d in positive]
    return pack.regional_nodes.RegionalAdapter(None, apply_model=lambda model, mask: model + (words,), apply_conditioning=apply_conditioning)


def test_apply_regional_adapters_changes_the_prompt_in_the_order_of_its_inputs_before_it_copies_the_prompt_for_the_regions(pack):
    positive, negative = [[torch.ones(1), {"text": "two people"}]], [[torch.zeros(1), {"text": "blurry"}]]
    model, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), positive, negative, regional_adapter1=adding(pack, " in a park"), regional_adapter2=region(pack, "left", columns((0, 8, 1.0))),
        regional_adapter3=adding(pack, " at noon"))
    assert model == ("base", " in a park", "left", " at noon")
    assert [(d.get("region"), d["text"]) for _, d in positives] == [("left", "two people in a park at noon"), (None, "two people in a park at noon")]
    assert [(d["region"], d["text"]) for _, d in negatives] == [("left", "blurry")]
    assert positive == [[torch.ones(1), {"text": "two people"}]]


def test_apply_regional_adapters_returns_the_changed_prompt_when_no_entry_copies_it(pack):
    positive, negative = [[torch.ones(1), {"text": "a person"}]], [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=adding(pack, " in a park"))
    assert [d["text"] for _, d in positives] == ["a person in a park"]
    assert negatives is negative


def test_apply_regional_adapters_leaves_the_negative_prompt_of_each_region_as_its_entry_gives_it_when_no_entry_has_a_lora(pack):
    _, _, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), [[torch.ones(1), {}]], [[torch.zeros(1), {"text": "blurry"}]], regional_adapter1=region(pack, "left", columns((0, 4, 1.0))),
        regional_adapter2=region(pack, "right", columns((12, 16, 1.0))))
    assert [values for _, values in negatives] == [{"text": "blurry", "region": "left"}, {"text": "blurry", "region": "right"}]


class UnitModel(tuple):
    """A stand-in MODEL: the names of what patched it, with what our nodes use of a ModelPatcher before they hand it to another pack."""
    @property
    def model_options(self):
        return {"transformer_options": {}}

    def clone(self):
        return UnitModel(self)

    def __add__(self, other):
        return UnitModel(tuple(self) + tuple(other))


def unit_model(*names):
    return UnitModel(names)


def face_analysis(found=True):
    return SimpleNamespace(det_model=SimpleNamespace(input_size=None), get=lambda picture: ["face"] if found else [])


def faces(count):
    return [torch.full((1, 8, 8, 3), index / count) for index in range(count)]


def regional(pack, pipe, weight=1.0, start_at=0.0, end_at=1.0, **optional):
    (entry,) = pack.regional_nodes.RegionalAdapterNode.doit(pipe, weight, start_at, end_at, **optional)
    return entry


@pytest.fixture
def pulid_embeds(pack, monkeypatch):
    """A stand-in for the face tokens of PuLID (SDXL): it records the method of the pipe and the reference, and gives tokens that
    tell its calls apart."""
    calls = []

    def embeds(models, image):
        calls.append((models.method, image))
        return torch.full((1, 8, 4), float(len(calls))), torch.zeros(1, 8, 4)

    monkeypatch.setattr(pack.regional_adapters, "pulid_embeds", embeds)
    return calls


def sdxl_model():
    """A ModelPatcher with the model sampling of SDXL, enough for the patches of PuLID."""
    import comfy.model_patcher
    import comfy.model_sampling
    module = torch.nn.Linear(1, 1)
    module.model_sampling = comfy.model_sampling.ModelSamplingDiscrete()
    return comfy.model_patcher.ModelPatcher(module, torch.device("cpu"), torch.device("cpu"))


def attn2(model):
    return model.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})


class PulidLayers(dict):
    """A stand-in for the IP layers of a PuLID (SDXL) model, `to_kvs`: a face token gets the value 100 times the token plus the number
    of the layer, and every token gets the same key, so each has the same share of the attention."""
    def __missing__(self, name):
        number, kind = re.fullmatch(r"(\d+)_to_([kv])_ip", name).groups()
        scale, shift = (25.0, float(number)) if kind == "v" else (0.0, 0.0)
        return lambda tokens: torch.nn.functional.linear(tokens, torch.full((4, 4), scale), torch.full((4,), shift))


def pulid(pack, found=True):
    model = SimpleNamespace(ip_layers=SimpleNamespace(to_kvs=PulidLayers()))
    return pack.regional_adapters.PulidModels(SimpleNamespace(model=model), "EVA_CLIP", face_analysis(found))


# The cross attentions of SDXL that Apply PuLID patches, in the order of the IP layers 1, 3, 5, ... of its file.
SDXL_CROSS_ATTENTIONS = ([("input", block, i) for block, depth in ((4, 2), (5, 2), (7, 10), (8, 10)) for i in range(depth)]
                         + [("output", block, i) for block, depth in ((0, 10), (1, 10), (2, 10), (3, 2), (4, 2), (5, 2)) for i in range(depth)])
# Without PuLID the cross attention below gives 1 and 0 in turn, column by column. The share of the face that each method adds to a 1
# and to a 0: style leaves out the part that lies along the output, and fidelity keeps 5/8 of that part, the attention on the first 5 of
# the 8 face tokens.
WITHOUT_PULID = torch.tensor([1.0, 0.0]).repeat(8).reshape(1, 16, 1)
FACE_SHARES = {"fidelity": (5 / 8, 1.0), "style": (0.0, 1.0), "neutral": (1.0, 1.0)}


def cross_attention(model, key, percent):
    """The output of one cross attention of the model at `percent` of the sampling, for a picture of 2 x 8 tokens, the negative prompt first."""
    each_its_own = 100 * torch.eye(4)
    q, k, v = each_its_own.repeat(2, 4, 1), each_its_own.repeat(2, 1, 1), torch.tensor([1.0, 0.0, 1.0, 0.0]).reshape(4, 1).repeat(2, 1, 4)
    sigma = model.get_model_object("model_sampling").percent_to_sigma(percent)
    return attn2(model)[key](q, k, v, {"n_heads": 1, "cond_or_uncond": [1, 0], "original_shape": (2, 4, 4, 16), "sigmas": torch.tensor([sigma])})


def added_face(layer, call, weight, method, left=1.0, right=1.0):
    """What an entry adds with the face tokens of the given call of pulid_embeds and a mask of these values in the halves of the picture."""
    face = torch.tensor([layer, layer + 100.0 * call]).reshape(2, 1, 1)
    mask = torch.tensor([left] * 4 + [right] * 4).repeat(2).reshape(1, 16, 1)
    return weight * face * torch.tensor(FACE_SHARES[method]).repeat(8).reshape(1, 16, 1) * mask


@pytest.mark.parametrize("method", [None, "style", "neutral"])
def test_a_pulid_entry_adds_its_face_to_the_cross_attentions_of_sdxl_in_its_mask_and_range_by_the_method_of_pulid_pipe_options_or_fidelity(pack, pulid_embeds, method):
    face_a, face_b = faces(2)
    pipe_a, pipe_b = pulid(pack), pulid(pack)
    options = pack.regional_adapters.PulidPipeOptions.doit
    a = regional(pack, pipe_a if method is None else options(pipe_a, method)[0], 0.8, 0.1, 0.6, image=face_a, mask=columns((0, 8, 1.0)))
    b = regional(pack, options(pipe_b, "neutral")[0], 0.5, 0.4, 0.9, image=face_b)
    base, method = sdxl_model(), method or "fidelity"
    model, positive, negative = pack.regional_nodes.ApplyRegionalAdapters.doit(base, "positive", "negative", regional_adapter1=a, regional_adapter2=b)
    assert (positive, negative) == ("positive", "negative") and attn2(base) == {}
    assert [call[0] for call in pulid_embeds] == [method, "neutral"] and pulid_embeds[0][1] is face_a and pulid_embeds[1][1] is face_b
    assert [sum(loaded is pipe.pulid for loaded in model.model_patches_models()) for pipe in (pipe_a, pipe_b)] == [60, 60]
    assert set(attn2(model)) == set(SDXL_CROSS_ATTENTIONS)
    for number, key in enumerate(SDXL_CROSS_ATTENTIONS):
        by_a, by_b = added_face(2 * number + 1, 1, 0.8, method, right=0.0), added_face(2 * number + 1, 2, 0.5, "neutral")
        for percent, added in ((0.05, 0 * by_a), (0.3, by_a), (0.5, by_a + by_b), (0.8, by_b), (0.95, 0 * by_b)):
            torch.testing.assert_close(cross_attention(model, key, percent), (WITHOUT_PULID + added).expand(2, 16, 4), msg=lambda text: f"{key} at {percent}: {text}")


class ForeignAttn2Replace:
    """Attn2Replace of PuLID_ComfyUI or IPAdapter Plus, which add() takes callbacks into."""
    def __init__(self):
        self.callback, self.kwargs = ["foreign"], [{}]

    def add(self, callback, **kwargs):
        self.callback.append(callback)
        self.kwargs.append(kwargs)


def test_pulid_writes_into_no_patch_of_the_model_it_is_handed_from_a_second_apply_node_or_from_another_pack(pack, pulid_embeds):
    face_a, face_b = faces(2)
    base, foreign = sdxl_model(), ForeignAttn2Replace()
    first_key, other_key = pack.regional_adapters.PULID_SDXL_LAYERS[0], pack.regional_adapters.PULID_SDXL_LAYERS[-1]
    base.set_model_attn2_replace(foreign, *first_key)
    first, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(base, regional_adapter1=regional(pack, pulid(pack), 0.5, image=face_a))
    second, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(first, regional_adapter1=regional(pack, pulid(pack), 0.7, image=face_b))
    assert foreign.callback == ["foreign"] and attn2(base) == {first_key: foreign}
    for model, weights in ((first, [0.5]), (second, [0.5, 0.7])):
        assert attn2(model)[first_key].previous is foreign and attn2(model)[other_key].previous is None
        assert [kwargs["weight"] for kwargs in attn2(model)[first_key].kwargs] == [kwargs["weight"] for kwargs in attn2(model)[other_key].kwargs] == weights


@pytest.mark.parametrize("mask,left,right", [(columns((0, 8, 0.3), (8, 16, 0.7)), 0.3, 0.7), (None, 1.0, 1.0)], ids=["a mask", "no mask"])
def test_the_patches_of_a_pulid_entry_add_the_same_face_after_the_model_takes_another_dtype_and_move_with_the_model(pack, pulid_embeds, mask, left, right):
    entry = regional(pack, pulid(pack), image=faces(1)[0], mask=mask)
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(sdxl_model(), regional_adapter1=entry)
    key = SDXL_CROSS_ATTENTIONS[0]
    before = cross_attention(model, key, 0.5)
    torch.testing.assert_close(before, (WITHOUT_PULID + added_face(1, 1, 1.0, "fidelity", left, right)).expand(2, 16, 4))
    model.model_patches_to(torch.float16)
    assert torch.equal(cross_attention(model, key, 0.5), before)
    model.model_patches_to(torch.device("meta"))
    with pytest.raises(NotImplementedError, match="meta tensor"):  # what has moved there has no data to add on the CPU
        cross_attention(model, key, 0.5)
    attn2(model).clear()  # ComfyUI moves the patches of a model back to the CPU when it drops the model


def test_the_pulid_patch_runs_the_patch_it_replaced_then_each_callback_in_its_sigma_range_also_one_another_node_adds(pack):
    def callback(value):
        return lambda out, q, k, v, extra_options, **kwargs: torch.full_like(out, value)

    patch = pack.regional_adapters.PulidAttention(lambda q, k, v, extra_options: q * 2, [callback(1.0)], [{"sigma_start": 10.0, "sigma_end": 1.0}], [])
    patch.add(callback(100.0), sigma_start=5.0, sigma_end=0.0)  # as IPAdapter Plus, InstantID and Apply PuLID do with a patch they find
    q = torch.ones(2, 3, 4)
    for sigma, added in ((7.0, 1.0), (3.0, 101.0), (0.5, 100.0)):
        assert torch.equal(patch(q, q, q, {"sigmas": torch.tensor([sigma]), "n_heads": 1}), q * 2 + added)


# The stand-in of Face Keypoints Preprocessor gives a picture + 1.0 as its keypoints, and black for this one, a picture without a face.
DRAWN_KEYPOINTS = torch.full((1, 2, 16, 3), 0.5)


def with_the_mask_of_apply_instantid_controlnet(positive, mask):
    return positive if mask is None else [[c, d | {"mask": mask, "set_area_to_bounds": False}] for c, d in positive]


@pytest.fixture
def instantid_nodes(pack, monkeypatch):
    import nodes
    calls = []

    class InstantIDAttentionPatch:
        def patch_attention(self, instantid, insightface, image, model, weight, start_at, end_at, noise=0.0, mask=None):
            if model is not None:
                calls.append(("attention", image, weight, start_at, end_at, noise, mask))
                model = model + (weight,)
            return (model, {"cond": image, "noise": noise})

    class FaceKeypointsPreprocessor:
        def preprocess_image(self, faceanalysis, image):
            calls.append(("keypoints", image))
            return (torch.zeros_like(image) if image is DRAWN_KEYPOINTS else image + 1.0,)

    class ApplyInstantIDControlNet:
        def apply_controlnet(self, face_embeds, control_net, image_kps, positive, negative, strength, start_at, end_at, mask=None):
            calls.append(("controlnet", face_embeds, image_kps, strength, start_at, end_at))
            positive, negative = ([[c, d | {"face": face_embeds["cond"]}] for c, d in prompt] for prompt in (positive, negative))
            return with_the_mask_of_apply_instantid_controlnet(positive, mask), negative

    for node in (InstantIDAttentionPatch, FaceKeypointsPreprocessor, ApplyInstantIDControlNet):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, node.__name__, node)
    return calls


def instantid(pack, found=True):
    return pack.regional_adapters.InstantIDModels("INSTANTID", face_analysis(found), "CONTROL_NET")


def instantid_options(pack, controlnet_strength, noise, image_kps=None):
    (pipe,) = pack.regional_adapters.InstantIDPipeOptions.doit(instantid(pack), controlnet_strength, noise, image_kps)
    return pipe


def test_regional_adapter_patches_the_model_and_gives_its_region_a_copy_of_the_prompt_with_the_settings_of_instantid_pipe_options(pack, instantid_nodes):
    face_a, face_b = faces(2)
    left, right = columns((0, 6, 1.0)), columns((10, 16, 1.0))
    pose_a, pose_b = torch.full((1, 2, 16, 3), 0.25), torch.full((1, 2, 16, 3), 0.75)
    a = regional(pack, instantid_options(pack, 0.6, 0.2, pose_a), 0.8, 0.1, 0.9, image=face_a, mask=left)
    b = regional(pack, instantid_options(pack, 1.5, 0.0, pose_b), 1.2, 0.0, 1.0, image=face_b, mask=right)
    positive, negative = [[torch.ones(1), {"text": "two people in a park"}]], [[torch.zeros(1), {"text": "blurry"}]]
    model, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=a, regional_adapter2=b)
    assert model == ("base", 0.8, 1.2)
    assert [(d.get("face"), d["text"]) for _, d in positives] == [(face_a, "two people in a park"), (face_b, "two people in a park"), (None, "two people in a park")]
    assert [d["face"] for _, d in negatives] == [face_a, face_b]
    assert [torch.equal(d["mask"], mask) for (_, d), mask in zip(positives, (left, right, columns((6, 10, 1.0))), strict=True)] == [True] * 3
    assert [(call[0], call[2:6]) for call in instantid_nodes if call[0] == "attention"] == [("attention", (0.8, 0.1, 0.9, 0.2)), ("attention", (1.2, 0.0, 1.0, 0.0))]
    controlnets = [call for call in instantid_nodes if call[0] == "controlnet"]
    assert [(call[3:6], call[1]["noise"]) for call in controlnets] == [((0.6, 0.1, 0.9), 0.2), ((1.5, 0.0, 1.0), 0.0)]
    assert [torch.equal(call[2], pose + 1.0) for call, pose in zip(controlnets, (pose_a, pose_b))] == [True, True]
    assert [call[-1] for call in instantid_nodes if call[0] == "attention"] == [left, right]


def test_an_instantid_entry_with_adapter_scope_model_keeps_the_masks_of_the_prompt_in_its_copy_and_counts_its_own_mask_once(pack, instantid_nodes):
    face, = faces(1)
    entry = regional(pack, instantid(pack), 0.8, image=face, mask=columns((0, 12, 0.5)))
    positive = [[torch.ones(1), {"text": "a fox", "mask": columns((0, 8, 1.0))}], [torch.ones(1), {"text": "a cat", "mask": columns((12, 16, 1.0))}]]
    negative = [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=entry)
    expected = [("a fox", True, columns((0, 8, 0.5))), ("a fox", False, columns((0, 8, 0.5))), ("a cat", False, columns((12, 16, 1.0)))]
    for (_, values), (prompt, has_the_face, mask) in zip(positives, expected, strict=True):
        assert (values["text"], "face" in values) == (prompt, has_the_face) and torch.equal(values["mask"], mask)
    assert [(values["face"] is face, "mask" in values) for _, values in negatives] == [(True, False)]


def test_masks_of_an_entry_and_of_the_prompt_with_other_numbers_of_frames_meet_frame_by_frame_as_the_sampler_repeats_each_over_a_batch(pack, instantid_nodes):
    region = torch.cat([columns((0, 12, 0.5)), columns((0, 4, 1.0))])
    of_prompt = torch.cat([columns((0, 8, 1.0)), columns((2, 16, 1.0)), columns((0, 16, 0.25))])
    entry = regional(pack, instantid(pack), 0.8, image=faces(1)[0], mask=region)
    positive, negative = [[torch.ones(1), {"text": "a fox", "mask": of_prompt}]], [[torch.zeros(1), {"text": "blurry"}]]
    _, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=entry)
    frames = [(region[i % 2], of_prompt[i % 3]) for i in range(6)]
    assert [("face" in values, torch.equal(values["mask"], torch.stack([(own if "face" in values else 1 - own) * mask for own, mask in frames]))) for _, values in positives] == [(True, True), (False, True)]


def test_a_pose_picture_without_a_face_is_taken_as_the_keypoints_picture_it_is(pack, instantid_nodes):
    entry = regional(pack, instantid_options(pack, 0.8, 0.0, DRAWN_KEYPOINTS), 0.8, image=faces(1)[0], mask=columns((0, 6, 1.0)))
    entry.region_conditioning([[torch.ones(1), {}]], [[torch.zeros(1), {}]])
    assert [call[2] is DRAWN_KEYPOINTS for call in instantid_nodes if call[0] == "controlnet"] == [True]


def test_an_instantid_pipe_without_options_places_the_reference_in_the_mask_for_the_keypoints_with_the_defaults_of_instantid_pipe_options(pack, instantid_nodes):
    region = columns((8, 16, 1.0), width=32, height=24)
    entry = regional(pack, instantid(pack), 0.8, image=torch.ones(1, 8, 8, 3), mask=region)
    entry.region_conditioning([[torch.ones(1), {}]], [[torch.zeros(1), {}]])
    placed = torch.zeros(1, 24, 32, 3)
    placed[:, 4:12, 8:16] = 1.0
    assert [torch.equal(call[1], placed) for call in instantid_nodes if call[0] == "keypoints"] == [True]
    options = pack.regional_adapters.InstantIDPipeOptions.INPUT_TYPES()["required"]
    defaults = options["controlnet_strength"][1]["default"], options["noise"][1]["default"]
    (controlnet,) = [call for call in instantid_nodes if call[0] == "controlnet"]
    assert torch.equal(controlnet[2], placed + 1.0)
    assert (controlnet[3], controlnet[1]["noise"]) == defaults


def test_regional_adapter_of_instantid_without_a_mask_covers_the_whole_picture_with_the_keypoints_of_the_reference(pack, instantid_nodes):
    (reference,) = faces(1)
    entry = regional(pack, instantid(pack), 0.8, image=reference)
    positive, negative = [[torch.ones(1), {"text": "a person in a park"}]], [[torch.zeros(1), {}]]
    model, positives, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), positive, negative, regional_adapter1=entry)
    assert model == ("base", 0.8)
    assert [(d["face"] is reference, "mask" in d) for _, d in positives] == [(True, False)]
    assert [call[0] for call in instantid_nodes] == ["attention", "keypoints", "controlnet"]
    assert instantid_nodes[0][-1] is None
    assert torch.equal(instantid_nodes[1][1], reference)


def test_pulid_pipe_options_say_in_one_line_that_pulid_flux_has_no_method_and_give_its_pipe_on(pack, caplog):
    pipe = pulid_flux(pack)
    with caplog.at_level("WARNING"):
        assert pack.regional_adapters.PulidPipeOptions.doit(pipe, "style") == (pipe,)
    assert [record.getMessage() for record in caplog.records] == ["[Inspire Pack] PuLID Pipe Options: PuLID FLUX has no `method`; it is not used."]


def pulid_flux(pack, found=True):
    return pack.regional_adapters.PulidFluxModels("PULID FLUX", "EVA_CLIP", face_analysis(found), "pulid_flux_v0.9.1.safetensors")


@pytest.mark.parametrize("family", ["PuLID", "InstantID", "PuLID FLUX"])
def test_regional_adapter_says_alike_for_each_face_family_that_the_reference_shows_no_face(pack, family):
    pipe = {"PuLID": lambda: pulid(pack, found=False), "InstantID": lambda: instantid(pack, found=False), "PuLID FLUX": lambda: pulid_flux(pack, found=False)}[family]()
    with pytest.raises(Exception, match=re.escape(f"Regional Adapter ({family}): no face was found in the reference image.")):
        regional(pack, pipe, image=torch.zeros(1, 8, 8, 3))


class ReduxStandIn:
    """Two tokens of width 4 per picture, from the first 8 numbers of the CLIP vision output."""
    def get_cond(self, output):
        return output.reshape(-1, 2, 4)


class ClipVisionStandIn:
    def encode_image(self, image, crop=True):
        return image.reshape(image.shape[0], -1)[:, :8]


def redux(pack):
    return pack.regional_adapters.ReduxModels(ReduxStandIn(), ClipVisionStandIn())


@pytest.mark.parametrize("attention_mask", [None, torch.tensor([[[True, True, True, False]] * 4])], ids=["no attention mask", "an attention mask"])
def test_regional_adapter_of_redux_without_a_mask_gives_the_prompt_of_apply_style_model(pack, attention_mask):
    import nodes
    image = torch.rand(2, 4, 4, 3)
    keys = {"pooled_output": torch.ones(1, 4)} | ({} if attention_mask is None else {"attention_mask": attention_mask, "attention_mask_img_shape": (1, 1)})
    positive, negative = [[torch.rand(1, 3, 4), keys]], [[torch.zeros(1, 3, 4), {}]]
    entry = regional(pack, redux(pack), 0.7, image=image)
    _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit("MODEL", positive, negative, regional_adapter1=entry)
    (expected,) = nodes.StyleModelApply().apply_stylemodel(positive, ReduxStandIn(), ClipVisionStandIn().encode_image(image), 0.7, "multiply")
    assert len(positives) == len(expected) == 1
    assert torch.equal(positives[0][0], expected[0][0])
    assert positives[0][1].keys() == expected[0][1].keys()
    assert all(torch.equal(positives[0][1][key], value) if torch.is_tensor(value) else positives[0][1][key] == value for key, value in expected[0][1].items())
    assert negatives is negative


def test_regional_adapter_of_redux_needs_no_negative_prompt_and_gives_the_prompt_it_gives_with_one(pack):
    positive = [[torch.rand(1, 3, 4), {"pooled_output": torch.ones(1, 4)}]]
    entry = regional(pack, redux(pack), 0.7, image=torch.rand(1, 4, 4, 3), mask=columns((0, 8, 1.0)))
    _, alone, no_negative = pack.regional_nodes.ApplyRegionalAdapters.doit("MODEL", positive, regional_adapter1=entry)
    _, beside_a_negative, _ = pack.regional_nodes.ApplyRegionalAdapters.doit("MODEL", positive, [[torch.zeros(1, 3, 4), {}]], regional_adapter1=entry)
    assert no_negative is None
    assert len(alone) == len(beside_a_negative) == 1 and torch.equal(alone[0][0], beside_a_negative[0][0])
    assert torch.equal(alone[0][1]["attention_mask"], beside_a_negative[0][1]["attention_mask"])


def stand_in_node(name, function, inputs, output):
    return type(name, (), {"INPUT_TYPES": classmethod(lambda s: {"required": inputs or {}}), "RETURN_TYPES": (output,),
                           "FUNCTION": "doit", "doit": lambda self, **kwargs: (function(**kwargs),)})


def test_regional_adapter_of_redux_gives_each_region_its_reference_in_its_range_in_comfyuis_executor(pack, comfyui, monkeypatch):
    import nodes

    def UnitModel():
        return unit_model("base")

    def UnitPrompt(value):
        return [[torch.full((1, 3, 4), value), {}]]

    def UnitImage(value):
        return torch.full((1, 4, 4, 3), value)

    def UnitMask(left):
        return columns((0, 16, 1.0) if left else (16, 32, 1.0), width=32, height=32)

    def UnitReduxPipe():
        return redux(pack)

    number = {"value": ("FLOAT", {"default": 0.0})}
    stand_ins = {"UnitModel": (UnitModel, None, "MODEL"), "UnitPrompt": (UnitPrompt, number, "CONDITIONING"), "UnitImage": (UnitImage, number, "IMAGE"),
                 "UnitMask": (UnitMask, {"left": ("BOOLEAN", {"default": True})}, "MASK"), "UnitReduxPipe": (UnitReduxPipe, None, "REDUX_PIPE")}
    for name, args in stand_ins.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, stand_in_node(name, *args))
    prompt = {
        "1": {"class_type": "UnitModel", "inputs": {}},
        "2": {"class_type": "UnitPrompt", "inputs": {"value": 0.5}},
        "3": {"class_type": "UnitPrompt", "inputs": {"value": 0.0}},
        "4": {"class_type": "UnitReduxPipe", "inputs": {}},
        "5": {"class_type": "UnitImage", "inputs": {"value": 0.25}},
        "6": {"class_type": "UnitImage", "inputs": {"value": 0.75}},
        "7": {"class_type": "UnitMask", "inputs": {"left": True}},
        "8": {"class_type": "UnitMask", "inputs": {"left": False}},
        "9": {"class_type": "RegionalAdapter //Inspire", "inputs": {"adapter_pipe": ["4", 0], "weight": 1.0, "start_at": 0.0, "end_at": 1.0, "image": ["5", 0],
                                                                    "mask": ["7", 0]}},
        "10": {"class_type": "RegionalAdapter //Inspire", "inputs": {"adapter_pipe": ["4", 0], "weight": 0.5, "start_at": 0.0, "end_at": 0.5, "image": ["6", 0],
                                                                     "mask": ["8", 0]}},
        "11": {"class_type": "ApplyRegionalAdapters //Inspire", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
                                                                           "regional_adapter1": ["9", 0], "regional_adapter2": ["10", 0]}},
    }
    for index, key in enumerate(("unit model", "unit positive", "unit negative")):
        prompt[str(12 + index)] = {"class_type": "CacheBackendData //Inspire", "inputs": {"key": key, "tag": "unit", "data": ["11", index]}}
    comfyui.execute(prompt, ["12", "13", "14"])
    cached = {key: data for key, (_, (_, data)) in pack.backend_support.cache.items()}
    assert cached["unit model"] == unit_model("base")
    assert [(torch.equal(c, torch.zeros(1, 3, 4)), d) for c, d in cached["unit negative"]] == [(True, {})]
    text, left_reference, right_reference = torch.full((1, 3, 4), 0.5), torch.full((1, 2, 4), 0.25), torch.full((1, 2, 4), 0.75 * 0.5)
    (both, c_both), (left_only, c_left) = cached["unit positive"]
    assert [(c["start_percent"], c["end_percent"]) for c in (c_both, c_left)] == [(0.0, 0.5), (0.5, 1.0)]
    assert torch.equal(both, torch.cat((text, left_reference, right_reference), dim=1))
    assert torch.equal(left_only, torch.cat((text, left_reference), dim=1))
    # 3 text tokens, 2 tokens per reference, then the 2 x 2 image tokens of the 32 x 32 masks: 7 and 9 on the left, 8 and 10 on the right
    bias = c_both["attention_mask"][0]
    assert c_both["attention_mask_img_shape"] == (2, 2) and bias.shape == (11, 11)
    left, right, references = [7, 9], [8, 10], {"left": [3, 4], "right": [5, 6]}
    assert (bias[left][:, references["left"]] == 0).all() and (bias[right][:, references["left"]] < -10).all()
    assert (bias[right][:, references["right"]] == 0).all() and (bias[left][:, references["right"]] < -10).all()
    assert (bias[:3][:, 3:7] < -10).all()
    assert (bias[3:5][:, references["right"]] < -10).all() and (bias[5:7][:, references["left"]] < -10).all()
    assert (bias[:3][:, :3] == 0).all() and (bias[7:][:, 7:] == 0).all()
    assert torch.equal(c_left["attention_mask"][0], bias[[0, 1, 2, 3, 4, 7, 8, 9, 10]][:, [0, 1, 2, 3, 4, 7, 8, 9, 10]])


def test_regional_adapter_of_redux_says_when_the_base_model_is_not_the_one_of_its_style_model(pack):
    entry = regional(pack, redux(pack), image=torch.ones(1, 4, 4, 3))
    with pytest.raises(Exception, match=re.escape("Regional Adapter (Redux): the style model is not a Redux model for this base model")):
        pack.regional_nodes.ApplyRegionalAdapters.doit("MODEL", [[torch.ones(1, 3, 8), {}]], [[torch.ones(1, 3, 8), {}]], regional_adapter1=entry)


def sd35(pack, encoded=None, patcher="IPADAPTER"):
    """The IPADAPTER_PIPE of the SD3.5 preset of IPAdapter Model Helper, on a stand-in for the CLIP vision model."""
    clip_vision = SimpleNamespace(encode_image=lambda image, crop: (encoded if encoded is not None else []).append(image) or {"penultimate_hidden_states": image.mean()})
    return pack.regional_nodes.NativeIPAdapterPipe(pack.regional_adapters.IPAdapterSD3Models(patcher, clip_vision, "ip-adapter.bin"), unit_model("pipe model"), clip_vision)


def test_the_pipe_of_a_flux1_or_sd35_preset_is_refused_by_apply_regional_ipadapters_passed_on_by_ipadapter_pipe_options_and_unpacked_by_from_ipadapterpipe(pack, caplog):
    pipe = sd35(pack)
    with pytest.raises(Exception, match="Apply Regional IPAdapters: a FLUX.1 or SD3.5 preset of IPAdapter Model Helper is applied by Regional Adapter and Apply Regional Adapters"):
        pack.regional_nodes.ApplyRegionalIPAdapters.doit(ipadapter_pipe=pipe, regional_ipadapter1=None)
    with caplog.at_level("WARNING"):
        assert pack.regional_nodes.IPAdapterPipeOptions.doit(pipe, "ease in", 1.0, "concat") == (pipe,)
    assert [record.getMessage() for record in caplog.records] == [
        "[Inspire Pack] IPAdapter Pipe Options: these are options of IPAdapter Plus; the FLUX.1 and SD3.5 presets do not use them."]
    assert pack.regional_nodes.FromIPAdapterPipe().doit(pipe) == (None, unit_model("pipe model"), pipe[2], None)


def test_regional_adapter_of_ipadapter_sd35_uses_the_first_picture_and_says_so_in_one_line(pack, caplog):
    encoded = []
    image = torch.stack([torch.full((8, 8, 3), 0.25), torch.full((8, 8, 3), 0.75)])
    with caplog.at_level("WARNING"):
        regional(pack, sd35(pack, encoded), 0.5, image=image)
    assert [torch.equal(picture, image[:1]) for picture in encoded] == [True]
    assert [record.getMessage() for record in caplog.records] == ["[Inspire Pack] Regional Adapter (IPAdapter SD3.5): only the first of the 2 pictures of `image` is used."]


def with_random_weights(module):
    for weight in module.state_dict().values():
        weight.normal_(0.0, 0.1)
    return module


def on_the_cpu(module):
    import comfy.model_patcher
    return comfy.model_patcher.ModelPatcher(module, torch.device("cpu"), torch.device("cpu"))


def small_model(kind, **config):
    import comfy.supported_models
    config = getattr(comfy.supported_models, kind)({"in_channels": 16, **config})
    config.set_inference_dtype(torch.float32, None)
    model = config.get_model({})
    torch.manual_seed(1)
    with_random_weights(model.diffusion_model)
    return on_the_cpu(model)


FLUX1_HEADS, FLUX1_AXES = 24, [16, 56, 56]
FLUX1_WIDTH = FLUX1_HEADS * sum(FLUX1_AXES)
FLUX1_BLOCKS = {"double": {"depth": 1, "depth_single_blocks": 0}, "single": {"depth": 0, "depth_single_blocks": 1}, "double and single": {"depth": 1, "depth_single_blocks": 1}}


def small_flux1(axes_dim, blocks):
    return small_model("Flux", image_model="flux", guidance_embed=False, out_channels=16, patch_size=2, vec_in_dim=8, context_in_dim=8,
                       hidden_size=FLUX1_HEADS * sum(axes_dim), num_heads=FLUX1_HEADS, axes_dim=axes_dim, **FLUX1_BLOCKS[blocks], mlp_ratio=1 / 24, theta=10000, qkv_bias=True, txt_ids_dims=[])


def small_pulid_flux(pack, monkeypatch, blocks):
    base = small_flux1(FLUX1_AXES, blocks)
    models, face = torch.nn.Module(), torch.randn(1, 4, 2048)
    models.pulid_ca = torch.nn.ModuleList([pack.regional_adapters.PerceiverAttention(FLUX1_WIDTH, 128, 16, 2048, False) for _ in range(sum(FLUX1_BLOCKS[blocks].values()))])
    monkeypatch.setattr(pack.regional_adapters, "id_embedding", lambda models, image: face)
    return base, pack.regional_adapters.PulidFluxModels(on_the_cpu(with_random_weights(models)), "EVA_CLIP", face_analysis(), "pulid_flux.safetensors")


def small_ipadapter_pipe(pack, models):
    return pack.regional_nodes.NativeIPAdapterPipe(models, unit_model("pipe model"), models.clip_vision)


def small_flux1_instantx(pack, tmp_path, blocks):
    base = small_flux1([2, 2, 2], blocks)
    seen, head = torch.randn(1, 5, 16), with_random_weights(pack.regional_adapters.SiglipPoolingHead(16)).state_dict()
    safetensors.torch.save_file({f"vision_model.head.{name}": weight for name, weight in head.items()}, str(tmp_path / "siglip.safetensors"))
    sd = {"image_proj": {"proj.0.weight": torch.randn(32, 16), "proj.0.bias": torch.randn(32), "proj.2.weight": torch.randn(16, 32), "proj.2.bias": torch.randn(16),
                         "norm.weight": torch.randn(8), "norm.bias": torch.randn(8)},
          "ip_adapter": {f"{layer}.to_{name}_ip.weight": torch.randn(144, 8) for layer in range(sum(FLUX1_BLOCKS[blocks].values())) for name in ("k", "v")}}
    adapter = pack.regional_adapters.InstantXIPAdapter(sd, str(tmp_path / "siglip.safetensors"), num_tokens=2, context_dim=8, hidden_size=144, embed_dim=16)
    clip_vision = SimpleNamespace(encode_image=lambda image, crop: {"last_hidden_state": seen})
    return base, small_ipadapter_pipe(pack, pack.regional_adapters.IPAdapterFluxModels(adapter, clip_vision, "ip-adapter.bin"))


def small_flux1_xlabs(pack, blocks):
    base = small_flux1(FLUX1_AXES, blocks)
    seen, black = torch.randn(1, 16), torch.randn(1, 16)
    sd = {"ip_adapter_proj_model.proj.weight": torch.randn(16, 16), "ip_adapter_proj_model.proj.bias": torch.randn(16),
          "ip_adapter_proj_model.norm.weight": torch.randn(8), "ip_adapter_proj_model.norm.bias": torch.randn(8)}
    for name in ("k", "v"):
        sd[f"double_blocks.0.processor.ip_adapter_double_stream_{name}_proj.weight"] = torch.randn(FLUX1_WIDTH, 8)
        sd[f"double_blocks.0.processor.ip_adapter_double_stream_{name}_proj.bias"] = torch.randn(FLUX1_WIDTH)
    adapter = pack.regional_adapters.XLabsIPAdapter(sd, None, context_dim=8, hidden_size=FLUX1_WIDTH, embed_dim=16)
    clip_vision = SimpleNamespace(encode_image=lambda image, crop: {"image_embeds": seen * image.mean()}, model=lambda pixel_values: (None, None, black), image_size=8,
                                  load_device=torch.device("cpu"), patcher=on_the_cpu(torch.nn.Linear(1, 1)))
    return base, small_ipadapter_pipe(pack, pack.regional_adapters.IPAdapterFluxModels(adapter, clip_vision, "ip_adapter.safetensors"))


def small_sd35_instantx(pack, blocks=1):
    width = 64 * blocks  # SD3.5 has a head of 64 for each of its blocks
    base = small_model("SD3", pos_embed_scaling_factor=None, depth=blocks, input_size=None, num_patches=64, pos_embed_max_size=8, adm_in_channels=8,
                       context_embedder_config={"target": "torch.nn.Linear", "params": {"in_features": 8, "out_features": width}})
    models, seen = torch.nn.Module(), torch.randn(1, 5, 8)
    models.image_proj = pack.regional_adapters.TimeResampler(dim=16, depth=1, dim_head=8, heads=2, num_queries=4, embedding_dim=8, output_dim=8, timestep_in_dim=32)
    models.ip_adapter = torch.nn.ModuleList([pack.regional_adapters.IPAttnProcessor(hidden_size=width, ip_dim=8, head_dim=64, t_emb_dim=16) for _ in range(blocks)])
    clip_vision = SimpleNamespace(encode_image=lambda image, crop: {"penultimate_hidden_states": seen * image.mean()})
    return base, small_ipadapter_pipe(pack, pack.regional_adapters.IPAdapterSD3Models(on_the_cpu(with_random_weights(models)), clip_vision, "ip-adapter.bin"))


SMALL_ADAPTERS = {
    "PuLID FLUX, a double block": lambda pack, tmp_path, monkeypatch: small_pulid_flux(pack, monkeypatch, "double"),
    "PuLID FLUX, a single block": lambda pack, tmp_path, monkeypatch: small_pulid_flux(pack, monkeypatch, "single"),
    "FLUX.1 InstantX, a double block": lambda pack, tmp_path, monkeypatch: small_flux1_instantx(pack, tmp_path, "double"),
    "FLUX.1 InstantX, a single block": lambda pack, tmp_path, monkeypatch: small_flux1_instantx(pack, tmp_path, "single"),
    "FLUX.1 XLabs, a double block": lambda pack, tmp_path, monkeypatch: small_flux1_xlabs(pack, "double"),
    "SD3.5 InstantX, a joint block": lambda pack, tmp_path, monkeypatch: small_sd35_instantx(pack),
}


SAMPLING_STEPS = 4


def prompt_filled_with(value):
    return [[torch.full((1, 3, 8), value), {"pooled_output": torch.full((1, 8), value)}]]


PLAIN_PROMPT, NEGATIVE_PROMPT = prompt_filled_with(1.0), prompt_filled_with(-1.0)


def sampled(model, step, positive=PLAIN_PROMPT, negative=NEGATIVE_PROMPT):
    import comfy.sample
    noise = torch.randn(1, model.model.latent_format.latent_channels, 16, 16, generator=torch.Generator().manual_seed(2))
    return comfy.sample.sample(model, noise, SAMPLING_STEPS, 2.0, "euler", "simple", positive, negative, torch.zeros_like(noise), start_step=step, last_step=step + 1,
                               force_full_denoise=True, disable_pbar=True, seed=2)


@pytest.mark.parametrize("kind", list(SMALL_ADAPTERS))
def test_an_adapter_of_a_dit_changes_the_picture_in_its_mask_and_its_range_only_and_in_proportion_to_a_small_weight(pack, tmp_path, monkeypatch, kind):
    base, pipe = SMALL_ADAPTERS[kind](pack, tmp_path, monkeypatch)
    left_half = columns((0, 64, 1.0), width=128, height=128)

    def change(weight, step):
        entry = regional(pack, pipe, weight, 0.2, 0.6, image=torch.ones(1, 8, 8, 3), mask=left_half)
        model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(base, regional_adapter1=entry)
        return sampled(model, step) - sampled(base, step)

    for step in (0, 3):
        assert not change(0.02, step).any()
    for step in (1, 2):
        once, twice = change(0.02, step), change(0.04, step)
        assert (once[..., :8].abs().amax(dim=(0, 1, 2)) > 1e-4).all()
        assert not once[..., 8:].any()
        assert (twice.norm() / once.norm()).item() == pytest.approx(2, rel=0.05)


@pytest.mark.parametrize("left,right", [(kind, kind) for kind in SMALL_ADAPTERS] + [("PuLID FLUX, a double block", "FLUX.1 XLabs, a double block"),
                                                                                    ("FLUX.1 XLabs, a double block", "PuLID FLUX, a double block")])
def test_two_entries_on_one_block_of_a_dit_each_change_the_picture_in_their_own_mask_as_they_do_alone(pack, tmp_path, monkeypatch, left, right):
    right_pipe = None if right == left else SMALL_ADAPTERS[right](pack, tmp_path, monkeypatch)[1]
    base, left_pipe = SMALL_ADAPTERS[left](pack, tmp_path, monkeypatch)
    on_the_left = regional(pack, left_pipe, image=torch.full((1, 8, 8, 3), 0.5), mask=columns((0, 64, 1.0), width=128, height=128))
    on_the_right = regional(pack, right_pipe or left_pipe, 0.5, image=torch.full((1, 8, 8, 3), 1.0), mask=columns((64, 128, 1.0), width=128, height=128))

    def picture(**entries):
        return sampled(pack.regional_nodes.ApplyRegionalAdapters.doit(base, **entries)[0], 1)

    both = picture(regional_adapter1=on_the_left, regional_adapter2=on_the_right)
    torch.testing.assert_close(both[..., :8], picture(regional_adapter1=on_the_left)[..., :8])
    torch.testing.assert_close(both[..., 8:], picture(regional_adapter1=on_the_right)[..., 8:])


@pytest.mark.parametrize("kind", ["FLUX.1 XLabs, a double block", "SD3.5 InstantX, a joint block"])
def test_the_reference_of_an_ipadapter_reaches_the_prompt_and_not_the_negative_prompt(pack, tmp_path, monkeypatch, kind):
    base, pipe = SMALL_ADAPTERS[kind](pack, tmp_path, monkeypatch)
    denoised = []
    for shade in (0.5, 1.0):
        entry = regional(pack, pipe, 1.0, image=torch.full((1, 8, 8, 3), shade))
        model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(base, regional_adapter1=entry)
        model.set_model_sampler_post_cfg_function(lambda args: denoised.append((args["cond_denoised"], args["uncond_denoised"])) or args["denoised"])
        sampled(model, 1)
    (positive, negative), (other_positive, other_negative) = denoised
    assert not torch.equal(positive, other_positive)
    assert torch.equal(negative, other_negative)


def test_ipadapter_sd35_adds_the_attention_of_the_image_on_itself_and_the_reference_as_the_pack_of_instantx_does(pack):
    """The expected attention is IPAttnProcessor of ComfyUI-InstantX-IPAdapter-SD3, models/jointblock.py, written out for a block of one head. That
    pack tells its resampler the step from 1000 to 0, and gives it zeros for the negative prompt."""
    base, pipe = small_sd35_instantx(pack)
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(base, regional_adapter1=regional(pack, pipe, 0.5, image=torch.ones(1, 8, 8, 3)))
    attention = base.model.diffusion_model.joint_blocks[0].x_block.attn
    adapter = pipe.kind_pipe.patcher.model
    projected, attended, resampled = [], [], []
    attention.qkv.register_forward_hook(lambda module, inputs, output: projected.append(output))
    attention.proj.register_forward_pre_hook(lambda module, inputs: attended.append(inputs[0]))
    adapter.image_proj.register_forward_hook(lambda module, inputs, output: resampled.append((inputs, output)))
    for patched in (base, model):
        sampled(patched, 0)
    ((features, timestep), (tokens, t_emb)), = resampled
    assert timestep.tolist() == [1000.0, 1000.0]
    assert sorted(row.any().item() for row in features) == [False, True]

    def rms_norm(x, scale):
        return x / x.pow(2).mean(dim=-1, keepdim=True).sqrt() * scale

    ip = adapter.ip_adapter[0]
    shift, scale = ip.norm_ip.linear(torch.nn.functional.silu(t_emb))[:, None].chunk(2, dim=2)
    tokens = torch.nn.functional.layer_norm(tokens, tokens.shape[-1:]) * (1 + scale) + shift
    q, k, v = projected[0].chunk(3, dim=-1)
    keys = torch.cat((rms_norm(k, ip.norm_k.weight), rms_norm(tokens @ ip.to_k_ip.weight.T, ip.norm_ip_k.weight)), dim=1)
    values = torch.cat((v, tokens @ ip.to_v_ip.weight.T), dim=1)
    expected = (rms_norm(q, ip.norm_q.weight) @ keys.transpose(1, 2) / 64 ** 0.5).softmax(dim=-1) @ values
    torch.testing.assert_close(attended[1] - attended[0], 0.5 * expected, rtol=1e-3, atol=1e-5)


def test_regional_adapter_of_ipadapter_sd35_says_that_its_file_is_not_for_the_base_model_of_another_entry(pack):
    entry = regional(pack, sd35(pack, patcher=SimpleNamespace(model=SimpleNamespace(ip_adapter=[]))), 0.5, image=torch.ones(1, 8, 8, 3))
    flux = SimpleNamespace(get_model_object=lambda name: torch.nn.Identity(), model=SimpleNamespace(model_config=type("Flux", (), {})()))
    with pytest.raises(Exception, match="ip-adapter.bin is not an IPAdapter SD3.5 model for Flux"):
        pack.regional_nodes.ApplyRegionalAdapters.doit(flux, regional_adapter1=entry)


@pytest.fixture
def ipadapter_nodes(pack, monkeypatch):
    """Stand-ins for the apply nodes of IPAdapter Plus: each records the model and the inputs it was given."""
    import nodes
    calls = []

    def stand_in(name):
        class Node:
            @classmethod
            def INPUT_TYPES(s):
                return {"required": {"weight_type": (["linear", "ease in", "ease out"],)}}

            def apply_ipadapter(self, model, **inputs):
                calls.append((name, model, inputs))
                return (model + (name,),)
        return Node

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterAdvanced", stand_in("advanced"))
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterEmbeds", stand_in("embeds"))
    return calls


def ipadapter_pipe(model=unit_model("pipe model"), insightface="INSIGHTFACE"):
    return "IPADAPTER", model, "CLIP_VISION", insightface, lambda x: x


def applied_by_the_old_node(pack, entry):
    """What Apply Regional IPAdapters gives for one REGIONAL_IPADAPTER entry, with the model of the pipe set to the one Apply Regional Adapters takes."""
    (model,) = pack.regional_nodes.ApplyRegionalIPAdapters.doit(ipadapter_pipe=ipadapter_pipe(unit_model("base")), regional_ipadapter1=entry)
    return model


def test_weight_type_lists_the_types_of_ipadapter_plus_when_it_loaded_after_a_node_was_asked_for_its_inputs(pack, monkeypatch):
    import nodes
    calls = []

    def weight_types():
        return [node.INPUT_TYPES()["required"]["weight_type"][0] for node in (
            pack.regional_nodes.RegionalIPAdapterMask, pack.regional_nodes.RegionalIPAdapterColorMask, pack.regional_nodes.RegionalIPAdapterEncodedMask,
            pack.regional_nodes.RegionalIPAdapterEncodedColorMask, pack.regional_nodes.IPAdapterPipeOptions)]

    class IPAdapterAdvanced:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"weight_type": (["linear", "ease in", "ease out"],)}}

        def apply_ipadapter(self, model, **inputs):
            calls.append(inputs["weight_type"])
            return (model,)

    # ComfyUI loads the custom nodes in the order of their folder, so another pack can ask before IPAdapter Plus has loaded
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterAdvanced", raising=False)
    assert weight_types() == [["IPAdapterPlus is not installed"]] * 5
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterAdvanced", IPAdapterAdvanced)
    assert weight_types() == [["linear", "ease in", "ease out"]] * 5
    pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=regional(pack, ipadapter_pipe(), 0.7, image=torch.ones(1, 8, 8, 3)))
    assert calls == ["linear"]


def test_regional_adapter_with_an_ipadapter_pipe_applies_ipadapter_plus_as_regional_ipadapter_mask_at_its_defaults_on_the_model_it_is_handed(pack, ipadapter_nodes):
    image, left = torch.ones(1, 8, 8, 3), columns((0, 8, 1.0))
    entry = regional(pack, ipadapter_pipe(), 0.6, 0.1, 0.9, image=image, mask=left)
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=entry)
    (old,) = pack.regional_nodes.RegionalIPAdapterMask.doit(left, image, 0.6, 0.5, "linear", 0.1, 0.9, False, False, 1.0, "concat")
    assert applied_by_the_old_node(pack, old) == model == ("base", "advanced")
    assert ipadapter_nodes[0] == ipadapter_nodes[1]


def test_ipadapter_pipe_options_give_regional_adapter_what_regional_ipadapter_mask_sets_with_its_widgets(pack, ipadapter_nodes):
    image, neg_image, left = torch.ones(1, 8, 8, 3), torch.zeros(1, 8, 8, 3), columns((0, 8, 1.0))
    (pipe,) = pack.regional_nodes.IPAdapterPipeOptions.doit(ipadapter_pipe(), "ease in", 0.6, "average", neg_image=neg_image)
    pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=regional(pack, pipe, 0.9, 0.2, 0.8, image=image, mask=left))
    (old,) = pack.regional_nodes.RegionalIPAdapterMask.doit(left, image, 0.9, 0.5, "ease in", 0.2, 0.8, False, False, 0.6, "average", neg_image)
    applied_by_the_old_node(pack, old)
    assert ipadapter_nodes[0] == ipadapter_nodes[1]
    assert {key: ipadapter_nodes[0][2][key] for key in ("weight_type", "weight_faceidv2", "combine_embeds")} == {"weight_type": "ease in", "weight_faceidv2": 0.6, "combine_embeds": "average"}


def test_ipadapter_pipe_options_with_embeds_give_regional_adapter_what_regional_ipadapter_encoded_mask_does_without_an_image(pack, ipadapter_nodes):
    embeds, neg_embeds, left = torch.ones(1, 4, 8), torch.zeros(1, 4, 8), columns((0, 8, 1.0))
    (pipe,) = pack.regional_nodes.IPAdapterPipeOptions.doit(ipadapter_pipe(), "linear", 1.0, "concat", embeds=embeds, neg_embeds=neg_embeds)
    pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=regional(pack, pipe, 0.7, 0.1, 0.9, mask=left))
    (old,) = pack.regional_nodes.RegionalIPAdapterEncodedMask.doit(left, embeds, 0.7, "linear", 0.1, 0.9, False, neg_embeds)
    applied_by_the_old_node(pack, old)
    assert ipadapter_nodes[0] == ipadapter_nodes[1]
    assert ipadapter_nodes[0][0] == "embeds"


def test_the_pipe_of_ipadapter_pipe_options_still_gives_the_five_values_of_its_pipe_to_the_nodes_that_take_one(pack, ipadapter_nodes):
    pipe = ipadapter_pipe()
    (with_options,) = pack.regional_nodes.IPAdapterPipeOptions.doit(pipe, "ease in", 1.0, "concat")
    assert tuple(with_options) == pipe
    assert pack.regional_nodes.FromIPAdapterPipe().doit(with_options) == pipe[:4]
    (entry,) = pack.regional_nodes.RegionalIPAdapterMask.doit(columns((0, 8, 1.0)), torch.ones(1, 8, 8, 3), 0.7, 0.5, "linear", 0.0, 1.0, False)
    assert pack.regional_nodes.ApplyRegionalIPAdapters.doit(ipadapter_pipe=with_options, regional_ipadapter1=entry) == (("pipe model", "advanced"),)


def test_to_ipadapterpipe_runs_and_gives_a_pipe_for_a_faceid_adapter_whose_clip_vision_is_not_linked(pack, comfyui, ipadapter_nodes, monkeypatch):
    import nodes
    prompt = {"pipe": {"class_type": "ToIPAdapterPipe //Inspire", "inputs": {"ipadapter": ["IPADAPTER", 0], "model": ["MODEL", 0], "insightface": ["INSIGHTFACE", 0]}},
              "cache": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit pipe", "tag": "unit", "data": ["pipe", 0]}}}
    for output, value in (("IPADAPTER", "IPADAPTER"), ("MODEL", unit_model("faceid")), ("INSIGHTFACE", "INSIGHTFACE")):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, f"Unit {output}", stand_in_node(f"Unit {output}", lambda value=value: value, None, output))
        prompt[output] = {"class_type": f"Unit {output}", "inputs": {}}
    assert comfyui.validate(prompt)
    comfyui.execute(prompt, ["cache"])
    _, (_, pipe) = pack.backend_support.cache["unit pipe"]
    assert pack.regional_nodes.FromIPAdapterPipe().doit(pipe) == ("IPADAPTER", unit_model("faceid"), None, "INSIGHTFACE")
    (entry,) = pack.regional_nodes.RegionalIPAdapterMask.doit(columns((0, 8, 1.0)), torch.ones(1, 8, 8, 3), 0.7, 0.5, "linear", 0.0, 1.0, False)
    pack.regional_nodes.ApplyRegionalIPAdapters.doit(ipadapter_pipe=pipe, regional_ipadapter1=entry)
    assert ipadapter_nodes[0][2]["clip_vision"] is None


SHADE_THAT_ROUNDS_TO_THE_SAME_8_BITS = 0.999


@pytest.mark.parametrize("color,value", [("#FF0000", 0xFF0000), ("white", 0xFFFFFF), ("65280", 0x00FF00)])
def test_the_mask_of_the_color_mask_nodes_is_the_mask_of_core_convert_image_color_to_mask(pack, ipadapter_nodes, color, value):
    from comfy_extras.nodes_mask import ImageColorToMask
    picture, image = SHADE_THAT_ROUNDS_TO_THE_SAME_8_BITS * color_image(), torch.ones(1, 8, 8, 3)
    (by_color, mask) = pack.regional_nodes.RegionalIPAdapterColorMask.doit(picture, color, image, 0.7, 0.5, "linear", 0.0, 1.0, False, False, 1.0, "concat")
    (core,) = ImageColorToMask.execute(picture, value).result
    assert torch.equal(mask, core) and mask.dtype == core.dtype
    pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=regional(pack, ipadapter_pipe(), 0.7, image=image, mask=core))
    applied_by_the_old_node(pack, by_color)
    (_, new_model, new_inputs), (_, old_model, old_inputs) = ipadapter_nodes
    assert new_model == old_model and torch.equal(new_inputs.pop("attn_mask"), old_inputs.pop("attn_mask")) and new_inputs == old_inputs


def test_regional_ipadapter_mask_gives_the_same_call_whatever_its_noise_unfold_batch_and_faceid_v2(pack, ipadapter_nodes):
    image, left = torch.ones(1, 8, 8, 3), columns((0, 8, 1.0))
    for noise, unfold_batch, faceid_v2 in ((0.5, False, False), (0.0, True, True), (1.0, True, False)):
        (entry,) = pack.regional_nodes.RegionalIPAdapterMask.doit(left, image, 0.7, noise, "linear", 0.0, 1.0, unfold_batch, faceid_v2, 1.0, "concat")
        applied_by_the_old_node(pack, entry)
    assert ipadapter_nodes[0] == ipadapter_nodes[1] == ipadapter_nodes[2]


def test_regional_adapter_mixes_ipadapter_plus_and_pulid_on_one_apply_node_in_either_order(pack, ipadapter_nodes, pulid_embeds, monkeypatch):
    import nodes
    key = pack.regional_adapters.PULID_SDXL_LAYERS[0]

    class IPAdapterAdvanced:
        """Patches as IPAdapter Plus does: a new Attn2Replace, or add() to the patch it finds."""
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"weight_type": (["linear"],)}}

        def apply_ipadapter(self, model, **inputs):
            model = model.clone()
            if key in attn2(model):
                attn2(model)[key].add("ipadapter")
            else:
                model.set_model_attn2_replace(ForeignAttn2Replace(), *key)
            return (model,)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterAdvanced", IPAdapterAdvanced)
    face_a, face_b = faces(2)
    a = regional(pack, ipadapter_pipe(insightface=None), 0.7, image=face_a, mask=columns((0, 8, 1.0)))
    b = regional(pack, pulid(pack), image=face_b, mask=columns((8, 16, 1.0)))
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(sdxl_model(), regional_adapter1=a, regional_adapter2=b)
    assert attn2(model)[key].previous.callback == ["foreign"] and attn2(model)[key].callback == [pack.regional_adapters.pulid_attention]
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(sdxl_model(), regional_adapter1=b, regional_adapter2=a)
    assert attn2(model)[key].previous is None and attn2(model)[key].callback == [pack.regional_adapters.pulid_attention, "ipadapter"]


KINDS = {"IPAdapter Plus": lambda pack: ipadapter_pipe(), "PuLID": pulid, "InstantID": instantid, "Redux": redux, "IPAdapter SD3.5": sd35}


@pytest.mark.parametrize("kind", list(KINDS))
def test_regional_adapter_of_a_kind_that_needs_a_reference_picture_says_so_when_image_is_not_linked(pack, ipadapter_nodes, kind):
    with pytest.raises(Exception, match=re.escape(f"Regional Adapter ({kind}): link `image`, the reference picture.")):
        regional(pack, KINDS[kind](pack), mask=columns((0, 8, 1.0)))


PULID, INSTANTID_CN = "ip-adapter_pulid_sdxl_fp16.safetensors", "diffusion_pytorch_model.safetensors"


@pytest.fixture
def face_loaders(pack, tmp_path, monkeypatch):
    """The PuLID file that PuLID Model Helper reads, and stand-ins for what the loaders of PuLID read; the loads."""
    (tmp_path / "pulid").mkdir()
    safetensors.torch.save_file({"image_proj.mapping_0.0.weight": torch.zeros(1)}, str(tmp_path / "pulid" / PULID))
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "pulid", ([str(tmp_path / "pulid")], pack.folder_paths.supported_pt_extensions))
    calls = []

    class FaceAnalysis:
        def __init__(self, name, root, providers):
            calls.append("insightface")
            self.det_model = SimpleNamespace(input_size=None)

        def prepare(self, ctx_id, det_size):
            pass

        def get(self, picture):
            return ["face"]

    monkeypatch.setattr(pack.regional_adapters, "pulid_sdxl_model", lambda pulid_file: calls.append("pulid") or torch.nn.Linear(1, 1))
    monkeypatch.setattr(pack.regional_adapters, "eva_clip_model", lambda: calls.append("eva_clip") or torch.nn.Linear(1, 1))
    monkeypatch.setattr(pack.regional_adapters, "FaceAnalysis", FaceAnalysis)
    return calls


def test_two_regions_of_one_pulid_helper_with_two_pulid_pipe_options_load_the_models_once_in_comfyuis_executor(pack, comfyui, face_loaders, pulid_embeds, monkeypatch):
    import nodes
    stand_ins = {"UnitModel": (sdxl_model, None, "MODEL"), "UnitImage": (lambda value: torch.full((1, 8, 8, 3), value), {"value": ("FLOAT", {"default": 0.0})}, "IMAGE")}
    for name, (function, inputs, output) in stand_ins.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, stand_in_node(name, function, inputs, output))
    prompt = {
        "1": {"class_type": "UnitModel", "inputs": {}},
        "2": {"class_type": "PulidModelHelper //Inspire", "inputs": {"pulid_file": PULID, "provider": "CPU", "cache_mode": "none"}},
        "3": {"class_type": "PulidPipeOptions //Inspire", "inputs": {"pulid_pipe": ["2", 0], "method": "style"}},
        "4": {"class_type": "PulidPipeOptions //Inspire", "inputs": {"pulid_pipe": ["2", 0], "method": "neutral"}},
        "5": {"class_type": "UnitImage", "inputs": {"value": 0.25}},
        "6": {"class_type": "UnitImage", "inputs": {"value": 0.75}},
        "7": {"class_type": "RegionalAdapter //Inspire", "inputs": {"adapter_pipe": ["3", 0], "weight": 1.0, "start_at": 0.0, "end_at": 1.0, "image": ["5", 0]}},
        "8": {"class_type": "RegionalAdapter //Inspire", "inputs": {"adapter_pipe": ["4", 0], "weight": 0.5, "start_at": 0.0, "end_at": 1.0, "image": ["6", 0]}},
        "9": {"class_type": "ApplyRegionalAdapters //Inspire", "inputs": {"model": ["1", 0], "regional_adapter1": ["7", 0], "regional_adapter2": ["8", 0]}},
        "10": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit model", "tag": "unit", "data": ["9", 0]}},
    }
    comfyui.execute(prompt, ["10"])
    assert face_loaders == ["pulid", "eva_clip", "insightface"]
    assert sorted(call[0] for call in pulid_embeds) == ["neutral", "style"]
    _, (_, model) = pack.backend_support.cache["unit model"]
    patch = attn2(model)[pack.regional_adapters.PULID_SDXL_LAYERS[0]]
    assert [(kwargs["weight"], kwargs["ortho"]) for kwargs in patch.kwargs] == [(1.0, True), (0.5, False)]


def test_regional_adapter_takes_the_pipe_of_every_node_that_gives_one(pack):
    pipes = set(pack.mappings["RegionalAdapter //Inspire"].INPUT_TYPES()["required"]["adapter_pipe"][0].split(","))
    givers = ["IPAdapterModelHelper //Inspire", "IPAdapterModelHelperManual //Inspire", "ToIPAdapterPipe //Inspire", "IPAdapterPipeOptions //Inspire",
              "PulidModelHelper //Inspire", "PulidPipeOptions //Inspire", "InstantIDModelHelper //Inspire", "InstantIDPipeOptions //Inspire", "ReduxModelHelper //Inspire"]
    assert {pack.mappings[node].RETURN_TYPES[0] for node in givers} == pipes == {"IPADAPTER_PIPE", "PULID_PIPE", "INSTANTID_PIPE", "REDUX_PIPE"}


@pytest.mark.parametrize("node,pipe", [("IPAdapterPipeOptions //Inspire", "ipadapter_pipe"), ("PulidPipeOptions //Inspire", "pulid_pipe"),
                                       ("InstantIDPipeOptions //Inspire", "instantid_pipe")])
def test_each_pipe_options_node_takes_and_gives_one_pipe_of_its_kind(pack, node, pipe):
    node = pack.mappings[node]
    required = node.INPUT_TYPES()["required"]
    assert next(iter(required)) == pipe and node.RETURN_TYPES == (required[pipe][0],) and node.CATEGORY == "InspirePack/Regional"


def test_the_regional_ipadapter_nodes_are_deprecated_and_the_general_path_is_not(pack):
    assert {key for key, node in pack.mappings.items() if getattr(node, "DEPRECATED", False)} == {
        "RegionalIPAdapterMask //Inspire", "RegionalIPAdapterColorMask //Inspire", "RegionalIPAdapterEncodedMask //Inspire",
        "RegionalIPAdapterEncodedColorMask //Inspire", "ApplyRegionalIPAdapters //Inspire"}


def conditioning():
    return [[torch.ones(1, 2, 3), {"area": (8, 16, 0, 8), "strength": 1.0, "control": "net", "control_apply_to_uncond": True}],
            [torch.zeros(1, 2, 3), {"pooled_output": "pooled"}]]


def test_remove_controlnet_takes_the_controlnet_off_each_conditioning(pack):
    given = conditioning()
    before = copy.deepcopy(given)
    (out,) = pack.prompt_support.RemoveControlNet().doit(given)
    assert [entry[1] for entry in out] == [{"area": (8, 16, 0, 8), "strength": 1.0}, {"pooled_output": "pooled"}]
    assert out[0][0] is given[0][0]
    assert [entry[1] for entry in given] == [entry[1] for entry in before]


def test_conditioning_upscale_scales_the_area_and_rounds_it_up_to_eight(pack):
    given = conditioning()
    (out,) = pack.conditioning_nodes.ConditioningUpscale.upscale(given, 2)
    assert out[0][1]["area"] == (16, 32, 0, 16)
    assert pack.conditioning_nodes.ConditioningUpscale.upscale([[torch.ones(1), {"area": (3, 5, 1, 2)}]], 3)[0][0][1]["area"] == (16, 16, 8, 8)
    assert out[1][1] == {"pooled_output": "pooled"}
    assert given[0][1]["area"] == (8, 16, 0, 8)


def test_conditioning_stretch_moves_the_area_from_one_resolution_to_another(pack):
    given = conditioning()
    given[0][1]["area"] = (8, 16, 24, 8)
    (out,) = pack.conditioning_nodes.ConditioningStretch.upscale(given, 512, 512, 1024, 2048)
    assert out[0][1]["area"] == (32, 32, 96, 16)
    assert given[0][1]["area"] == (8, 16, 24, 8)
    assert out[1][1] == {"pooled_output": "pooled"}


def test_conditioning_upscale_and_stretch_leave_an_area_given_in_percentages_alone(pack):
    import nodes
    (given,) = nodes.ConditioningSetAreaPercentage().append([[torch.ones(1, 2, 3), {}]], 0.5, 0.25, 0.1, 0.2, 1.0)
    assert given[0][1]["area"] == ("percentage", 0.25, 0.5, 0.2, 0.1)
    (upscaled,) = pack.conditioning_nodes.ConditioningUpscale.upscale(given, 2)
    (stretched,) = pack.conditioning_nodes.ConditioningStretch.upscale(given, 512, 512, 1024, 768)
    assert upscaled[0][1]["area"] == given[0][1]["area"]
    assert stretched[0][1]["area"] == given[0][1]["area"]


class ConditioningMultiplierStandIn:
    """ConditioningMultiplier_PoP of comfy_PoP: each tensor of the conditioning times the multiplier."""
    def multiply_conditioning_strength(self, conditioning, multiplier):
        return ([[tensor * multiplier, dict(extra)] for tensor, extra in conditioning],)


@pytest.fixture
def concat(pack, comfyui, monkeypatch):
    """Runs Concat Conditionings with Multiplier in ComfyUI's executor on conditionings that hold 1, 2, 3, ... and returns its output.
    A multiplier given as "linked" comes from a Float node that holds 0.5."""
    import nodes

    class Prompt:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"value": ("FLOAT", {"default": 1.0})}}
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "doit"

        def doit(self, value):
            return ([[torch.full((1, 2, 3), value), {}]],)

    class Float:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"value": ("FLOAT", {"default": 1.0})}}
        RETURN_TYPES = ("FLOAT",)
        FUNCTION = "doit"

        def doit(self, value):
            return (value,)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ConditioningMultiplier_PoP", ConditioningMultiplierStandIn)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitPrompt", Prompt)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitFloat", Float)

    def run(count, **multipliers):
        prompt = {str(i): {"class_type": "UnitPrompt", "inputs": {"value": float(i)}} for i in range(1, count + 1)}
        prompt["10"] = {"class_type": "UnitFloat", "inputs": {"value": 0.5}}
        inputs = {name: ["10", 0] if value == "linked" else value for name, value in multipliers.items()}
        inputs |= {f"conditioning{i}": [str(i), 0] for i in range(1, count + 1)}
        prompt["20"] = {"class_type": "ConcatConditioningsWithMultiplier //Inspire", "inputs": inputs}
        prompt["30"] = {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit concat", "tag": "unit", "data": ["20", 0]}}
        comfyui.execute(prompt, ["30"])
        ((_, (_, (_, out))),) = pack.backend_support.cache.items()
        return out
    return run


def rows(*values):
    return torch.cat([torch.full((1, 2, 3), value) for value in values], 1)


def test_concat_conditionings_with_multiplier_serves_conditioning1_and_multiplier1(pack):
    import json
    assert json.loads(json.dumps(pack.mappings["ConcatConditioningsWithMultiplier //Inspire"].INPUT_TYPES())) == {
        "required": {"conditioning1": ["CONDITIONING"]}, "optional": {"multiplier1": ["FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}]}}


def test_concat_conditionings_with_multiplier_multiplies_each_conditioning_by_its_multiplier(concat):
    out = concat(3, multiplier1="linked", multiplier2=1.5, multiplier3=2.0)
    assert len(out) == 1 and torch.equal(out[0][0], rows(0.5, 3.0, 6.0))


def test_concat_conditionings_with_multiplier_takes_1_for_a_multiplier_the_prompt_does_not_hold(concat):
    out = concat(3, multiplier1=0.5)
    assert torch.equal(out[0][0], rows(0.5, 2.0, 3.0))


def test_concat_conditionings_with_multiplier_multiplies_a_single_conditioning(concat):
    out = concat(1, multiplier1=0.5)
    assert torch.equal(out[0][0], rows(0.5))


def regional_by_color(pack, pipe, mask_color, weight=1.0, start_at=0.0, end_at=1.0, **optional):
    return pack.regional_nodes.RegionalAdapterColorMaskNode.doit(pipe, color_image(), mask_color, weight, start_at, end_at, **optional)


def test_regional_adapter_by_color_mask_has_the_inputs_of_regional_adapter_with_a_color_picture_and_a_color_in_place_of_the_mask(pack):
    node = pack.mappings["RegionalAdapterColorMask //Inspire"]
    inputs, regional_adapter = node.INPUT_TYPES(), pack.mappings["RegionalAdapter //Inspire"].INPUT_TYPES()
    assert list(inputs["required"]) == ["adapter_pipe", "color_mask", "mask_color", "weight", "start_at", "end_at"] and list(inputs["optional"]) == ["image"]
    assert set(inputs["required"]["adapter_pipe"][0].split(",")) == {"IPADAPTER_PIPE", "PULID_PIPE", "INSTANTID_PIPE", "REDUX_PIPE"}
    assert inputs["required"]["color_mask"] == ("IMAGE",) and inputs["required"]["mask_color"] == ("STRING", {"multiline": False, "default": "#FFFFFF"})
    assert [inputs["required"][name] for name in ("weight", "start_at", "end_at")] == [regional_adapter["required"][name] for name in ("weight", "start_at", "end_at")]
    assert inputs["optional"]["image"] == regional_adapter["optional"]["image"]
    assert (node.RETURN_TYPES, node.CATEGORY, pack.display_names["RegionalAdapterColorMask //Inspire"]) == (
        ("REGIONAL_ADAPTER", "MASK"), "InspirePack/Regional", "Regional Adapter By Color Mask (Inspire)")


@pytest.mark.parametrize("color", ["#FF0000", "red", "16711680"])
def test_regional_adapter_by_color_mask_gives_the_ipadapter_plus_call_and_the_mask_of_regional_ipadapter_by_color_mask(pack, ipadapter_nodes, color):
    image = torch.ones(1, 8, 8, 3)
    entry, mask = regional_by_color(pack, ipadapter_pipe(), color, 0.6, 0.1, 0.9, image=image)
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=entry)
    (old, old_mask) = pack.regional_nodes.RegionalIPAdapterColorMask.doit(color_image(), color, image, 0.6, 0.5, "linear", 0.1, 0.9, False, False, 1.0, "concat")
    assert applied_by_the_old_node(pack, old) == model == ("base", "advanced")
    assert torch.equal(mask, columns((0, 4, 1.0))) and torch.equal(old_mask, mask)
    (_, _, new_inputs), (_, _, old_inputs) = ipadapter_nodes
    assert new_inputs.pop("attn_mask") is mask and torch.equal(old_inputs.pop("attn_mask"), mask) and new_inputs == old_inputs


def test_regional_adapter_by_color_mask_with_the_embeds_of_ipadapter_pipe_options_gives_the_call_of_regional_ipadapter_encoded_by_color_mask(pack, ipadapter_nodes):
    embeds, neg_embeds = torch.ones(1, 4, 8), torch.zeros(1, 4, 8)
    (pipe,) = pack.regional_nodes.IPAdapterPipeOptions.doit(ipadapter_pipe(), "ease in", 1.0, "concat", embeds=embeds, neg_embeds=neg_embeds)
    entry, mask = regional_by_color(pack, pipe, "#00FF00", 0.7, 0.1, 0.9)
    pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), regional_adapter1=entry)
    (old, _) = pack.regional_nodes.RegionalIPAdapterEncodedColorMask.doit(color_image(), "#00FF00", embeds, 0.7, "ease in", 0.1, 0.9, False, neg_embeds)
    applied_by_the_old_node(pack, old)
    (new_name, _, new_inputs), (old_name, _, old_inputs) = ipadapter_nodes
    assert new_name == old_name == "embeds" and torch.equal(mask, columns((4, 8, 1.0)))
    assert new_inputs.pop("attn_mask") is mask and torch.equal(old_inputs.pop("attn_mask"), mask) and new_inputs == old_inputs


def test_regional_adapter_by_color_mask_gives_a_pulid_region_what_regional_adapter_gives_it_with_the_mask_of_that_color(pack, pulid_embeds):
    (face,) = faces(1)
    (style,) = pack.regional_adapters.PulidPipeOptions.doit(pulid(pack), "style")
    entry, mask = regional_by_color(pack, style, "white", 0.8, 0.1, 0.9, image=face)
    same = regional(pack, style, 0.8, 0.1, 0.9, image=face, mask=columns((8, 12, 1.0)))
    model, _, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(sdxl_model(), "positive", "negative", regional_adapter1=entry, regional_adapter2=same)
    assert [call[0] for call in pulid_embeds] == ["style", "style"] and all(call[1] is face for call in pulid_embeds)
    by_color, by_mask = attn2(model)[pack.regional_adapters.PULID_SDXL_LAYERS[0]].kwargs
    settings = ("weight", "ortho", "ortho_v2", "sigma_start", "sigma_end")
    assert [by_color[k] for k in settings] == [by_mask[k] for k in settings] and (by_color["weight"], by_color["ortho"]) == (0.8, True)
    assert torch.equal(by_color["application"].mask, mask) and torch.equal(mask, by_mask["application"].mask)


@pytest.mark.parametrize("kind", list(KINDS))
def test_regional_adapter_by_color_mask_takes_the_pipe_of_each_kind_and_limits_its_entry_to_the_color(pack, ipadapter_nodes, pulid_embeds, kind):
    (face,) = faces(1)
    entry, mask = regional_by_color(pack, KINDS[kind](pack), "#FF0000", image=face)
    assert entry.mask is mask and torch.equal(mask, columns((0, 4, 1.0)))
    with pytest.raises(Exception, match=re.escape(f"Regional Adapter ({kind}): link `image`, the reference picture.")):
        regional_by_color(pack, KINDS[kind](pack), "#FF0000")


BLOCK = ("input", 4, 0)


class StackedPatch:
    """Attn2Replace of IPAdapter Plus, PuLID_ComfyUI and ComfyUI InstantID."""
    def __init__(self, weight, mask=None):
        self.weights = [weight]
        self.masks = [mask]

    def add(self, weight, mask=None):
        self.weights.append(weight)
        self.masks.append(mask)

    def __call__(self, q, k, v, extra_options):
        from comfy.ldm.modules.attention import optimized_attention
        out = optimized_attention(q, k, v, extra_options["n_heads"])
        _, _, height, width = extra_options["original_shape"]
        rows = math.isqrt(q.shape[1] * height // width)
        for weight, mask in zip(self.weights, self.masks):
            out = out + (weight if mask is None else weight * torch.nn.functional.interpolate(mask[None], size=(rows, q.shape[1] // rows), mode="area").reshape(1, -1, 1))
        return out


def stacking_apply(model, weight, mask=None):
    """What the apply functions of those packs do: clone the model, then add() to the attn2 patch of the block or set a new one."""
    model = model.clone()
    attn2 = model.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})
    if BLOCK in attn2:
        attn2[BLOCK].add(weight, mask=mask)
    else:
        model.set_model_attn2_replace(StackedPatch(weight, mask), *BLOCK)
    return model


def weights(model):
    return model.model_options["transformer_options"]["patches_replace"]["attn2"][BLOCK].weights


def model_patcher():
    import comfy.model_patcher
    return comfy.model_patcher.ModelPatcher(torch.nn.Linear(1, 1), torch.device("cpu"), torch.device("cpu"))


@pytest.fixture
def stacking_nodes(pack, monkeypatch):
    """Stand-ins for the apply nodes of IPAdapter Plus and ComfyUI InstantID that patch a model as stacking_apply does."""
    import nodes

    class IPAdapterAdvanced:
        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"weight_type": (["linear"],)}}

        def apply_ipadapter(self, model, weight, attn_mask, **inputs):
            return (stacking_apply(model, weight, attn_mask),)

    class InstantIDAttentionPatch:
        def patch_attention(self, instantid, insightface, image, model, weight, start_at, end_at, noise=0.0, mask=None):
            return (None if model is None else stacking_apply(model, weight, mask)), {"cond": image}

    class FaceKeypointsPreprocessor:
        def preprocess_image(self, faceanalysis, image):
            return (image + 1.0,)

    class ApplyInstantIDControlNet:
        def apply_controlnet(self, face_embeds, control_net, image_kps, positive, negative, strength, start_at, end_at, mask=None):
            return with_the_mask_of_apply_instantid_controlnet(positive, mask), negative

    for node in (IPAdapterAdvanced, InstantIDAttentionPatch, FaceKeypointsPreprocessor, ApplyInstantIDControlNet):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, node.__name__, node)


STACKING_KINDS = {"IPAdapter Plus": lambda pack: ipadapter_pipe(insightface=None), "InstantID": instantid}
PROMPT = [[torch.zeros(1, 2, 4), {}]]


def entry_of(pack, kind, weight, side):
    mask = columns((0, 8, 1.0)) if side == "left" else columns((8, 16, 1.0))
    return regional(pack, STACKING_KINDS[kind](pack), weight, image=torch.full((1, 8, 8, 3), 0.5), mask=mask)


def apply_entry(pack, model, kind, weight):
    return pack.regional_nodes.ApplyRegionalAdapters.doit(model, PROMPT, PROMPT, regional_adapter1=entry_of(pack, kind, weight, "right"))[0]


@pytest.mark.parametrize("kind", list(STACKING_KINDS))
@pytest.mark.parametrize("upstream", ["Apply Regional Adapters", "the apply node of the kind's pack"])
def test_a_rerun_with_another_weight_on_a_model_that_carries_a_patch_of_the_kind_equals_a_fresh_run_and_leaves_that_model_as_it_was(pack, stacking_nodes, kind, upstream):
    if upstream == "Apply Regional Adapters":
        first = pack.regional_nodes.ApplyRegionalAdapters.doit(model_patcher(), PROMPT, PROMPT, regional_adapter1=entry_of(pack, kind, 0.7, "left"))[0]
    else:
        first = stacking_apply(model_patcher(), 0.7)
    apply_entry(pack, first, kind, 1.0)
    rerun = apply_entry(pack, first, kind, 0.5)
    assert weights(first) == [0.7]
    assert weights(rerun) == [0.7, 0.5]


def test_a_rerun_of_apply_regional_adapters_on_the_model_of_apply_regional_ipadapters_equals_a_fresh_run(pack, stacking_nodes):
    (left,) = pack.regional_nodes.RegionalIPAdapterMask.doit(columns((0, 8, 1.0)), torch.ones(1, 8, 8, 3), 0.7, 0.5, "linear", 0.0, 1.0, False)
    (first,) = pack.regional_nodes.ApplyRegionalIPAdapters.doit(ipadapter_pipe=ipadapter_pipe(model_patcher(), insightface=None), regional_ipadapter1=left)
    apply_entry(pack, first, "IPAdapter Plus", 1.0)
    rerun = apply_entry(pack, first, "IPAdapter Plus", 0.5)
    assert weights(first) == [0.7]
    assert weights(rerun) == [0.7, 0.5]


def test_entries_of_one_apply_node_still_add_to_one_patch_in_the_order_of_its_inputs(pack, stacking_nodes):
    a, b, c = (entry_of(pack, kind, weight, side) for kind, weight, side in (("IPAdapter Plus", 0.7, "left"), ("InstantID", 1.0, "right"), ("IPAdapter Plus", 0.8, "left")))
    model = pack.regional_nodes.ApplyRegionalAdapters.doit(model_patcher(), PROMPT, PROMPT, regional_adapter1=a, regional_adapter2=b, regional_adapter3=c)[0]
    assert weights(model) == [0.7, 1.0, 0.8]


def test_ipadapter_plus_adds_to_a_copy_of_the_pulid_patch_of_a_model_that_went_through_another_apply_regional_adapters(pack, stacking_nodes, pulid_embeds):
    key = pack.regional_adapters.PULID_SDXL_LAYERS[0]
    first = pack.regional_nodes.ApplyRegionalAdapters.doit(sdxl_model(), regional_adapter1=regional(pack, pulid(pack), image=faces(1)[0], mask=columns((0, 8, 1.0))))[0]
    pulid_patch = attn2(first)[key]
    for weight in (1.0, 0.5):
        model = apply_entry(pack, first, "IPAdapter Plus", weight)
    assert attn2(first)[key] is pulid_patch and pulid_patch.callback == [pack.regional_adapters.pulid_attention] and len(pulid_patch.kwargs) == 1
    assert attn2(model)[key].callback == [pack.regional_adapters.pulid_attention, 0.5]  # the stand-in adds its weight as its callback


REGION_PROMPT = prompt_filled_with(0.5)
LEFT_HALF, RIGHT_HALF = columns((0, 8, 1.0)), columns((8, 16, 1.0))
FIRST_BLOCK, SECOND_BLOCK = SD15_BLOCKS_IN_VECTOR_ORDER[:2]


STD_AT_WHICH_A_LORA_CHANGES_THE_ENCODING = 0.5


def small_clip():
    import comfy.sd
    from comfy.sd1_clip import SD1ClipModel, SD1Tokenizer
    config = {"hidden_size": SIZE, "intermediate_size": SIZE, "num_attention_heads": 1, "num_hidden_layers": 1}
    clip = comfy.sd.CLIP(SimpleNamespace(params={}, clip=SD1ClipModel, tokenizer=SD1Tokenizer), model_options={"clip_l_model_config": config, "dtype": torch.float32})
    for weight in clip.cond_stage_model.state_dict().values():
        weight.normal_(0.0, STD_AT_WHICH_A_LORA_CHANGES_THE_ENCODING)
    return clip


@pytest.fixture
def tiny_two_loras(pack, tmp_path, monkeypatch):
    tiny = tiny_models(SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE])
    tiny.clip = small_clip()
    other_lora = {name: torch.randn_like(value) for name, value in tiny.lora.items()}
    safetensors.torch.save_file(other_lora, str(tmp_path / "unit-other.safetensors"))
    return SimpleNamespace(**vars(tiny), other_lora=other_lora, lora_name=saved_lora(pack, tiny.lora, tmp_path, monkeypatch))


def load_loras(model, *loras_and_strengths):
    from comfy.sd import load_lora_for_models
    for lora, strength in loras_and_strengths:
        model, _ = load_lora_for_models(model, None, lora, strength, 0.0)
    return model


def image_attention_lora(model):
    layer = "diffusion_model.double_blocks.0.img_attn.qkv"
    out_features, in_features = model.get_model_object(f"{layer}.weight").shape
    return {f"{layer}.lora_up.weight": torch.randn(out_features, 2) * 0.3, f"{layer}.lora_down.weight": torch.randn(2, in_features) * 0.3}


def load_image_attention_lora_in_bypass_mode(model):
    from comfy.sd import load_bypass_lora_for_models
    return load_bypass_lora_for_models(model, None, image_attention_lora(model), 0.8, 0.0)[0]


def merge_with_a_model_that_has_a_lora(model):
    from comfy_extras.nodes_model_merging import ModelMergeSimple
    return ModelMergeSimple().merge(model, load_loras(model, (image_attention_lora(model), 0.8)), 0.25)[0]


def with_attention_settings(lora):
    settings = torch.tensor(list(b'{"attention": "comfy_kitchen_int8"}'), dtype=torch.uint8)
    return lora | {"diffusion_model.double_blocks.0.comfy_attention.config": settings}


def load_image_attention_lora_with_attention_settings(model):
    return load_loras(model, (with_attention_settings(image_attention_lora(model)), 0.8))


def set_model_sampling(model):
    from comfy_extras.nodes_model_advanced import ModelSamplingFlux
    return ModelSamplingFlux().patch(model, 1.15, 0.5, 1024, 1024)[0]


def weights_while_sampling(model, hooks=None):
    import comfy.hooks
    model = model.clone()
    model.patch_model()
    if hooks is not None:
        model.register_all_hook_patches(hooks, comfy.hooks.create_target_dict(comfy.hooks.EnumWeightTarget.Model))
        model.patch_hooks(hooks)
    found = {key: value.clone() for key, value in model.model.state_dict().items()}
    model.unpatch_hooks()
    model.unpatch_model()
    return found


def changed_weights(got, base):
    return [key for key in base if not torch.equal(got[key], base[key])]


def apply_and_check_left_half(pack, model, entry):
    model, (region_positive, plain_positive), (region_negative, plain_negative) = pack.regional_nodes.ApplyRegionalAdapters.doit(
        model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entry)
    for conditioning, mask in ((region_positive, LEFT_HALF), (region_negative, LEFT_HALF), (plain_positive, RIGHT_HALF), (plain_negative, RIGHT_HALF)):
        assert torch.equal(conditioning[1]["mask"], mask)
    assert plain_positive[0] is PLAIN_PROMPT[0][0] and plain_negative[0] is region_negative[0] is NEGATIVE_PROMPT[0][0]
    assert "hooks" not in plain_positive[1] and "hooks" not in plain_negative[1]
    # the sampler runs the prompt and the negative prompt in one call when they share one HookGroup
    assert region_positive[1].get("hooks") is region_negative[1].get("hooks")
    return model, region_positive[0], region_positive[1].get("hooks")


def wildcard_widgets(text, mode="fixed"):
    return {"wildcard_text": "a text that is not populated", "populated_text": text, "mode": mode, "Select to add LoRA": "Select the LoRA to add to the text",
            "Select to add Wildcard": "Select the Wildcard to add to the text", "seed": 3, "unique_id": "9"}


@pytest.fixture
def region_of_text(pack, comfyui, wildcards, monkeypatch):
    import nodes
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ImpactWildcardEncode", SimpleNamespace(process_with_loras=wildcards.process_with_loras))
    return lambda model, clip, text, mask=LEFT_HALF: pack.regional_nodes.RegionalWildcardEncode.doit(model=model, clip=clip, mask=mask, **wildcard_widgets(text))[0]


def assert_region_has_the_weights_of(pack, base, entry, model_with_loras):
    without_loras, expected = weights_while_sampling(base), weights_while_sampling(model_with_loras)
    applied, _, hooks = apply_and_check_left_half(pack, base, entry)
    assert_same_weights(weights_while_sampling(applied, hooks), expected)
    assert_same_weights(weights_while_sampling(applied), without_loras)
    return changed_weights(expected, without_loras)


def test_regional_wildcard_encode_has_the_widgets_of_wildcard_encode_without_those_of_its_encoder(pack):
    wildcard_encode = pack.mappings["WildcardEncode //Inspire"].INPUT_TYPES()["required"]
    widgets = ["wildcard_text", "populated_text", "mode", "Select to add LoRA", "Select to add Wildcard", "seed"]
    assert list(wildcard_encode) == ["model", "clip", "token_normalization", "weight_interpretation"] + widgets
    for node, region_inputs in (("RegionalWildcardEncode //Inspire", ["mask"]), ("RegionalWildcardEncodeColorMask //Inspire", ["color_mask", "mask_color"])):
        inputs = pack.mappings[node].INPUT_TYPES()
        assert list(inputs["required"]) == ["model", "clip"] + region_inputs + widgets and inputs["hidden"] == {"unique_id": "UNIQUE_ID"}
        assert [inputs["required"][name] for name in widgets] == [wildcard_encode[name] for name in widgets]


@pytest.mark.parametrize("base_strength,strengths", [(None, (0.8, 0.3)), (None, (0.8, 0.8)), (0.6, (0.8, 0.3))], ids=["two strengths", "one strength", "a model with a LoRA"])
def test_regional_wildcard_encode_gives_its_region_the_loras_of_its_tags_and_its_text_encoded_with_them_and_leaves_its_model_and_clip_as_they_were(pack, region_of_text, tiny_two_loras, base_strength, strengths):
    from comfy.sd import load_lora_for_models
    base, clip = tiny_two_loras.model, tiny_two_loras.clip
    if base_strength is not None:
        base, clip = load_lora_for_models(base, clip, tiny_two_loras.other_lora, base_strength, base_strength)
    model_with_loras, clip_with_loras = base, clip
    for lora, strength, strength_clip in zip((tiny_two_loras.lora, tiny_two_loras.other_lora), strengths, (0.5, 0.4)):
        model_with_loras, clip_with_loras = load_lora_for_models(model_with_loras, clip_with_loras, lora, strength, strength_clip)
    weights_before, prompt_before = weights_while_sampling(base), encoded(clip, "a fox")

    entry = region_of_text(base, clip, f"a fox <lora:unit-tiny:{strengths[0]}:0.5> <lora:unit-other:{strengths[1]}:0.4>")
    assert len(assert_region_has_the_weights_of(pack, base, entry, model_with_loras)) == len(SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE])
    torch.testing.assert_close(prompt_of_the_region(pack, base, entry), encoded(clip_with_loras, "a fox"))
    assert_same_weights(weights_while_sampling(base), weights_before)
    torch.testing.assert_close(encoded(clip, "a fox"), prompt_before)
    assert (encoded(clip_with_loras, "a fox")[0] - prompt_before[0]).abs().max() > 0.01


def test_regional_wildcard_encode_encodes_what_wildcard_encode_encodes_for_a_text_with_break_and_options_at_its_seed(pack, region_of_text, wildcards, tiny_two_loras):
    text = "a {red|blue|green|white} fox <lora:unit-tiny:0.8:0.5> BREAK in {snow|rain|fog}"
    assert wildcards.process(text, 3) != wildcards.process(text, 5)
    _, _, ((prompt, values),) = wildcards.process_with_loras(wildcard_opt=text, model=tiny_two_loras.model, clip=tiny_two_loras.clip, seed=3)
    assert prompt.shape[1] == 2 * 77
    torch.testing.assert_close(prompt_of_the_region(pack, tiny_two_loras.model, region_of_text(tiny_two_loras.model, tiny_two_loras.clip, text)), (prompt, values["pooled_output"]))


def test_regional_wildcard_encode_gives_its_region_the_block_weights_of_a_tag_with_lbw(pack, region_of_text, tiny_two_loras):
    entry = region_of_text(tiny_two_loras.model, tiny_two_loras.clip, f"a fox <lora:unit-tiny:0.8:0.5:LBW={HOOK_VECTOR};>")
    lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
    model_with_lora, clip_with_lora = pack.lora_block_weight.ApplyLBW.doit(tiny_two_loras.model, tiny_two_loras.clip, 0.8, 0.5, lbw_model)
    assert assert_region_has_the_weights_of(pack, tiny_two_loras.model, entry, model_with_lora)
    torch.testing.assert_close(prompt_of_the_region(pack, tiny_two_loras.model, entry), encoded(clip_with_lora, "a fox"))


@pytest.mark.parametrize("change_base", [merge_with_a_model_that_has_a_lora, load_image_attention_lora_in_bypass_mode, load_image_attention_lora_with_attention_settings, set_model_sampling],
                         ids=["a merge", "a LoRA in bypass mode", "a LoRA with attention settings", "ModelSamplingFlux"])
def test_regional_wildcard_encode_gives_its_region_only_its_tags_on_a_model_that_already_has_what_cannot_be_limited_to_a_region(pack, region_of_text, tmp_path, monkeypatch, change_base):
    base = change_base(small_flux1([2, 2, 2], "double"))
    assert base.patches or base.injections or base.object_patches
    lora = image_attention_lora(base)
    saved_lora(pack, lora, tmp_path, monkeypatch)
    entry = region_of_text(base, small_clip(), "a fox <lora:unit-tiny:0.8>")
    assert assert_region_has_the_weights_of(pack, base, entry, load_loras(base, (lora, 0.8))) == ["diffusion_model.double_blocks.0.img_attn.qkv.weight"]


def test_apply_regional_adapters_takes_a_wildcard_region_on_a_model_with_a_lora_the_model_of_the_region_lacks(pack, region_of_text, tiny_two_loras):
    entry = region_of_text(tiny_two_loras.model, tiny_two_loras.clip, "a fox <lora:unit-tiny:0.8>")
    model_for_the_picture = load_loras(tiny_two_loras.model, (tiny_two_loras.other_lora, 0.6))
    assert assert_region_has_the_weights_of(pack, model_for_the_picture, entry, load_loras(model_for_the_picture, (tiny_two_loras.lora, 0.8)))


def test_regional_wildcard_encode_patches_a_weight_in_the_order_of_its_tags(pack, region_of_text, tiny_two_loras, tmp_path):
    def lora_of(lora, *blocks):
        return {name: value for name, value in lora.items() if name.startswith(tuple(f"lora_unet_{block.replace('.', '_')}.lora_" for block in blocks))}

    loras = [("first", lora_of(tiny_two_loras.lora, FIRST_BLOCK), 0.8), ("overwriting", {f"lora_unet_{SECOND_BLOCK.replace('.', '_')}.set_weight": torch.randn(SIZE, SIZE)}, 0.5),
             ("last", lora_of(tiny_two_loras.other_lora, FIRST_BLOCK, SECOND_BLOCK), 0.3)]
    for name, lora, _ in loras:
        safetensors.torch.save_file(lora, str(tmp_path / f"unit-{name}.safetensors"))
    entry = region_of_text(tiny_two_loras.model, tiny_two_loras.clip, "a fox" + "".join(f"<lora:unit-{name}:{strength}>" for name, _, strength in loras))
    model_with_loras = load_loras(tiny_two_loras.model, *((lora, strength) for _, lora, strength in loras))
    assert len(assert_region_has_the_weights_of(pack, tiny_two_loras.model, entry, model_with_loras)) == 2


def test_regional_wildcard_encode_keeps_the_part_of_a_weight_and_the_function_of_a_flux_lora_in_the_format_of_diffusers(pack, region_of_text, tmp_path, monkeypatch):
    model = small_flux1([2, 2, 2], "double")
    width = model.get_model_object("diffusion_model.double_blocks.0.img_attn.qkv.weight").shape[1]
    lora = {"transformer.transformer_blocks.0.attn.to_k.lora_A.weight": torch.randn(2, width), "transformer.transformer_blocks.0.attn.to_k.lora_B.weight": torch.randn(width, 2),
            "transformer.norm_out.linear.lora_A.weight": torch.randn(2, width), "transformer.norm_out.linear.lora_B.weight": torch.randn(2 * width, 2)}
    saved_lora(pack, lora, tmp_path, monkeypatch)
    entry = region_of_text(model, small_clip(), "a fox <lora:unit-tiny:0.8>")
    assert sorted(assert_region_has_the_weights_of(pack, model, entry, load_loras(model, (lora, 0.8)))) == [
        "diffusion_model.double_blocks.0.img_attn.qkv.weight", "diffusion_model.final_layer.adaLN_modulation.1.weight"]


def test_a_wildcard_region_without_a_lora_on_the_diffusion_model_has_a_prompt_of_its_own_and_no_hooks(pack, region_of_text, tiny_two_loras, tmp_path):
    from comfy.sd import load_lora_for_models
    text_encoder_lora = {name: value for name, value in tiny_two_loras.lora.items() if name.startswith("lora_te_")}
    safetensors.torch.save_file(text_encoder_lora, str(tmp_path / "unit-text-encoder.safetensors"))
    _, clip_with_lora = load_lora_for_models(None, tiny_two_loras.clip, text_encoder_lora, 0.0, 0.5)
    for text, clip in (("a fox", tiny_two_loras.clip), ("a fox <lora:unit-tiny:0:0.5>", clip_with_lora), ("a fox <lora:unit-text-encoder:0.8:0.5>", clip_with_lora)):
        entry = region_of_text(tiny_two_loras.model, tiny_two_loras.clip, text)
        _, _, hooks = apply_and_check_left_half(pack, tiny_two_loras.model, entry)
        assert hooks is None
        torch.testing.assert_close(prompt_of_the_region(pack, tiny_two_loras.model, entry), encoded(clip, "a fox"))


def test_regional_wildcard_encode_shows_the_text_of_the_run_on_the_page_in_populate_mode_only(pack, region_of_text, wildcards, tiny_two_loras):
    text = "a {red|blue|green|white} fox <lora:unit-tiny:0.8>"
    shown = {"node_id": "9", "widget_name": "populated_text", "type": "text", "data": wildcards.process(text, 3)}
    inputs = {"model": tiny_two_loras.model, "clip": tiny_two_loras.clip}
    for mode, expected in (("populate", [shown]), ("fixed", []), ("reproduce", [])):
        for node, region in ((pack.regional_nodes.RegionalWildcardEncode, {"mask": LEFT_HALF}), (pack.regional_nodes.RegionalWildcardEncodeColorMask, {"color_mask": color_image(), "mask_color": "#FF0000"})):
            pack.prompt_server.sent.clear()
            node.doit(**inputs, **region, **wildcard_widgets(text, mode))
            assert events(pack, "inspire-node-feedback") == expected


def test_regional_wildcard_encode_stops_at_a_tag_whose_loader_gives_another_model(pack, region_of_text, tiny_two_loras, monkeypatch):
    import nodes

    class NunchakuFluxLoraLoader:
        def load_lora(self, model, lora_name, lora_strength):
            return (on_the_cpu(copy.copy(model.model)),)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "NunchakuFluxLoraLoader", NunchakuFluxLoraLoader)
    with pytest.raises(Exception, match=re.escape("Regional Wildcard Encode: a LoRA with `LOADER=` in its tag cannot be limited to a region, because that loader gives another model. "
                                                  "Remove the tag and load the LoRA on the MODEL for Apply Regional Adapters.")):
        region_of_text(tiny_two_loras.model, tiny_two_loras.clip, "a fox <lora:unit-tiny:0.8:LOADER=nunchaku>")


@pytest.mark.parametrize("change_base", [lambda model: model, load_image_attention_lora_with_attention_settings], ids=["a plain model", "a model that already has such a LoRA"])
def test_regional_wildcard_encode_stops_at_a_lora_file_that_replaces_a_part_of_the_model(pack, region_of_text, tmp_path, monkeypatch, change_base):
    model = change_base(small_flux1([2, 2, 2], "double"))
    saved_lora(pack, with_attention_settings(image_attention_lora(model)), tmp_path, monkeypatch)
    with pytest.raises(Exception, match=re.escape("Regional Wildcard Encode: a LoRA of the tags cannot be limited to a region, because its file replaces a part of the model. "
                                                  "Remove its tag and load the LoRA on the MODEL for Apply Regional Adapters.")):
        region_of_text(model, small_clip(), "a fox <lora:unit-tiny:0.8>")


def test_regional_wildcard_encode_asks_to_install_the_impact_pack_when_it_is_missing(pack, monkeypatch):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "ImpactWildcardEncode", raising=False)
    asked = []
    monkeypatch.setattr(pack.utils, "try_install_custom_node", lambda url, msg: asked.append((url, msg)))
    with pytest.raises(Exception, match=re.escape("To use 'Regional Wildcard Encode (Inspire)', you need to install 'Impact Pack'")):
        pack.regional_nodes.RegionalWildcardEncode.doit(model="model", clip="clip", mask=LEFT_HALF, **wildcard_widgets("a fox"))
    assert asked == [("https://github.com/ltdrdata/ComfyUI-Impact-Pack", "To use 'Regional Wildcard Encode (Inspire)' node, 'Impact Pack' extension is required.")]


@pytest.fixture(params=["Make LBW", "Stack LBW"])
def lbw_model(request, pack, tiny_two_loras):
    lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
    if request.param == "Stack LBW":
        other = make_lbw(pack, tiny_two_loras, "unit-other.safetensors", HOOK_VECTOR)
        lbw_model, = pack.lora_block_weight.StackLBW.doit(0.4, 0.6, prev_lbw_model=lbw_model, lbw_model=other)
    return lbw_model


def encoded(clip, text):
    import nodes
    (prompt, values), = nodes.CLIPTextEncode().encode(clip, text)[0]
    return prompt, values["pooled_output"]


def prompt_of_the_region(pack, model, entry):
    _, ((prompt, values), _), _ = pack.regional_nodes.ApplyRegionalAdapters.doit(model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entry)
    return prompt, values["pooled_output"]


def test_regional_lbw_gives_its_region_the_hooks_of_create_hook_lbw_at_strength_model(pack, tiny_two_loras, lbw_model):
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 0.7, 0.5, "a fox")
    applied, _, hooks = apply_and_check_left_half(pack, tiny_two_loras.model, entry)
    expected = weights_while_sampling(tiny_two_loras.model, pack.lora_block_weight.CreateHookLBW.doit(lbw_model, 0.7, 0.0)[0])
    assert_same_weights(weights_while_sampling(applied, hooks), expected)
    assert changed_weights(expected, weights_while_sampling(applied))


def test_regional_lbw_adds_its_loras_to_those_the_model_already_has(pack, tiny_two_loras, lbw_model):
    base = load_loras(tiny_two_loras.model, (tiny_two_loras.other_lora, 0.6))
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 0.7, 0.5, "a fox")
    applied, _, hooks = apply_and_check_left_half(pack, base, entry)
    model_with_both, _ = pack.lora_block_weight.ApplyLBW.doit(base, tiny_two_loras.clip, 0.7, 0.5, lbw_model)
    assert_same_weights(weights_while_sampling(applied, hooks), weights_while_sampling(model_with_both))
    assert_same_weights(weights_while_sampling(applied), weights_while_sampling(base))


@pytest.mark.parametrize("text", ["a fox", ""], ids=["a text", "an empty text"])
def test_regional_lbw_gives_its_region_what_clip_text_encode_gives_for_its_text_with_the_clip_of_apply_lbw_at_strength_clip(pack, tiny_two_loras, lbw_model, text):
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 0.7, 0.5, text)
    region_prompt = prompt_of_the_region(pack, tiny_two_loras.model, entry)
    _, clip_with_loras = pack.lora_block_weight.ApplyLBW.doit(tiny_two_loras.model, tiny_two_loras.clip, 0.7, 0.5, lbw_model)
    torch.testing.assert_close(region_prompt, encoded(clip_with_loras, text))
    for got, plain in zip(region_prompt, encoded(tiny_two_loras.clip, text), strict=True):
        assert (got - plain).abs().max() > 0.01


def test_regional_lbw_at_strength_clip_0_gives_its_region_its_text_encoded_with_the_plain_clip(pack, tiny_two_loras, lbw_model):
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 0.7, 0.0, "a fox")
    torch.testing.assert_close(prompt_of_the_region(pack, tiny_two_loras.model, entry), encoded(tiny_two_loras.clip, "a fox"))


def test_regional_lbw_adds_its_loras_to_those_the_clip_already_has_and_leaves_the_clip_as_it_was(pack, tiny_two_loras):
    from comfy.sd import load_lora_for_models
    _, clip = load_lora_for_models(None, tiny_two_loras.clip, tiny_two_loras.other_lora, 0.0, 0.6)
    before = encoded(clip, "a fox")
    lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, clip, LEFT_HALF, 0.7, 0.5, "a fox")
    torch.testing.assert_close(encoded(clip, "a fox"), before)
    _, clip_with_both = pack.lora_block_weight.ApplyLBW.doit(tiny_two_loras.model, clip, 0.7, 0.5, lbw_model)
    torch.testing.assert_close(prompt_of_the_region(pack, tiny_two_loras.model, entry), encoded(clip_with_both, "a fox"))


def test_an_lbw_region_without_a_lora_on_the_diffusion_model_has_no_hooks_entry(pack, tiny_two_loras, tmp_path):
    bypassed, _ = pack.lora_block_weight.MakeLBW().doit(tiny_two_loras.model, tiny_two_loras.clip, tiny_two_loras.lora_name, False, 0, 4.0, 1.0, "Preset", HOOK_VECTOR, bypass=True)
    lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
    off_in_a_stack, = pack.lora_block_weight.StackLBW.doit(0.0, 1.0, lbw_model=lbw_model)
    safetensors.torch.save_file({name: value for name, value in tiny_two_loras.lora.items() if name.startswith("lora_te_")}, str(tmp_path / "unit-text-encoder.safetensors"))
    text_encoder_only = make_lbw(pack, tiny_two_loras, "unit-text-encoder.safetensors", HOOK_VECTOR)
    text_encoder_entry, = pack.regional_nodes.RegionalLBW.doit(text_encoder_only, tiny_two_loras.clip, LEFT_HALF, 1.0, 1.0, "a fox")
    assert (prompt_of_the_region(pack, tiny_two_loras.model, text_encoder_entry)[0] - encoded(tiny_two_loras.clip, "a fox")[0]).abs().max() > 0.01
    for entry, in (pack.regional_nodes.RegionalLBW.doit(bypassed, tiny_two_loras.clip, LEFT_HALF, 1.0, 1.0, "a fox"),
                   pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 0.0, 0.5, "a fox"),
                   pack.regional_nodes.RegionalLBW.doit(off_in_a_stack, tiny_two_loras.clip, LEFT_HALF, 1.0, 1.0, "a fox"),
                   (text_encoder_entry,)):
        _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(tiny_two_loras.model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entry)
        assert ["hooks" in values for _, values in positives + negatives] == [False] * 4


@pytest.mark.parametrize("positive,negative", [(PLAIN_PROMPT, None), (None, NEGATIVE_PROMPT)])
def test_apply_regional_adapters_names_a_lora_entry_when_a_prompt_is_not_linked(pack, tiny_two_loras, positive, negative):
    lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
    entry, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, LEFT_HALF, 1.0, 1.0, "a fox")
    with pytest.raises(Exception, match="regional_adapter1 needs `positive` and `negative` linked, because it changes the prompt"):
        pack.regional_nodes.ApplyRegionalAdapters.doit(tiny_two_loras.model, positive, negative, regional_adapter1=entry)


def region_with_a_lora(pack, lora, strength, prompt, mask):
    import comfy.hooks
    hooks = comfy.hooks.create_hook_lora(lora, strength, 0.0)
    return pack.regional_nodes.RegionalAdapter(mask, region_hooks=lambda model: hooks, region_prompt=prompt)


def test_apply_regional_adapters_applies_a_lora_entry_next_to_an_entry_that_patches_the_attention_and_the_weights_of_the_model(pack, tiny_two_loras):
    lora_entry = region_with_a_lora(pack, tiny_two_loras.lora, 0.8, REGION_PROMPT, LEFT_HALF)
    patching_entry = pack.regional_nodes.RegionalAdapter(RIGHT_HALF, apply_model=lambda model, mask: load_loras(stacking_apply(model, 0.5, mask), (tiny_two_loras.other_lora, 0.3)))
    model_with_both = load_loras(tiny_two_loras.model, (tiny_two_loras.other_lora, 0.3), (tiny_two_loras.lora, 0.8))
    for entries in ((lora_entry, patching_entry), (patching_entry, lora_entry)):
        model, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(tiny_two_loras.model, PLAIN_PROMPT, NEGATIVE_PROMPT,
                                                                                     regional_adapter1=entries[0], regional_adapter2=entries[1])
        assert weights(model) == [0.5]
        assert_same_weights(weights_while_sampling(model, positives[0][1]["hooks"]), weights_while_sampling(model_with_both))
        assert [torch.equal(values["mask"], mask) for conditioning in (positives, negatives) for (_, values), mask in zip(conditioning, (LEFT_HALF, RIGHT_HALF), strict=True)] == [True] * 4


@pytest.mark.parametrize("face_mask,plain_mask", [(columns((12, 16, 1.0)), columns((4, 12, 1.0))), (None, None)], ids=["a face region", "a face entry without a mask"])
def test_apply_regional_adapters_limits_the_negative_prompt_of_every_region_to_its_mask_and_adds_the_plain_one_on_the_rest_when_an_entry_has_a_lora(pack, tiny_two_loras, face_mask, plain_mask):
    lora_mask = columns((0, 4, 1.0))
    hooks, = pack.lora_block_weight.CreateHookLBW.doit(make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR), 1.0, 0.0)
    lora_entry = pack.regional_nodes.RegionalAdapter(lora_mask, region_hooks=lambda model: hooks, region_prompt=REGION_PROMPT)
    for entries in ((lora_entry, region(pack, "face", face_mask)), (region(pack, "face", face_mask), lora_entry)):
        model, *prompts = pack.regional_nodes.ApplyRegionalAdapters.doit(unit_model("base"), PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entries[0], regional_adapter2=entries[1])
        assert model == ("base", "face")
        for conditioning in prompts:
            found = {"lora" if "hooks" in values else values.get("region", "plain"): values.get("mask") for _, values in conditioning}
            expected = {"lora": lora_mask, "face": face_mask} | ({} if plain_mask is None else {"plain": plain_mask})
            assert len(conditioning) == len(expected) and found.keys() == expected.keys()
            assert all(found[name] is None if mask is None else torch.equal(found[name], mask) for name, mask in expected.items())


def test_apply_regional_adapters_adds_what_the_other_entries_add_to_the_prompt_to_the_prompt_of_a_lora_region_in_the_order_of_its_inputs(pack, tiny_two_loras):
    hooks, = pack.lora_block_weight.CreateHookLBW.doit(make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR), 1.0, 0.0)
    lora_entry = pack.regional_nodes.RegionalAdapter(LEFT_HALF, region_hooks=lambda model: hooks, region_prompt=[[torch.ones(1), {"text": "a fox"}]])
    _, positives, negatives = pack.regional_nodes.ApplyRegionalAdapters.doit(
        unit_model("base"), [[torch.ones(1), {"text": "two people"}]], [[torch.zeros(1), {"text": "blurry"}]], regional_adapter1=adding(pack, " in a park"),
        regional_adapter2=lora_entry, regional_adapter3=adding(pack, " at noon"))
    assert [("hooks" in values, values["text"]) for _, values in positives] == [(True, "a fox in a park at noon"), (False, "two people in a park at noon")]
    assert [values["text"] for _, values in negatives] == ["blurry", "blurry"]


@pytest.mark.parametrize("kind", ["Regional Wildcard Encode", "Regional LoRA Block Weight"])
def test_the_color_mask_nodes_of_the_lora_entries_give_the_region_of_the_color_what_the_mask_nodes_give_it(pack, request, tiny_two_loras, kind):
    red = columns((0, 4, 1.0))
    if kind == "Regional Wildcard Encode":
        text = "a {red|blue|green|white} fox <lora:unit-tiny:0.8:0.5>"
        by_mask = request.getfixturevalue("region_of_text")(tiny_two_loras.model, tiny_two_loras.clip, text, red)
        by_color, mask = pack.regional_nodes.RegionalWildcardEncodeColorMask.doit(model=tiny_two_loras.model, clip=tiny_two_loras.clip, color_mask=color_image(), mask_color="#FF0000", **wildcard_widgets(text))
    else:
        lbw_model = make_lbw(pack, tiny_two_loras, tiny_two_loras.lora_name, HOOK_VECTOR)
        by_color, mask = pack.regional_nodes.RegionalLBWColorMask.doit(lbw_model, tiny_two_loras.clip, color_image(), "#FF0000", 0.7, 0.5, "a fox")
        by_mask, = pack.regional_nodes.RegionalLBW.doit(lbw_model, tiny_two_loras.clip, red, 0.7, 0.5, "a fox")
    assert torch.equal(mask, red)
    (model, *got), (_, *expected) = (pack.regional_nodes.ApplyRegionalAdapters.doit(tiny_two_loras.model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entry) for entry in (by_color, by_mask))
    for got_conditioning, expected_conditioning in zip(got, expected):
        assert len(got_conditioning) == len(expected_conditioning) == 2
        for (got_prompt, got_values), (expected_prompt, expected_values) in zip(got_conditioning, expected_conditioning):
            torch.testing.assert_close(got_prompt, expected_prompt)
            assert torch.equal(got_values["mask"], expected_values["mask"])
    assert_same_weights(weights_while_sampling(model, got[0][0][1]["hooks"]), weights_while_sampling(model, expected[0][0][1]["hooks"]))


def positive_and_negative_predictions(model, positive, negative):
    predictions = []
    model = model.clone()
    model.set_model_sampler_post_cfg_function(lambda args: predictions.append(torch.stack([args["cond_denoised"], args["uncond_denoised"]])) or args["denoised"])
    sampled(model, 1, positive, negative)
    prediction, = predictions
    return prediction


LATENT_COLUMNS, MASK_PIXELS_OF_A_LATENT_PIXEL = 16, 8


def mask_of_latent_columns(start, stop):
    side = MASK_PIXELS_OF_A_LATENT_PIXEL * LATENT_COLUMNS
    return columns((MASK_PIXELS_OF_A_LATENT_PIXEL * start, MASK_PIXELS_OF_A_LATENT_PIXEL * stop, 1.0), width=side, height=side)


@pytest.mark.parametrize("left_end,right_start", [(8, 8), (6, 10)], ids=["the regions cover the picture", "a part no region covers"])
def test_one_sampling_gives_each_wildcard_region_and_the_uncovered_part_what_a_sampling_of_the_whole_picture_with_its_loras_and_prompts_gives_it(pack, region_of_text, tmp_path, monkeypatch, left_end, right_start):
    import nodes
    model, clip = small_flux1([2, 2, 2], "double"), small_clip()
    left_lora, right_lora = image_attention_lora(model), image_attention_lora(model)
    saved_lora(pack, left_lora, tmp_path, monkeypatch)
    safetensors.torch.save_file(right_lora, str(tmp_path / "unit-other.safetensors"))
    prompts = {"a fox": prompt_filled_with(0.3), "a cat": prompt_filled_with(0.6)}
    monkeypatch.setattr(nodes.CLIPTextEncode, "encode", lambda self, clip, text: (prompts[text],))
    left_alone = positive_and_negative_predictions(load_loras(model, (left_lora, 0.8)), prompts["a fox"], NEGATIVE_PROMPT)
    right_alone = positive_and_negative_predictions(load_loras(model, (right_lora, 0.5)), prompts["a cat"], NEGATIVE_PROMPT)
    plain_alone = positive_and_negative_predictions(model, PLAIN_PROMPT, NEGATIVE_PROMPT)
    for one, other in itertools.combinations((left_alone, right_alone, plain_alone), 2):
        assert ((one - other).abs().mean(dim=(1, 2, 3, 4)) > 0.05).all()

    left = region_of_text(model, clip, "a fox <lora:unit-tiny:0.8>", mask_of_latent_columns(0, left_end))
    right = region_of_text(model, clip, "a cat <lora:unit-other:0.5>", mask_of_latent_columns(right_start, LATENT_COLUMNS))
    applied = pack.regional_nodes.ApplyRegionalAdapters.doit(model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=left, regional_adapter2=right)
    for _ in range(2):
        together = positive_and_negative_predictions(*applied)
        torch.testing.assert_close(together[..., :left_end], left_alone[..., :left_end])
        torch.testing.assert_close(together[..., left_end:right_start], plain_alone[..., left_end:right_start])
        torch.testing.assert_close(together[..., right_start:], right_alone[..., right_start:])
        torch.testing.assert_close(positive_and_negative_predictions(applied[0], PLAIN_PROMPT, NEGATIVE_PROMPT), plain_alone)


def test_one_sampling_gives_a_lora_region_its_loras_on_the_whole_negative_prompt_next_to_an_entry_whose_negative_prompt_has_no_mask(pack):
    model = small_flux1([2, 2, 2], "double")
    lora = image_attention_lora(model)
    lora_model = load_loras(model, (lora, 0.8))
    lora_prompt, face_prompt, face_negative = prompt_filled_with(0.3), prompt_filled_with(0.6), prompt_filled_with(-0.4)
    lora_alone = positive_and_negative_predictions(lora_model, lora_prompt, NEGATIVE_PROMPT)
    face_alone = positive_and_negative_predictions(model, face_prompt, face_negative)
    plain_alone = positive_and_negative_predictions(model, PLAIN_PROMPT, NEGATIVE_PROMPT)
    for one, other in itertools.combinations((lora_alone, face_alone, plain_alone), 2):
        assert ((one - other).abs().mean(dim=(1, 2, 3, 4)) > 0.05).all()

    face_mask = mask_of_latent_columns(10, LATENT_COLUMNS)
    entry_with_a_negative_prompt_without_a_mask = pack.regional_nodes.RegionalAdapter(
        face_mask, region_conditioning=lambda positive, negative: (face_prompt, face_negative))
    lora_entry = region_with_a_lora(pack, lora, 0.8, lora_prompt, mask_of_latent_columns(0, 6))
    together = positive_and_negative_predictions(*pack.regional_nodes.ApplyRegionalAdapters.doit(model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=lora_entry, regional_adapter2=entry_with_a_negative_prompt_without_a_mask))
    torch.testing.assert_close(together[..., :6], lora_alone[..., :6])
    torch.testing.assert_close(together[..., 6:10], plain_alone[..., 6:10])
    torch.testing.assert_close(together[..., 10:], face_alone[..., 10:])


@pytest.mark.parametrize("redux_mask", [mask_of_latent_columns(0, 8), None], ids=["the mask of the region", "no mask"])
def test_one_sampling_gives_a_lora_region_with_its_own_prompt_the_look_of_a_redux_reference(pack, redux_mask):
    model = small_flux1([2, 2, 2], "double")
    lora = image_attention_lora(model)
    lora_model = load_loras(model, (lora, 0.8))
    lora_prompt = prompt_filled_with(0.3)
    tokens = torch.randn(1, 4, 8) * 3
    redux_pipe = pack.regional_adapters.ReduxModels(SimpleNamespace(get_cond=lambda output: tokens), ClipVisionStandIn())
    redux_entry = redux_pipe.entry(torch.zeros(1, 8, 8, 3), redux_mask, 1.0, 0.0, 1.0)
    lora_entry = region_with_a_lora(pack, lora, 0.8, lora_prompt, mask_of_latent_columns(0, 8))

    _, prompt_with_the_reference, _ = pack.regional_nodes.ApplyRegionalAdapters.doit(lora_model, lora_prompt, regional_adapter1=redux_entry)
    expected = positive_and_negative_predictions(lora_model, prompt_with_the_reference, NEGATIVE_PROMPT)[..., :8]
    without_the_reference = positive_and_negative_predictions(lora_model, lora_prompt, NEGATIVE_PROMPT)[..., :8]
    assert (expected - without_the_reference)[0].abs().mean() > 0.05
    for entries in ((lora_entry, redux_entry), (redux_entry, lora_entry)):
        applied = pack.regional_nodes.ApplyRegionalAdapters.doit(model, PLAIN_PROMPT, NEGATIVE_PROMPT, regional_adapter1=entries[0], regional_adapter2=entries[1])
        torch.testing.assert_close(positive_and_negative_predictions(*applied)[..., :8], expected)


def small_sdxl():
    return small_model("SDXL", image_size=32, use_spatial_transformer=True, legacy=False, in_channels=4, out_channels=4, model_channels=32, num_res_blocks=[2, 2, 2],
                       transformer_depth=[0, 0, 1, 1, 1, 1], channel_mult=[1, 2, 4], transformer_depth_middle=1, use_linear_in_transformer=True, context_dim=8,
                       num_head_channels=16, transformer_depth_output=[0, 0, 0, 1, 1, 1, 1, 1, 1], use_temporal_attention=False, use_temporal_resblock=False,
                       num_classes="sequential", adm_in_channels=8 + 1536)


def small_pulid_sdxl(pack, monkeypatch):
    base, wide = small_sdxl(), [("input", 7), ("input", 8), ("output", 0), ("output", 1), ("output", 2)]
    models, face = torch.nn.Module(), (torch.randn(1, 8, 4), torch.randn(1, 8, 4))
    models.ip_layers = torch.nn.Module()
    models.ip_layers.to_kvs = torch.nn.ModuleDict({f"{2 * number + 1}_to_{name}_ip": torch.nn.Linear(4, 128 if key[:2] in wide else 64, bias=False)
                                                   for number, key in enumerate(SDXL_CROSS_ATTENTIONS) for name in ("k", "v")})
    monkeypatch.setattr(pack.regional_adapters, "pulid_embeds", lambda models, image: face)
    return base, pack.regional_adapters.PulidModels(on_the_cpu(with_random_weights(models)), "EVA_CLIP", face_analysis())


ADAPTERS_OF_SEVERAL_BLOCKS = {
    "PuLID FLUX": lambda pack, tmp_path, monkeypatch: small_pulid_flux(pack, monkeypatch, "double and single"),
    "FLUX.1 InstantX": lambda pack, tmp_path, monkeypatch: small_flux1_instantx(pack, tmp_path, "double and single"),
    "FLUX.1 XLabs": lambda pack, tmp_path, monkeypatch: small_flux1_xlabs(pack, "double and single"),
    "SD3.5 InstantX": lambda pack, tmp_path, monkeypatch: small_sd35_instantx(pack, 2),
    "PuLID": lambda pack, tmp_path, monkeypatch: small_pulid_sdxl(pack, monkeypatch),
    "IPAdapter Plus": lambda pack, tmp_path, monkeypatch: (small_sdxl(), STACKING_KINDS["IPAdapter Plus"](pack)),
    "InstantID": lambda pack, tmp_path, monkeypatch: (small_sdxl(), STACKING_KINDS["InstantID"](pack)),
}
KINDS_THAT_REPLACE_BLOCKS = [kind for kind in ADAPTERS_OF_SEVERAL_BLOCKS if kind != "FLUX.1 InstantX"]
LEFT_COLUMNS, RIGHT_COLUMNS = mask_of_latent_columns(0, 6), mask_of_latent_columns(10, LATENT_COLUMNS)


@pytest.fixture
def small_adapter(pack, stacking_nodes, tmp_path, monkeypatch):
    return lambda kind: ADAPTERS_OF_SEVERAL_BLOCKS[kind](pack, tmp_path, monkeypatch)


def entry_with(pack, pipe, weight, mask=None):
    return regional(pack, pipe, weight, image=torch.full((1, 8, 8, 3), weight), mask=mask)


def apply_entries(pack, model, adapter_scope, *entries, positive=PLAIN_PROMPT, negative=NEGATIVE_PROMPT):
    return pack.regional_nodes.ApplyRegionalAdapters.doit(model, positive, negative, adapter_scope=adapter_scope, **{f"regional_adapter{i}": entry for i, entry in enumerate(entries, 1)})


def model_with(pack, model, *entries):
    return apply_entries(pack, model, "model", *entries)[0]


def model_calls(model, positive=PLAIN_PROMPT, negative=NEGATIVE_PROMPT):
    outputs = []
    handle = model.model.diffusion_model.register_forward_hook(lambda module, inputs, output: outputs.append(output.clone()))
    sampled(model, 1, positive, negative)
    handle.remove()
    return outputs


def same_output(one, other):
    return one.shape == other.shape and (one - other).abs().max().item() < 1e-3


def assert_each_call_once(got, expected):
    assert len(got) == len(expected)
    for call in expected:
        assert sum(same_output(call, other) for other in got) == 1


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_the_models_of_several_blocks_tell_an_adapter_in_its_mask_from_one_over_the_whole_picture_inside_the_mask(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    in_its_mask, over_the_whole_picture = (positive_and_negative_predictions(model_with(pack, base, entry), PLAIN_PROMPT, NEGATIVE_PROMPT)
                                           for entry in (entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, pipe, 1.0)))
    assert ((in_its_mask - over_the_whole_picture)[..., :6].abs().mean(dim=(1, 2, 3, 4)) > 1e-3).all()


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_with_adapter_scope_region_an_adapter_is_on_the_model_in_the_call_of_its_own_region_only_and_in_its_mask_there(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    entries = entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, pipe, 0.5, RIGHT_COLUMNS)
    (left,), (right,), (plain,) = (model_calls(model) for model in (*(model_with(pack, base, entry) for entry in entries), base))
    model, positive, negative = apply_entries(pack, base, "region", *entries)
    assert_each_call_once(model_calls(model, positive, negative), [left, right, plain])
    assert_each_call_once(model_calls(model), [plain])


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_with_adapter_scope_model_every_adapter_is_on_the_model_in_every_call(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    left, right = entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, pipe, 0.5, RIGHT_COLUMNS)
    with_left = model_with(pack, base, left)
    (with_both,), (with_one,) = (model_calls(model) for model in (model_with(pack, with_left, right), with_left))
    assert not same_output(with_both, with_one)
    rows = torch.cat(model_calls(*apply_entries(pack, base, "model", left, right)))
    assert all(any(same_output(row, expected) for expected in with_both) for row in rows)


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_one_sampling_gives_the_region_of_an_adapter_with_adapter_scope_region_what_the_adapter_in_its_mask_on_the_model_gives_and_the_rest_what_the_plain_model_gives(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    entries = entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, pipe, 0.5, RIGHT_COLUMNS)
    left, right, plain = (positive_and_negative_predictions(model, PLAIN_PROMPT, NEGATIVE_PROMPT) for model in (*(model_with(pack, base, entry) for entry in entries), base))
    for one, other in itertools.combinations((left, right, plain), 2):
        assert ((one - other).abs().mean(dim=(1, 2, 3, 4)) > 1e-3).all()
    together = positive_and_negative_predictions(*apply_entries(pack, base, "region", *entries))
    torch.testing.assert_close(together[..., :6], left[..., :6])
    torch.testing.assert_close(together[..., 6:10], plain[..., 6:10])
    torch.testing.assert_close(together[..., 10:], right[..., 10:])


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_with_adapter_scope_region_the_effect_of_an_adapter_is_linear_in_the_value_of_its_mask(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    in_the_area_of_the_mask = entry_with(pack, pipe, 1.0, mask_of_latent_columns(0, 12))
    with_adapter, plain = (positive_and_negative_predictions(model, PLAIN_PROMPT, NEGATIVE_PROMPT) for model in (model_with(pack, base, in_the_area_of_the_mask), base))
    assert ((with_adapter - plain)[..., :12].abs().mean(dim=(1, 2, 3, 4)) > 1e-3).all()
    mask = 0.5 * mask_of_latent_columns(0, 8) + 0.25 * mask_of_latent_columns(8, 12)
    together = positive_and_negative_predictions(*apply_entries(pack, base, "region", entry_with(pack, pipe, 1.0, mask)))
    torch.testing.assert_close(together[..., :8], (with_adapter + plain)[..., :8] / 2)
    torch.testing.assert_close(together[..., 8:12], (with_adapter + 3 * plain)[..., 8:12] / 4)
    torch.testing.assert_close(together[..., 12:], plain[..., 12:])


def region_with(pack, small_adapter, kind):
    if kind == "LoRA":
        base = small_flux1([2, 2, 2], "double")

        def lora_region(strength, mask):
            lora, prompt = image_attention_lora(base), prompt_filled_with(strength)
            return SimpleNamespace(entry=region_with_a_lora(pack, lora, strength, prompt, mask), on_the_model=lambda model: load_loras(model, (lora, strength)), prompt=prompt)
        return base, lora_region

    base, pipe = small_adapter(kind)

    def adapter_region(strength, mask):
        entry = entry_with(pack, pipe, strength, mask)
        return SimpleNamespace(entry=entry, on_the_model=lambda model: model_with(pack, model, entry), prompt=None)
    return base, adapter_region


KINDS_OF_REGIONS = [*ADAPTERS_OF_SEVERAL_BLOCKS, "LoRA"]


def limited_by_set_mask(prompt, mask, strength=1.0, set_cond_area="default"):
    import nodes
    return nodes.ConditioningSetMask().append(prompt, mask, set_cond_area, strength)[0]


@pytest.mark.parametrize("set_cond_area", ["default", "mask bounds"])
@pytest.mark.parametrize("kind", KINDS_OF_REGIONS)
def test_one_sampling_gives_each_region_and_the_rest_the_regional_prompts_that_lie_there(pack, small_adapter, kind, set_cond_area):
    base, region_of = region_with(pack, small_adapter, kind)
    left, right = region_of(1.0, LEFT_COLUMNS), region_of(0.5, RIGHT_COLUMNS)
    fox, cat, blurry, dark = (prompt_filled_with(value) for value in (3.0, -3.0, 2.0, -2.0))
    left_half, right_half = mask_of_latent_columns(0, 8), mask_of_latent_columns(8, 16)
    positive, negative = (limited_by_set_mask(one, left_half, set_cond_area=set_cond_area) + limited_by_set_mask(other, right_half, set_cond_area=set_cond_area)
                          for one, other in ((fox, cat), (blurry, dark)))

    applied = apply_entries(pack, base, "region", left.entry, right.entry, positive=positive, negative=negative)
    together = positive_and_negative_predictions(*applied)
    parts = ((slice(0, 6), left.on_the_model(base), (left.prompt or fox, blurry), (left.prompt or cat, dark)),
             (slice(6, 8), base, (fox, blurry), (cat, dark)), (slice(8, 10), base, (cat, dark), (fox, blurry)),
             (slice(10, 16), right.on_the_model(base), (right.prompt or cat, dark), (right.prompt or fox, blurry)))
    for part, model, prompts, prompts_of_the_other_half in parts:
        expected = positive_and_negative_predictions(model, *prompts)[..., part]
        assert (expected - positive_and_negative_predictions(model, *prompts_of_the_other_half)[..., part])[1].abs().max() > 0.02
        assert same_output(together[..., part], expected)
    assert sum(len(call) for call in model_calls(*applied)) == sum(len(prompts) for _, _, prompts, _ in parts)


def cut_to_halves(left, right, unit="percentages"):
    import nodes
    set_area, width, height = {"pixels": (nodes.ConditioningSetArea, 64, 128), "percentages": (nodes.ConditioningSetAreaPercentage, 0.5, 1.0)}[unit]
    return [item for prompt, x in ((left, 0), (right, width)) for item in set_area().append(prompt, width, height, x, 0, 1.0)[0]]


@pytest.mark.parametrize("unit", ["pixels", "percentages"])
@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_one_sampling_of_prompts_cut_to_areas_gives_the_region_of_an_adapter_what_the_adapter_gives_each_cut_by_the_value_of_the_mask_and_the_rest_what_the_plain_model_gives(pack, small_adapter, kind, unit):
    base, pipe = small_adapter(kind)
    fox, cat, blurry, dark = (prompt_filled_with(value) for value in (3.0, -3.0, 2.0, -2.0))
    positive, negative = cut_to_halves(fox, cat, unit), cut_to_halves(blurry, dark, unit)
    with_adapter, plain = (positive_and_negative_predictions(model, positive, negative) for model in (model_with(pack, base, entry_with(pack, pipe, 1.0)), base))
    for part in (slice(4, 8), slice(8, 12)):
        assert ((with_adapter - plain)[..., part].abs().mean(dim=(1, 2, 3, 4)) > 1e-3).all()

    across_both_halves = entry_with(pack, pipe, 1.0, mask_of_latent_columns(4, 8) + 0.5 * mask_of_latent_columns(8, 12))
    together = positive_and_negative_predictions(*apply_entries(pack, base, "region", across_both_halves, positive=positive, negative=negative))
    torch.testing.assert_close(together[..., 4:8], with_adapter[..., 4:8])
    torch.testing.assert_close(together[..., 8:12], (with_adapter + plain)[..., 8:12] / 2)
    for part in (slice(0, 4), slice(12, 16)):
        torch.testing.assert_close(together[..., part], plain[..., part])


@pytest.mark.parametrize("kind", list(ADAPTERS_OF_SEVERAL_BLOCKS))
def test_a_region_of_prompts_with_and_without_an_area_has_the_adapter_in_its_mask_on_the_whole_picture_and_over_each_cut_in_one_model_call_each(pack, small_adapter, kind):
    base, pipe = small_adapter(kind)
    fox, cat, blurry, dark = (prompt_filled_with(value) for value in (3.0, -3.0, 2.0, -2.0))
    middle = entry_with(pack, pipe, 1.0, mask_of_latent_columns(4, 12))
    whole, cut = (PLAIN_PROMPT, NEGATIVE_PROMPT), (cut_to_halves(fox, cat), cut_to_halves(blurry, dark))
    in_its_mask, over_each_cut, plain, plain_cuts = (positive_and_negative_predictions(model, *prompts) for model, prompts in (
        (model_with(pack, base, middle), whole), (model_with(pack, base, entry_with(pack, pipe, 1.0)), cut), (base, whole), (base, cut)))

    positive, negative = (without_an_area + with_an_area for without_an_area, with_an_area in zip(whole, cut))
    applied = apply_entries(pack, base, "region", middle, positive=positive, negative=negative)
    together = positive_and_negative_predictions(*applied)
    torch.testing.assert_close(together[..., 4:12], (in_its_mask + over_each_cut)[..., 4:12] / 2)
    for part in (slice(0, 4), slice(12, 16)):
        torch.testing.assert_close(together[..., part], (plain + plain_cuts)[..., part] / 2)
    assert len(model_calls(*applied)) == 4


def test_the_copies_of_a_region_and_of_the_rest_keep_the_strengths_of_masks_of_another_size_than_the_region(pack, small_adapter):
    base, pipe = small_adapter("FLUX.1 InstantX")
    left = entry_with(pack, pipe, 1.0, LEFT_COLUMNS)
    fox, cat = prompt_filled_with(0.3), prompt_filled_with(0.6)
    positive = limited_by_set_mask(fox, columns((0, 64, 1.0), width=64, height=64)) + limited_by_set_mask(cat, columns((0, 256, 1.0), width=256, height=256), strength=0.25)
    together = positive_and_negative_predictions(*apply_entries(pack, base, "region", left, positive=positive))
    for part, model in ((slice(0, 6), model_with(pack, base, left)), (slice(6, 16), base)):
        with_fox, with_cat = (positive_and_negative_predictions(model, prompt, NEGATIVE_PROMPT)[..., part] for prompt in (fox, cat))
        assert (with_fox - with_cat)[0].abs().mean() > 0.05
        torch.testing.assert_close(together[..., part], (with_fox + 0.25 * with_cat) / 1.25)


def one_after_the_other(pack, base, first, second):
    model, positive, negative = apply_entries(pack, base, "region", first)
    return apply_entries(pack, model, "region", second, positive=positive, negative=negative)


@pytest.mark.parametrize("kind", KINDS_OF_REGIONS)
def test_a_second_apply_regional_adapters_on_the_prompts_of_the_first_gives_regions_that_do_not_overlap_what_one_node_gives_them(pack, small_adapter, kind):
    base, region_of = region_with(pack, small_adapter, kind)
    left, right = region_of(1.0, LEFT_COLUMNS).entry, region_of(0.5, RIGHT_COLUMNS).entry
    one_node, two_nodes = apply_entries(pack, base, "region", left, right), one_after_the_other(pack, base, left, right)
    torch.testing.assert_close(positive_and_negative_predictions(*two_nodes), positive_and_negative_predictions(*one_node))
    assert len(model_calls(*two_nodes)) == len(model_calls(*one_node)) == 3


@pytest.mark.parametrize("kind", KINDS_OF_REGIONS)
def test_where_two_regions_overlap_one_node_averages_them_and_a_second_node_puts_its_region_on_the_first(pack, small_adapter, kind):
    base, region_of = region_with(pack, small_adapter, kind)
    left, right = region_of(1.0, mask_of_latent_columns(0, 10)), region_of(0.5, mask_of_latent_columns(6, 16))
    with_left, with_right, with_both = (positive_and_negative_predictions(model, prompt or PLAIN_PROMPT, NEGATIVE_PROMPT)[..., 6:10] for model, prompt in (
        (left.on_the_model(base), left.prompt), (right.on_the_model(base), right.prompt), (right.on_the_model(left.on_the_model(base)), right.prompt)))
    for one, other in itertools.combinations((with_left, with_right, with_both), 2):
        assert ((one - other).abs().mean(dim=(1, 2, 3, 4)) > 1e-3).all()
    averaged, on_top = (positive_and_negative_predictions(*applied)[..., 6:10]
                        for applied in (apply_entries(pack, base, "region", left.entry, right.entry), one_after_the_other(pack, base, left.entry, right.entry)))
    torch.testing.assert_close(averaged, (with_left + with_right) / 2)
    if kind in KINDS_THAT_REPLACE_BLOCKS:
        torch.testing.assert_close(on_top, with_right)
    elif kind == "LoRA":
        (positive_with_right, _), (_, negative_with_both) = with_right, with_both
        torch.testing.assert_close(on_top, torch.stack([positive_with_right, negative_with_both]))
    else:
        torch.testing.assert_close(on_top, with_both)


@pytest.mark.parametrize("adapter_scope", ["model", "region"])
def test_a_lora_region_has_its_loras_on_the_model_in_its_own_call_only_next_to_an_adapter_region(pack, small_adapter, adapter_scope):
    base, pipe = small_adapter("FLUX.1 InstantX")
    lora, lora_prompt = image_attention_lora(base), prompt_filled_with(0.3)
    lora_entry, adapter_entry = region_with_a_lora(pack, lora, 0.8, lora_prompt, LEFT_COLUMNS), entry_with(pack, pipe, 1.0, RIGHT_COLUMNS)
    if adapter_scope == "region":
        expected = [(load_loras(base, (lora, 0.8)), lora_prompt), (model_with(pack, base, adapter_entry), PLAIN_PROMPT), (base, PLAIN_PROMPT)]
    else:
        with_adapter = model_with(pack, base, adapter_entry)
        expected = [(load_loras(with_adapter, (lora, 0.8)), lora_prompt), (with_adapter, PLAIN_PROMPT)]
    expected = [call for model, prompt in expected for call in model_calls(model, prompt)]
    for entries in ((lora_entry, adapter_entry), (adapter_entry, lora_entry)):
        assert_each_call_once(model_calls(*apply_entries(pack, base, adapter_scope, *entries)), expected)


def test_with_adapter_scope_region_an_adapter_without_a_mask_stays_on_the_model_and_the_call_of_a_region_has_both(pack, small_adapter):
    base, pipe = small_adapter("FLUX.1 InstantX")
    everywhere, left = entry_with(pack, pipe, 0.5), entry_with(pack, pipe, 1.0, LEFT_COLUMNS)
    with_everywhere = model_with(pack, base, everywhere)
    (everywhere_call,), (both_call,) = (model_calls(model) for model in (with_everywhere, model_with(pack, with_everywhere, left)))
    for entries in ((everywhere, left), (left, everywhere)):
        model, positive, negative = apply_entries(pack, base, "region", *entries)
        assert_each_call_once(model_calls(model), [everywhere_call])
        assert_each_call_once(model_calls(model, positive, negative), [both_call, everywhere_call])


def test_with_adapter_scope_region_a_wrapper_and_a_patch_that_the_model_already_has_run_once_in_each_model_call(pack, small_adapter):
    from comfy.patcher_extension import WrappersMP
    base, pipe = small_adapter("FLUX.1 InstantX")
    ran = []

    def wrapper(executor, *args, **kwargs):
        ran.append("wrapper")
        return executor(*args, **kwargs)

    def patch(args):
        ran.append("patch")
        return args

    base.add_wrapper(WrappersMP.DIFFUSION_MODEL, wrapper)
    base.set_model_post_input_patch(patch)
    calls = model_calls(*apply_entries(pack, base, "region", entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, pipe, 0.5, RIGHT_COLUMNS)))
    assert len(calls) == 3 and ran == ["wrapper", "patch"] * 3


@pytest.mark.parametrize("kind,kind_on_the_model", [(kind, kind) for kind in KINDS_THAT_REPLACE_BLOCKS]
                         + [("PuLID", "IPAdapter Plus"), ("PuLID FLUX", "FLUX.1 XLabs")])
def test_with_adapter_scope_region_an_entry_whose_blocks_the_model_already_replaces_is_named_and_the_given_model_stays_as_it_was(pack, small_adapter, kind, kind_on_the_model):
    base, pipe = small_adapter(kind)
    pipe_on_the_model = pipe if kind_on_the_model == kind else small_adapter(kind_on_the_model)[1]
    everywhere, left = entry_with(pack, pipe_on_the_model, 1.0), entry_with(pack, pipe, 0.5, LEFT_COLUMNS)
    given = model_with(pack, base, everywhere)
    before = model_calls(given)
    message = " cannot run in its region only, because the MODEL already replaces blocks that this adapter replaces, by an adapter from a node before this one or by an entry without a mask"
    with pytest.raises(Exception, match="regional_adapter1" + message):
        apply_entries(pack, given, "region", left)
    assert_each_call_once(model_calls(given), before)
    for name, entries in (("regional_adapter1", (left, everywhere)), ("regional_adapter2", (everywhere, left))):
        with pytest.raises(Exception, match=name + message):
            apply_entries(pack, base, "region", *entries)


def test_with_adapter_scope_region_an_adapter_runs_on_a_model_that_replaces_another_block(pack, small_adapter):
    base, pipe = small_adapter("IPAdapter Plus")
    base.set_model_attn2_replace(StackedPatch(0.3), "input", 5, 0)
    left = entry_with(pack, pipe, 1.0, LEFT_COLUMNS)
    expected = [call for model in (model_with(pack, base, left), base) for call in model_calls(model)]
    assert_each_call_once(model_calls(*apply_entries(pack, base, "region", left)), expected)


@pytest.mark.parametrize("positive,negative", [(None, None), (PLAIN_PROMPT, None), (None, NEGATIVE_PROMPT)])
def test_with_adapter_scope_region_an_adapter_with_a_mask_is_named_when_a_prompt_is_not_linked(pack, small_adapter, positive, negative):
    base, pipe = small_adapter("IPAdapter Plus")
    entries = pack.regional_nodes.RegionalAdapter(None), entry_with(pack, pipe, 1.0, LEFT_COLUMNS)
    message = "regional_adapter2 needs `positive` and `negative` linked, because with `adapter_scope` region the prompts carry its adapter"
    with pytest.raises(Exception, match=message):
        apply_entries(pack, base, "region", *entries, positive=positive, negative=negative)
    model, *prompts = apply_entries(pack, base, "model", *entries, positive=positive, negative=negative)
    assert weights(model) == [1.0] and prompts == [positive, negative]


@pytest.mark.parametrize("adapter_scope", ["model", "region"])
@pytest.mark.parametrize("kind,model_of", [("PuLID FLUX", lambda pipe: pipe.pulid), ("SD3.5 InstantX", lambda pipe: pipe.kind_pipe.patcher), ("PuLID", lambda pipe: pipe.pulid)],
                         ids=["PuLID FLUX", "SD3.5 InstantX", "PuLID"])
def test_sampling_loads_the_model_that_the_patches_of_an_adapter_run(pack, small_adapter, kind, model_of, adapter_scope):
    import comfy.model_management
    base, pipe = small_adapter(kind)
    model, positive, negative = apply_entries(pack, base, adapter_scope, entry_with(pack, pipe, 1.0, LEFT_COLUMNS))
    comfy.model_management.unload_all_models()
    assert model_of(pipe) not in comfy.model_management.loaded_models()
    sampled(model, 1, positive, negative)
    assert model_of(pipe) in comfy.model_management.loaded_models()


def test_with_adapter_scope_region_the_copies_that_an_entry_makes_of_the_prompts_carry_its_adapter_together(pack):
    entry = pack.regional_nodes.RegionalAdapter(LEFT_HALF, apply_model=lambda model, mask: stacking_apply(model, 1.0, mask),
                                                region_conditioning=region(pack, "face", LEFT_HALF).region_conditioning)
    _, *prompts = apply_entries(pack, model_patcher(), "region", entry)
    (_, positive), (_, negative) = (conditioning[0] for conditioning in prompts)
    assert positive["region"] == negative["region"] == "face" and torch.equal(positive["mask"], LEFT_HALF) and torch.equal(negative["mask"], LEFT_HALF)
    assert positive["hooks"] is negative["hooks"]
    for conditioning in prompts:
        (_, rest), = conditioning[1:]
        assert "region" not in rest and "hooks" not in rest and torch.equal(rest["mask"], RIGHT_HALF)


def test_with_adapter_scope_region_a_pulid_entry_that_finds_no_face_to_align_takes_no_model_call_of_its_own_next_to_another_adapter(pack, small_adapter, monkeypatch):
    base, pipe = small_adapter("PuLID")
    monkeypatch.setattr(pack.regional_adapters, "pulid_embeds", lambda models, image: None)
    entries = entry_with(pack, pipe, 1.0, LEFT_COLUMNS), entry_with(pack, STACKING_KINDS["IPAdapter Plus"](pack), 0.5, RIGHT_COLUMNS)
    assert len(model_calls(*apply_entries(pack, base, "region", *entries))) == 2
