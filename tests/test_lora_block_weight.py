import json
import logging
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SIZE, RANK = 4, 2
SD15_BLOCKS_IN_VECTOR_ORDER = ([f"input_blocks.{n}.1.proj_in" for n in (1, 2, 4, 5, 7, 8)] + ["middle_block.1.proj_in"]
                               + [f"output_blocks.{n}.1.proj_in" for n in range(3, 12)])
OUTSIDE = "out.2"
SD3_WEIGHTS = ["joint_blocks.0.context_block.attn.qkv", "joint_blocks.0.x_block.attn.qkv", "context_embedder"]
TEXT = "clip_l.transformer.text_model.encoder.layers.0.mlp.fc1"
ONES = ",".join(["1"] * 17)


def module(keys):
    root = torch.nn.Module()
    for key in keys:
        node = root
        *path, last = key.split(".")
        for name in path:
            if name not in node._modules:
                node.add_module(name, torch.nn.Module())
            node = node._modules[name]
        node.add_module(last, torch.nn.Linear(SIZE, SIZE, bias=False))
    return root


def tiny_models(unet_weights, lora_weights=None):
    import comfy.model_patcher
    import comfy.sd
    torch.manual_seed(0)
    cpu = torch.device("cpu")
    unet = module(["diffusion_model." + key for key in unet_weights])
    unet.model_config = SimpleNamespace(unet_config={})
    clip = comfy.sd.CLIP(no_init=True)
    clip.cond_stage_model = module([TEXT])
    clip.patcher = comfy.model_patcher.ModelPatcher(clip.cond_stage_model, cpu, cpu)
    clip.tokenizer, clip.tokenizer_metadata, clip.tokenizer_options = None, {}, {}
    clip.layer_idx, clip.use_clip_schedule, clip.apply_hooks_to_conds = None, False, None
    lora = {}
    lora_keys = unet_weights if lora_weights is None else lora_weights
    for key, name in [(key, "lora_unet_" + key.replace(".", "_")) for key in lora_keys] + [(TEXT, "lora_te_text_model_encoder_layers_0_mlp_fc1")]:
        lora[name + ".lora_up.weight"] = torch.randn(SIZE, RANK)
        lora[name + ".lora_down.weight"] = torch.randn(RANK, SIZE)
    return SimpleNamespace(model=comfy.model_patcher.ModelPatcher(unet, cpu, cpu), clip=clip, lora=lora)


@pytest.fixture
def tiny(pack):
    return tiny_models(SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE])


@pytest.fixture
def tiny_sd3(pack):
    return tiny_models(SD3_WEIGHTS)


def weights(model, clip):
    found = {}
    for patcher, prefix in ((model, "diffusion_model."), (clip.patcher, "")):
        patcher.patch_model()
        found.update({key[len(prefix):-len(".weight")]: value.clone() for key, value in patcher.model.state_dict().items()})
        patcher.unpatch_model()
    return found


def comfy_lora(tiny, strength_model=0.8, strength_clip=0.5):
    import comfy.sd
    return weights(*comfy.sd.load_lora_for_models(tiny.model, tiny.clip, tiny.lora, strength_model, strength_clip))


def lbw(pack, tiny, vector, strength_model=0.8, strength_clip=0.5, inverse=False, seed=0, A=4.0, B=1.0):
    model, clip, populated = pack.lora_block_weight.LoraLoaderBlockWeight.load_lora_for_models(
        tiny.model, tiny.clip, tiny.lora, strength_model, strength_clip, inverse, seed, A, B, vector)
    return weights(model, clip), populated


def test_a_vector_of_ones_patches_as_comfyuis_own_lora_loader(pack, tiny):
    got, populated = lbw(pack, tiny, ONES)
    expected = comfy_lora(tiny)
    assert populated == ONES
    assert got.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(got[key], expected[key])
    base = weights(tiny.model, tiny.clip)
    assert all(not torch.equal(base[key], expected[key]) for key in expected)


def test_a_block_at_zero_keeps_its_weight_and_a_block_at_a_half_gets_half_the_strength(pack, tiny):
    vector = ["1"] * 17
    vector[1], vector[7], vector[16] = "0", "0", "0.5"
    got, populated = lbw(pack, tiny, ",".join(vector))
    assert populated == ",".join(vector)
    base, full, half = weights(tiny.model, tiny.clip), comfy_lora(tiny), comfy_lora(tiny, 0.4, 0.25)
    assert torch.equal(got[SD15_BLOCKS_IN_VECTOR_ORDER[0]], base[SD15_BLOCKS_IN_VECTOR_ORDER[0]]) and torch.equal(got[SD15_BLOCKS_IN_VECTOR_ORDER[6]], base[SD15_BLOCKS_IN_VECTOR_ORDER[6]])
    torch.testing.assert_close(got[SD15_BLOCKS_IN_VECTOR_ORDER[15]], half[SD15_BLOCKS_IN_VECTOR_ORDER[15]])
    for key in SD15_BLOCKS_IN_VECTOR_ORDER[1:6] + SD15_BLOCKS_IN_VECTOR_ORDER[7:15] + [OUTSIDE, TEXT]:
        torch.testing.assert_close(got[key], full[key])


def test_the_first_value_weights_the_text_encoder_and_the_weights_outside_the_blocks(pack, tiny):
    got, _ = lbw(pack, tiny, "0," + ",".join(["1"] * 16))
    base, full = weights(tiny.model, tiny.clip), comfy_lora(tiny)
    assert torch.equal(got[TEXT], base[TEXT]) and torch.equal(got[OUTSIDE], base[OUTSIDE])
    for key in SD15_BLOCKS_IN_VECTOR_ORDER:
        torch.testing.assert_close(got[key], full[key])


def test_a_and_b_stand_for_their_values_and_lower_case_for_half_of_them(pack, tiny):
    got, populated = lbw(pack, tiny, "A,a,B,b," + ",".join(["0"] * 13), A=3.0, B=1.0)
    assert populated == "3.0,1.5,1,0.5," + ",".join(["0"] * 13)
    torch.testing.assert_close(got[SD15_BLOCKS_IN_VECTOR_ORDER[0]], comfy_lora(tiny, 0.8 * 1.5)[SD15_BLOCKS_IN_VECTOR_ORDER[0]])
    torch.testing.assert_close(got[TEXT], comfy_lora(tiny, 0.8, 0.5 * 3.0)[TEXT])


def test_r_draws_values_from_the_seed(pack, tiny):
    _, first = lbw(pack, tiny, "1," + ",".join(["R"] * 16), seed=7)
    _, again = lbw(pack, tiny, "1," + ",".join(["R"] * 16), seed=7)
    _, other = lbw(pack, tiny, "1," + ",".join(["R"] * 16), seed=8)
    assert first == again and first != other
    assert all(0 <= float(value) <= 3 for value in first.split(",")[1:])


def test_inverse_applies_one_minus_each_value(pack, tiny):
    got, populated = lbw(pack, tiny, ",".join(["0"] * 17), inverse=True)
    assert populated == ONES
    expected = comfy_lora(tiny)
    for key in expected:
        torch.testing.assert_close(got[key], expected[key])


IN1_SUB_BLOCKS = ["input_blocks.1.1.proj_in", "input_blocks.1.1.proj_out", "input_blocks.1.1.norm"]


@pytest.fixture
def tiny_sub(pack):
    return tiny_models(IN1_SUB_BLOCKS + SD15_BLOCKS_IN_VECTOR_ORDER[1:] + [OUTSIDE])


def shares(got, tiny, keys):
    base, full = weights(tiny.model, tiny.clip), comfy_lora(tiny)

    def share(key):
        diff = full[key] - base[key]
        return round(float(((got[key] - base[key]) * diff).sum() / diff.pow(2).sum()), 3)
    return [share(key) for key in keys]


@pytest.mark.parametrize("given,inverse,shown,applied", [
    ("0 1 0.5", False, "0 1 0.5", [0, 1, 0.5]),
    ("0 1", False, "0 1 1", [0, 1, 1]),
    ("0 1 0.5 0.7 0.9", False, "0 1 0.5", [0, 1, 0.5]),
    ("0.5 0.5 0.5", False, "0.5", [0.5, 0.5, 0.5]),
    ("0.5", False, "0.5", [0.5, 0.5, 0.5]),
    ("0 1 0.5", True, "1 0 0.5", [1, 0, 0.5]),
    ("0 A a", False, "0 4.0 2.0", [0, 4, 2]),
])
def test_populated_vector_shows_the_value_each_sub_block_of_a_block_got(pack, tiny_sub, given, inverse, shown, applied):
    rest = "0" if inverse else "1"
    got, populated = lbw(pack, tiny_sub, ",".join(["1", given] + ["1"] * 15), inverse=inverse)
    assert (populated, shares(got, tiny_sub, IN1_SUB_BLOCKS)) == (",".join([rest, shown] + [rest] * 15), applied)


def test_a_block_with_one_sub_block_shows_the_one_value_it_got_of_many(pack, tiny_sub):
    got, populated = lbw(pack, tiny_sub, ",".join(["1", "1", "0.5 0.25 0"] + ["1"] * 14))
    assert (populated, shares(got, tiny_sub, SD15_BLOCKS_IN_VECTOR_ORDER[1:3])) == (",".join(["1", "1", "0.5"] + ["1"] * 14), [0.5, 1])


def test_populated_vector_gives_the_same_weights_when_it_is_the_block_vector(pack, tiny_sub):
    first, populated = lbw(pack, tiny_sub, ",".join(["1", "0 1", "0.5 0.25"] + ["1"] * 14))
    again, populated_again = lbw(pack, tiny_sub, populated)
    assert populated == populated_again == ",".join(["1", "0 1 1", "0.5"] + ["1"] * 14)
    for key in first:
        torch.testing.assert_close(again[key], first[key])


def test_a_block_past_the_end_of_the_vector_adds_nothing_to_populated_vector(pack, tiny):
    _, populated = lbw(pack, tiny, ",".join(["1"] * 11 + ["0 1"]))
    assert populated == ",".join(["1"] * 11 + ["0"])


def warnings(pack, tiny, vector):
    from comfy_execution.utils import CurrentNodeContext
    pack.prompt_server.sent.clear()
    with CurrentNodeContext("prompt", "7"):
        lbw(pack, tiny, vector)
    return [data for event, data in pack.prompt_server.sent if event == "inspire-lbw-warning"]


def marks(pack, tiny, vector):
    return [{"node_id": data["node_id"], "text": "; ".join(note["short"] for note in data["notes"])} for data in warnings(pack, tiny, vector)]


def whys(pack, tiny, vector):
    (data,) = warnings(pack, tiny, vector)
    return {note["short"]: note["why"] for note in data["notes"]}


def test_a_note_on_a_name_the_model_has_no_block_for_is_given_without_the_descriptions_of_the_spec_file(pack, tiny, monkeypatch):
    monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", {**pack.lora_block_weight.LBW_BLOCKS, "roles": {}})
    (why,) = whys(pack, tiny, "%double=1").values()
    assert "double stands for the double blocks, and this model has none" in why and "Here use in, mid or out" in why


@pytest.mark.parametrize("vector,text", [
    (",".join(["1"] * 20), "used 17 of 20 entries: the LoRA has 16 blocks"),
    (",".join(["1"] * 12), "the last entry weights 5 more blocks: 12 entries for the base and 16 blocks"),
    ("1,0,1", "the last entry weights 14 more blocks: 3 entries for the base and 16 blocks"),
    ("0.5", "no entry for the 16 blocks: they get 1"),
    (",".join(["1", "0 1"] + ["1"] * 18), "used 17 of 20 entries: the LoRA has 16 blocks; more values than sub-blocks in entry 2"),
    ("%default=0, in7=1, in5-9=1, in9-12=1, double=1, out=1", "the LoRA has no block for in7=1, in9-12=1, double=1"),
    ("%default=0, out=-1, in=A, foo=1, in=1", "not read: out=-1, in=A, foo=1"),
    ("%default=0, single3=1, out = 1", "the LoRA has no block for single3=1; not read: out = 1"),
])
def test_weights_that_do_not_fit_the_lora_are_named_in_the_log_and_on_the_running_node(pack, tiny, caplog, vector, text):
    with caplog.at_level(logging.WARNING):
        assert marks(pack, tiny, vector) == [{"node_id": "7", "text": text}]
    assert f"[Inspire Pack] LoRA Block Weight: {text}\n" in caplog.text


def test_an_entry_with_more_values_than_its_block_has_sub_blocks_is_named(pack, tiny_sub):
    vector = ",".join(["1", "0 1 0.5 0.7", "1", "0 1"] + ["1"] * 13)
    assert marks(pack, tiny_sub, vector) == [{"node_id": "7", "text": "more values than sub-blocks in entry 2, 4"}]
    first, second = whys(pack, tiny_sub, vector)["more values than sub-blocks in entry 2, 4"].splitlines()
    assert all(fact in first for fact in ("entry 2:", "4 values", "IN1", "3 sub-blocks")), first
    assert all(fact in second for fact in ("entry 4:", "2 values", "IN4", "1 sub-block;")), second


@pytest.mark.parametrize("vector,facts", [
    (",".join(["1"] * 20), ["20 entries", "this LoRA has 16 blocks", "used the first 17", "left out 18 to 20."]),
    (",".join(["1"] * 18), ["18 entries", "left out 18."]),
    ("0.5", ["16 blocks", "base entry alone", "each gets 1"]),
    (",".join(["1"] * 12), ["12 entries", "this LoRA has 16 blocks", "weights OUT6", "the 5 blocks after it: OUT7 to OUT11"]),
])
def test_the_why_of_a_vector_that_does_not_fit_names_its_entries_and_the_blocks_of_the_lora(pack, tiny, vector, facts):
    (why,) = whys(pack, tiny, vector).values()
    assert all(fact in why for fact in facts), why


@pytest.fixture
def tiny_no_mid(pack):
    return tiny_models(SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE], SD15_BLOCKS_IN_VECTOR_ORDER[:6] + SD15_BLOCKS_IN_VECTOR_ORDER[7:] + [OUTSIDE])


def test_the_warning_has_the_blocks_of_the_lora_by_the_stacks_of_the_model(pack, tiny_no_mid):
    from comfy_execution.utils import CurrentNodeContext
    with CurrentNodeContext("prompt", "7"):
        _, populated = lbw(pack, tiny_no_mid, "0.5,0,1,1,1,1,1,0.25")
    ((_, data),) = pack.prompt_server.sent

    def block(id, entry, value):
        return {"id": id, "entry": entry, "weights": 1, "value": value}
    assert populated == "0.5,0,1,1,1,1,1,0.25"
    assert data["lora"] == {"stacks": [
        {"title": "Input blocks", "role": "in", "model_blocks": 9, "blocks": [block("IN1", 2, "0")] + [block(id, entry, "1") for entry, id in enumerate(["IN2", "IN4", "IN5", "IN7", "IN8"], 3)]},
        {"title": "Middle blocks", "role": "mid", "model_blocks": 2, "blocks": []},
        {"title": "Output blocks", "role": "out", "model_blocks": 12, "blocks": [block("OUT3", 8, "0.25")] + [block(f"OUT{n}", None, "0.25") for n in range(4, 12)]}],
        "base": {"weights": 2, "value": "0.5"}}


def test_the_blocks_in_the_warning_show_the_values_of_sub_blocks_as_populated_vector_does(pack, tiny_sub):
    from comfy_execution.utils import CurrentNodeContext
    with CurrentNodeContext("prompt", "7"):
        _, populated = lbw(pack, tiny_sub, "1,0 1,0.5", inverse=True)
    ((_, data),) = pack.prompt_server.sent
    assert populated == "0,1 0 0,0.5"
    assert data["lora"]["stacks"][0]["blocks"][:3] == [{"id": "IN1", "entry": 2, "weights": 3, "value": "1 0 0"}, {"id": "IN2", "entry": 3, "weights": 1, "value": "0.5"},
                                                       {"id": "IN4", "entry": None, "weights": 1, "value": "0.5"}]
    assert data["lora"]["base"] == {"weights": 2, "value": "0"}


@pytest.mark.parametrize("vector", [ONES, "SD-ALL", "SD-OUTALL:1,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1", "%default=0, base=1, out=1, in1-3=0.5, mid1=1, ",
                                    ",".join(["1", "0 1", "0.5"] + ["1"] * 14), ",".join(["1", "0 1 0.5"] + ["1"] * 15)])
def test_weights_that_fit_the_lora_leave_no_mark(pack, tiny_sub, caplog, vector):
    with caplog.at_level(logging.WARNING):
        assert marks(pack, tiny_sub, vector) == []
    assert "LoRA Block Weight" not in caplog.text


def test_a_lora_without_blocks_takes_the_base_alone(pack):
    tiny = tiny_models([OUTSIDE, "time_embed.0"])
    assert marks(pack, tiny, "0.5") == []
    assert marks(pack, tiny, ",".join(["1"] * 17)) == [{"node_id": "7", "text": "used 1 of 17 entries: the LoRA has 0 blocks"}]


OTHER_STACKS = ["joint_blocks.0.x_block.attn.qkv", "joint_blocks.0.context_block.attn.qkv", "joint_blocks.1.x_block.attn.qkv", "single_layers.0.attn.w1"]
OTHER_OUTSIDE = ["t_embedder.mlp.0", "final_layer.linear"]


@pytest.fixture
def tiny_other(pack):
    return tiny_models(OTHER_STACKS + OTHER_OUTSIDE)


@pytest.mark.parametrize("vector,populated,blocks,outside", [
    ("0.5,0,1,0.25", "0.5,0,1,0.25", [0, 0, 1, 0.25], 0.5),
    ("0.5,0 1,1,0.25", "0.5,0 1,1,0.25", [0, 1, 1, 0.25], 0.5),
    ("%default=0, base=1, double=1", "1,1,1,0", [1, 1, 1, 0], 1),
    ("%default=0, double2=0.5, single=1", "0,0,0.5,1", [0, 0, 0.5, 1], 0),
    ("%default=0.25, single1-3=1", "0.25,0.25,0.25,1", [0.25, 0.25, 0.25, 1], 0.25),
    ("%double.text=0", "1,1 0,1,1", [1, 0, 1, 1], 1),
    ("%default=0, base=1, double.image=0.5", "1,0.5 0,0.5,0", [0.5, 0, 0.5, 0], 1),
])
def test_a_model_without_well_known_stacks_gets_a_block_for_each_block_of_the_stacks_of_its_body(pack, tiny_other, vector, populated, blocks, outside):
    got, shown = lbw(pack, tiny_other, vector)
    assert (shown, shares(got, tiny_other, OTHER_STACKS), shares(got, tiny_other, OTHER_OUTSIDE)) == (populated, blocks, [outside, outside])


def test_named_weights_take_roles_and_not_the_names_of_the_stacks_in_the_model(pack, tiny_other, tiny):
    assert marks(pack, tiny_other, "%default=0, double=1, joint_blocks3=1, layers=1") == [{"node_id": "7", "text": "not read: joint_blocks3=1, layers=1"}]
    assert lbw(pack, tiny, "%default=0, input_blocks=1, out1=0.5, middle_block=0.25")[1] == "0,0,0,0,0,0,0,0,0.5,0,0,0,0,0,0,0,0"


def test_lora_block_info_lists_the_blocks_of_a_model_without_well_known_stacks_by_their_ids(pack, tiny_other, tmp_path, monkeypatch):
    lora_name = saved_lora(pack, tiny_other.lora, tmp_path, monkeypatch)
    pack.lora_block_weight.LoraBlockInfo().doit(tiny_other.model, tiny_other.clip, lora_name, "", "5")
    ((_, data),) = pack.prompt_server.sent
    text = data["data"]
    assert "-------[joint_blocks] (2, Subs=3)-------\n DOUBLE0: 2\n DOUBLE1: 1\n" in text
    assert "-------[single_layers] (1, Subs=1)-------\n SINGLE0: 1\n" in text
    assert "[Base blocks] (3, Subs=3)" in text and " final_layer.linear.weight\n t_embedder.mlp.0.weight\n" in text


def test_a_vector_and_named_weights_as_long_as_a_lora_of_few_blocks_run_without_a_mark(pack):
    tiny = tiny_models(SD15_BLOCKS_IN_VECTOR_ORDER[:8] + [OUTSIDE])
    for vector in ("1,0,0,0,0,0,0,0,1", "%default=0, base=1, out=1"):
        from comfy_execution.utils import CurrentNodeContext
        with CurrentNodeContext("prompt", "7"):
            got, populated = lbw(pack, tiny, vector)
        assert (populated, shares(got, tiny, SD15_BLOCKS_IN_VECTOR_ORDER[6:8]), pack.prompt_server.sent) == ("1,0,0,0,0,0,0,0,1", [0, 1], [])


def test_outside_a_run_the_weights_that_do_not_fit_are_named_in_the_log_alone(pack, tiny, caplog):
    with caplog.at_level(logging.WARNING):
        lbw(pack, tiny, ",".join(["1"] * 20))
    assert "used 17 of 20 entries" in caplog.text and pack.prompt_server.sent == []


@pytest.mark.parametrize("vector,populated", [
    ("SD-INS", "1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0"),
    ("SD-OUTS:1,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1", "1,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1"),
    ("%default=0,in=1", "0,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0"),
    ("%mid=0", "1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1"),
    ("%base=0", "0," + ",".join(["1"] * 16)),
])
def test_presets_and_block_specs_give_a_vector(pack, tiny, vector, populated):
    assert lbw(pack, tiny, vector)[1] == populated


@pytest.mark.parametrize("vector", ["1,0,x,1,1,1,1,1,1,1,1,1,1,1,1,1,1", "1,0,x", "NO-SUCH-PRESET", ""])
def test_a_vector_it_cannot_read_is_refused(pack, tiny, vector):
    with pytest.raises(ValueError, match="invalid block_vector"):
        lbw(pack, tiny, vector)


def presets():
    return [line.strip() for line in (ROOT / "resources" / "lbw-preset.txt").read_text().splitlines()]


def test_the_preset_combo_lists_the_shipped_presets(pack):
    lbw_module = pack.lora_block_weight
    plain = ["Preset"] + [line for line in presets() if not line.startswith("@")]
    assert lbw_module.LoraLoaderBlockWeight.INPUT_TYPES()["required"]["preset"][0] == plain
    assert lbw_module.MakeLBW.INPUT_TYPES()["required"]["preset"][0] == plain
    assert lbw_module.XYInput_LoraBlockWeight.INPUT_TYPES()["required"]["preset"][0] == ["Preset"] + presets()


def saved_lora(pack, lora, folder, monkeypatch):
    import comfy.utils
    comfy.utils.save_torch_file(lora, str(folder / "unit-tiny.safetensors"))
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "loras", ([str(folder)], {".safetensors"}))
    return "unit-tiny.safetensors"


@pytest.fixture
def lora_file(pack, tiny, tmp_path, monkeypatch):
    return saved_lora(pack, tiny.lora, tmp_path, monkeypatch)


def test_make_and_apply_lbw_give_what_the_loader_gives(pack, tiny, lora_file):
    vector = "1,0,1,1,1,1,1,1,0.5,1,1,1,1,1,1,1,0"
    nodes = pack.lora_block_weight
    lbw_model, populated = nodes.MakeLBW().doit(tiny.model, tiny.clip, lora_file, False, 0, 4.0, 1.0, "Preset", vector)
    applied = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, lbw_model))
    model, clip, loaded = nodes.LoraLoaderBlockWeight().doit(tiny.model, tiny.clip, lora_file, 0.8, 0.5, False, 0, 4.0, 1.0, "Preset", vector)
    assert populated == loaded == vector
    expected = weights(model, clip)
    for key in expected:
        torch.testing.assert_close(applied[key], expected[key])


@pytest.mark.parametrize("base", ["1", "0.5", "0"])
def test_an_sd3_lora_patches_its_context_weights_into_the_model_and_its_text_encoder_weights_into_the_clip(pack, tiny_sd3, tmp_path, monkeypatch, base):
    vector = f"{base},{base}"
    nodes = pack.lora_block_weight
    lora_name = saved_lora(pack, tiny_sd3.lora, tmp_path, monkeypatch)
    loaded, populated = lbw(pack, tiny_sd3, vector)
    lbw_model, _ = nodes.MakeLBW().doit(tiny_sd3.model, tiny_sd3.clip, lora_name, False, 0, 4.0, 1.0, "Preset", vector)
    applied = weights(*nodes.ApplyLBW.doit(tiny_sd3.model, tiny_sd3.clip, 0.8, 0.5, lbw_model))
    assert populated == vector
    ratio, unpatched = float(base), weights(tiny_sd3.model, tiny_sd3.clip)
    expected = comfy_lora(tiny_sd3, 0.8 * ratio, 0.5 * ratio)
    for got in (loaded, applied):
        for key in SD3_WEIGHTS + [TEXT]:
            if ratio:
                assert not torch.equal(got[key], unpatched[key]), key
                torch.testing.assert_close(got[key], expected[key])
            else:
                assert torch.equal(got[key], unpatched[key]), key


def test_the_loader_passes_the_model_on_when_bypassed_or_at_zero_strength(pack, tiny, lora_file):
    loader = pack.lora_block_weight.LoraLoaderBlockWeight()
    assert loader.doit(tiny.model, tiny.clip, lora_file, 1.0, 1.0, False, 0, 4.0, 1.0, "Preset", ONES, bypass=True) == (tiny.model, tiny.clip, "")
    assert loader.doit(tiny.model, tiny.clip, lora_file, 0.0, 0.0, False, 0, 4.0, 1.0, "Preset", ONES) == (tiny.model, tiny.clip, "")


def test_make_lbw_when_bypassed_gives_a_model_that_patches_nothing(pack, tiny, lora_file):
    nodes = pack.lora_block_weight
    lbw_model, populated = nodes.MakeLBW().doit(tiny.model, tiny.clip, lora_file, False, 0, 4.0, 1.0, "Preset", ONES, bypass=True)
    assert populated == ""
    applied, base = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, lbw_model)), weights(tiny.model, tiny.clip)
    for key in base:
        assert torch.equal(applied[key], base[key]), key
    assert len(nodes.CreateHookLBW.doit(lbw_model, 0.8, 0.5)[0]) == 0


def test_lora_block_info_counts_the_weights_of_each_block(pack, tiny, lora_file):
    pack.lora_block_weight.LoraBlockInfo().doit(tiny.model, tiny.clip, lora_file, "", "5")
    ((event, data),) = pack.prompt_server.sent
    assert (event, data["node_id"], data["widget_name"]) == ("inspire-node-feedback", "5", "block_info")
    text = data["data"]
    assert "[Input blocks] (6, Subs=6)" in text and " IN8: 1\n" in text
    assert "[Middle blocks] (1, Subs=1)" in text and " MID1: 1\n" in text
    assert "[Output blocks] (9, Subs=9)" in text and " OUT11: 1\n" in text
    assert "[Base blocks] (2, Subs=2)" in text and " TXT_ENC0: 1\n" in text and " out.2.weight\n" in text


@pytest.fixture
def alpha_lora_file(pack, tiny, tmp_path, monkeypatch):
    import comfy.utils
    lora = dict(tiny.lora)
    for name in tiny.lora:
        if name.endswith(".lora_up.weight"):
            lora[name.replace(".lora_up.weight", ".alpha")] = torch.tensor(1.0)
    comfy.utils.save_torch_file(lora, str(tmp_path / "unit-alpha.safetensors"))
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "loras", ([str(tmp_path)], {".safetensors"}))
    return "unit-alpha.safetensors"


@pytest.fixture
def lbw_folder(pack, tmp_path, monkeypatch):
    folder = tmp_path / "lbw_models"
    folder.mkdir()
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "lbw_models", ([str(folder)], {".safetensors"}))
    return folder


def saved_and_loaded(pack, lbw_model, folder):
    pack.lora_block_weight.SaveLBW().doit(lbw_model, "unit")
    (file,) = folder.iterdir()
    return pack.lora_block_weight.LoadLBW().doit(file.name)[0]


def test_a_saved_lbw_model_applies_as_the_one_it_was_saved_from(pack, tiny, alpha_lora_file, lbw_folder):
    nodes = pack.lora_block_weight
    made, _ = nodes.MakeLBW().doit(tiny.model, tiny.clip, alpha_lora_file, False, 0, 4.0, 1.0, "Preset", "1,0,1,1,1,1,1,1,0.5,1,1,1,1,1,1,1,0")
    loaded = saved_and_loaded(pack, made, lbw_folder)
    expected = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, made))
    got = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, loaded))
    base = weights(tiny.model, tiny.clip)
    for key in expected:
        assert torch.equal(got[key], expected[key]), key
    muted, half = SD15_BLOCKS_IN_VECTOR_ORDER[0], SD15_BLOCKS_IN_VECTOR_ORDER[7]
    assert torch.equal(got[muted], base[muted])
    assert not torch.equal(got[half], base[half]) and not torch.equal(got[TEXT], base[TEXT])


def test_a_file_saved_by_an_older_version_loads_and_applies(pack, tiny, alpha_lora_file, lbw_folder):
    import comfy.utils
    vector = "1,0,1,1,1,1,1,1,0.5,1,1,1,1,1,1,1,0"
    names = {"diffusion_model." + key + ".weight": "lora_unet_" + key.replace(".", "_") for key in SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE]}
    names[TEXT + ".weight"] = "lora_te_text_model_encoder_layers_0_mlp_fc1"
    muted = ["diffusion_model." + SD15_BLOCKS_IN_VECTOR_ORDER[i] + ".weight" for i in (0, 15)]
    tensors, blocks = {}, {}
    for key, name in names.items():
        if key not in muted:
            up, down = f"t{len(tensors) + 1}", f"t{len(tensors) + 2}"
            tensors[up], tensors[down] = tiny.lora[name + ".lora_up.weight"], tiny.lora[name + ".lora_down.weight"]
            ratio = 0.5 if key == "diffusion_model." + SD15_BLOCKS_IN_VECTOR_ORDER[7] + ".weight" else 1.0
            blocks[key] = [["lora", [up, down, 1.0, None, None]], ratio]
    comfy.utils.save_torch_file(tensors, str(lbw_folder / "old.lbw.safetensors"),
                                metadata={"prompt": "", "format": "Inspire LBW 1.0", "muted_blocks": str(muted), "blocks": json.dumps(blocks)})
    nodes = pack.lora_block_weight
    loaded = nodes.LoadLBW().doit("old.lbw.safetensors")[0]
    got = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, loaded))
    expected = weights(*nodes.LoraLoaderBlockWeight().doit(tiny.model, tiny.clip, alpha_lora_file, 0.8, 0.5, False, 0, 4.0, 1.0, "Preset", vector)[:2])
    for key in expected:
        assert torch.equal(got[key], expected[key]), key


def test_a_patch_for_a_part_of_a_weight_keeps_its_part(pack, tiny, lbw_folder):
    import comfy.lora
    part = {"part.lora_up.weight": torch.randn(2, RANK), "part.lora_down.weight": torch.randn(RANK, SIZE)}
    patches = comfy.lora.load_lora(part, {"part": ("diffusion_model." + OUTSIDE + ".weight", (0, 1, 2))})
    made = {"blocks": {key: (patch, 1.0) for key, patch in patches.items()}, "muted": []}
    loaded = saved_and_loaded(pack, made, lbw_folder)
    expected = weights(*pack.lora_block_weight.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, made))[OUTSIDE]
    got = weights(*pack.lora_block_weight.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, loaded))[OUTSIDE]
    base = weights(tiny.model, tiny.clip)[OUTSIDE]
    assert torch.equal(got, expected)
    assert torch.equal(got[[0, 3]], base[[0, 3]]) and not torch.equal(got[1:3], base[1:3])


@pytest.mark.parametrize("muted", [False, True])
def test_a_patch_applied_through_a_function_stops_the_save_with_its_name(pack, lbw_folder, muted):
    import comfy.lora
    import comfy.utils
    norm = {"norm_out.lora_up.weight": torch.randn(SIZE, RANK), "norm_out.lora_down.weight": torch.randn(RANK, SIZE)}
    patches = comfy.lora.load_lora(norm, {"norm_out": ("diffusion_model.final_layer.adaLN_modulation.1.weight", None, comfy.utils.swap_scale_shift)})
    made = {"blocks": {}, "muted": list(patches)} if muted else {"blocks": {key: (patch, 1.0) for key, patch in patches.items()}, "muted": []}
    with pytest.raises(ValueError, match="'diffusion_model.final_layer.adaLN_modulation.1.weight'.*'swap_scale_shift'"):
        pack.lora_block_weight.SaveLBW().doit(made, "unit")
    assert not any(lbw_folder.iterdir())


def hooked(tiny, hooks):
    import comfy.hooks
    found = {}
    for patcher, prefix, target in ((tiny.model, "diffusion_model.", comfy.hooks.EnumWeightTarget.Model), (tiny.clip.patcher, "", comfy.hooks.EnumWeightTarget.Clip)):
        patcher = patcher.clone()
        patcher.register_all_hook_patches(hooks, comfy.hooks.create_target_dict(target))
        patcher.patch_hooks(hooks)
        found.update({key[len(prefix):-len(".weight")]: value.clone() for key, value in patcher.model.state_dict().items()})
        patcher.unpatch_hooks()
    return found


def make_lbw(pack, tiny, lora_file, vector):
    return pack.lora_block_weight.MakeLBW().doit(tiny.model, tiny.clip, lora_file, False, 0, 4.0, 1.0, "Preset", vector)[0]


def assert_same_weights(got, expected):
    assert got.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(got[key], expected[key])


HOOK_VECTOR = "0.5,1,0,1,1,1,1,1,0.25,1,1,1,1,1,1,1,2"


def test_sub_block_values_reach_the_weights_through_apply_lbw_a_hook_and_a_saved_file(pack, tiny_sub, tmp_path, monkeypatch, lbw_folder):
    nodes = pack.lora_block_weight
    made = make_lbw(pack, tiny_sub, saved_lora(pack, tiny_sub.lora, tmp_path, monkeypatch), ",".join(["1", "0 1 0.5"] + ["1"] * 15))
    for got in (weights(*nodes.ApplyLBW.doit(tiny_sub.model, tiny_sub.clip, 0.8, 0.5, made)),
                hooked(tiny_sub, nodes.CreateHookLBW.doit(made, 0.8, 0.5)[0]),
                weights(*nodes.ApplyLBW.doit(tiny_sub.model, tiny_sub.clip, 0.8, 0.5, saved_and_loaded(pack, made, lbw_folder)))):
        assert shares(got, tiny_sub, IN1_SUB_BLOCKS + SD15_BLOCKS_IN_VECTOR_ORDER[1:2]) == [0, 1, 0.5, 1]


def test_create_hook_lbw_patches_as_apply_lbw(pack, tiny, lora_file):
    nodes = pack.lora_block_weight
    lbw_model = make_lbw(pack, tiny, lora_file, HOOK_VECTOR)
    hooks, = nodes.CreateHookLBW.doit(lbw_model, 0.8, 0.5)
    got = hooked(tiny, hooks)
    assert_same_weights(got, weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, lbw_model)))
    base = weights(tiny.model, tiny.clip)
    assert torch.equal(got[SD15_BLOCKS_IN_VECTOR_ORDER[1]], base[SD15_BLOCKS_IN_VECTOR_ORDER[1]])
    assert all(not torch.equal(got[key], base[key]) for key in base if key != SD15_BLOCKS_IN_VECTOR_ORDER[1])


def test_a_hook_keyframe_scales_the_lbw_hooks(pack, tiny, lora_file):
    from comfy_extras.nodes_hooks import CreateHookKeyframe, SetHookKeyframes
    nodes = pack.lora_block_weight
    lbw_model = make_lbw(pack, tiny, lora_file, HOOK_VECTOR)
    hooks, = nodes.CreateHookLBW.doit(lbw_model, 0.8, 0.5)
    hook_kf, = CreateHookKeyframe().create_hook_keyframe(0.5, 0.0)
    half, = SetHookKeyframes().set_hook_keyframes(hooks, hook_kf)
    assert_same_weights(hooked(tiny, half), weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.4, 0.25, lbw_model)))


def test_create_hook_lbw_keeps_the_prev_hooks(pack, tiny, lora_file):
    nodes = pack.lora_block_weight
    first_lbw = make_lbw(pack, tiny, lora_file, "1,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1")
    second_lbw = make_lbw(pack, tiny, lora_file, HOOK_VECTOR)
    first, = nodes.CreateHookLBW.doit(first_lbw, 0.8, 0.5)
    first_weights = hooked(tiny, first)
    both, = nodes.CreateHookLBW.doit(second_lbw, 0.3, 0.7, prev_hooks=first)
    model, clip = nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first_lbw)
    assert_same_weights(hooked(tiny, both), weights(*nodes.ApplyLBW.doit(model, clip, 0.3, 0.7, second_lbw)))
    assert_same_weights(hooked(tiny, first), first_weights)
    assert_same_weights(hooked(tiny, nodes.CreateHookLBW.doit(second_lbw, 0.0, 0.0, prev_hooks=first)[0]), first_weights)


@pytest.fixture
def two_lbw_models(pack, tiny, lora_file, tmp_path):
    import comfy.utils
    comfy.utils.save_torch_file({name: torch.randn_like(value) for name, value in tiny.lora.items()}, str(tmp_path / "unit-other.safetensors"))
    return make_lbw(pack, tiny, lora_file, "1,0,1,1,1,1,1,1,0.5,1,1,1,1,1,1,1,0"), make_lbw(pack, tiny, "unit-other.safetensors", HOOK_VECTOR)


def chained(pack, tiny, first, second):
    nodes = pack.lora_block_weight
    return weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 0.3, 0.7, second))


def stack(pack, lbw_model, strength_model, strength_clip, prev_lbw_model=None):
    return pack.lora_block_weight.StackLBW.doit(strength_model, strength_clip, prev_lbw_model=prev_lbw_model, lbw_model=lbw_model)


def stacked(pack, first, second):
    return stack(pack, second, 0.3, 0.7, prev_lbw_model=stack(pack, first, 0.8, 0.5)[0])[0]


def assert_equal_weights(got, expected):
    assert got.keys() == expected.keys()
    for key in expected:
        assert torch.equal(got[key], expected[key]), key


def test_stacked_lbw_models_apply_as_one_apply_lbw_after_the_other(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    expected = chained(pack, tiny, first, second)
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, stacked(pack, first, second))), expected)
    base, alone = weights(tiny.model, tiny.clip), weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.3, 0.7, second))
    only_second, both = SD15_BLOCKS_IN_VECTOR_ORDER[0], SD15_BLOCKS_IN_VECTOR_ORDER[2]
    assert torch.equal(expected[only_second], alone[only_second]) and not torch.equal(expected[only_second], base[only_second])
    assert not torch.equal(expected[both], alone[both])


def test_the_strengths_of_apply_lbw_scale_every_lora_of_a_stack(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    halved = stack(pack, second, 0.6, 1.4, prev_lbw_model=stack(pack, first, 1.6, 1.0)[0])[0]
    assert_same_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.5, 0.5, halved)), chained(pack, tiny, first, second))


def test_a_stack_put_on_a_stack_keeps_the_order_and_multiplies_the_strengths(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    inner = stack(pack, second, 0.6, 1.4, prev_lbw_model=stack(pack, first, 1.6, 1.0)[0])[0]
    outer, = stack(pack, inner, 0.5, 0.5, prev_lbw_model=first)
    model, clip = nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, first)
    expected = weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(model, clip, 0.8, 0.5, first), 0.3, 0.7, second))
    assert_same_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, outer)), expected)


def test_a_saved_stack_applies_as_the_stack_it_was_saved_from(pack, tiny, two_lbw_models, lbw_folder):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    loaded = saved_and_loaded(pack, stacked(pack, first, second), lbw_folder)
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, loaded)), chained(pack, tiny, first, second))
    again, = stack(pack, first, 1.0, 1.0, prev_lbw_model=loaded)
    model, clip = nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 0.3, 0.7, second)
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, again)), weights(*nodes.ApplyLBW.doit(model, clip, 1.0, 1.0, first)))


def test_an_lbw_model_put_on_a_stack_twice_is_saved_with_its_tensors_once(pack, tiny, two_lbw_models, lbw_folder):
    from safetensors import safe_open
    nodes = pack.lora_block_weight
    first, _ = two_lbw_models
    twice, = stack(pack, first, 0.3, 0.7, prev_lbw_model=first)
    loaded = saved_and_loaded(pack, twice, lbw_folder)
    expected = weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, first), 0.3, 0.7, first))
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, loaded)), expected)
    (file,) = lbw_folder.iterdir()
    with safe_open(file, framework="pt") as saved:
        assert len(saved.keys()) == 2 * len(first["blocks"])


def test_create_hook_lbw_patches_a_stack_as_apply_lbw(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    hooks, = nodes.CreateHookLBW.doit(stacked(pack, first, second), 1.0, 1.0)
    assert_same_weights(hooked(tiny, hooks), chained(pack, tiny, first, second))


def test_a_lora_at_strength_zero_in_a_stack_gets_no_hook(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    off, = stack(pack, second, 0.0, 0.0, prev_lbw_model=stack(pack, first, 0.8, 0.5)[0])
    hooks, = nodes.CreateHookLBW.doit(off, 1.0, 1.0)
    chained, = nodes.CreateHookLBW.doit(second, 0.0, 0.0, prev_hooks=nodes.CreateHookLBW.doit(first, 0.8, 0.5)[0])
    assert len(hooks) == len(chained)
    assert_same_weights(hooked(tiny, hooks), hooked(tiny, chained))


def test_a_stack_node_without_lbw_model_passes_on_prev_lbw_model(pack, tiny, two_lbw_models):
    first, second = two_lbw_models
    kept, = stack(pack, None, 0.3, 0.7, prev_lbw_model=stack(pack, first, 0.8, 0.5)[0])
    nodes = pack.lora_block_weight
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, kept)), weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first)))


def make_on(pack, tiny, lora_file, vector, prev_lbw_model, bypass=False):
    return pack.lora_block_weight.MakeLBW().doit(tiny.model, tiny.clip, lora_file, False, 0, 4.0, 1.0, "Preset", vector, bypass=bypass, prev_lbw_model=prev_lbw_model)[0]


def test_make_lbw_puts_its_lora_on_prev_lbw_model(pack, tiny, two_lbw_models, lbw_folder):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    both = make_on(pack, tiny, "unit-other.safetensors", HOOK_VECTOR, first)
    expected = weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 0.8, 0.5, second))
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, both)), expected)
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, saved_and_loaded(pack, both, lbw_folder))), expected)
    assert set(first) == {"blocks", "muted"}


def test_a_bypassed_make_lbw_gives_prev_lbw_model(pack, tiny, two_lbw_models):
    first, _ = two_lbw_models
    assert make_on(pack, tiny, "unit-other.safetensors", HOOK_VECTOR, first, bypass=True) is first


def test_make_lbw_goes_on_a_stack_with_strengths(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    both = make_on(pack, tiny, "unit-other.safetensors", HOOK_VECTOR, stack(pack, first, 0.8, 0.5)[0])
    expected = weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 1.0, 1.0, second))
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, both)), expected)


def test_load_lbw_puts_its_file_on_prev_lbw_model(pack, tiny, two_lbw_models, lbw_folder):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    nodes.SaveLBW().doit(second, "second")
    (file,) = lbw_folder.iterdir()
    both, = nodes.LoadLBW().doit(file.name, prev_lbw_model=first)
    expected = weights(*nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 0.8, 0.5, second))
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, both)), expected)


@pytest.mark.parametrize("node", ["MakeLBW", "LoadLBW", "StackLBW"])
def test_the_first_lbw_input_of_a_node_is_prev_lbw_model(pack, lbw_folder, node):
    inputs = getattr(pack.lora_block_weight, node).INPUT_TYPES()
    assert [name for part in ("required", "optional") for name, kind in inputs.get(part, {}).items() if kind[0] == "LBW_MODEL"][0] == "prev_lbw_model"


def test_make_lbw_on_a_stack_of_two_applies_as_three_apply_lbw_in_the_order_of_the_stack(pack, tiny, two_lbw_models):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    three = make_on(pack, tiny, "unit-other.safetensors", HOOK_VECTOR, stacked(pack, first, second))
    model, clip = nodes.ApplyLBW.doit(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first), 0.3, 0.7, second)
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, three)), weights(*nodes.ApplyLBW.doit(model, clip, 1.0, 1.0, second)))


def test_putting_a_lora_on_an_lbw_model_leaves_that_model_as_it_was(pack, tiny, two_lbw_models, lbw_folder):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    alone = weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first))
    nodes.SaveLBW().doit(second, "second")
    (file,) = lbw_folder.iterdir()
    make = nodes.MakeLBW()
    for put in (lambda: make.doit(tiny.model, tiny.clip, "unit-other.safetensors", False, 0, 4.0, 1.0, "Preset", HOOK_VECTOR, prev_lbw_model=first)[0],
                lambda: nodes.LoadLBW().doit(file.name, prev_lbw_model=first)[0], lambda: stack(pack, second, 0.3, 0.7, prev_lbw_model=first)[0]):
        once, again = put(), put()
        assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, again)), weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, once)))
        assert set(first) == {"blocks", "muted"}
        assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 0.8, 0.5, first)), alone)


@pytest.mark.parametrize("node", ["Make LBW", "Load LBW", "Stack LBW, prev_lbw_model", "Stack LBW, lbw_model"])
def test_a_node_that_puts_a_stack_and_a_lora_together_leaves_the_stack_as_it_was(pack, tiny, two_lbw_models, lbw_folder, node):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    nodes.SaveLBW().doit(first, "unit")
    (file,) = lbw_folder.iterdir()
    given = stacked(pack, first, second)
    {"Make LBW": lambda: make_on(pack, tiny, "unit-other.safetensors", HOOK_VECTOR, given),
     "Load LBW": lambda: nodes.LoadLBW().doit(file.name, prev_lbw_model=given),
     "Stack LBW, prev_lbw_model": lambda: stack(pack, first, 0.6, 1.4, prev_lbw_model=given),
     "Stack LBW, lbw_model": lambda: stack(pack, given, 0.6, 1.4, prev_lbw_model=first)}[node]()
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, given)), chained(pack, tiny, first, second))


def test_a_patch_applied_through_a_function_below_a_stack_stops_the_save_with_its_name(pack, two_lbw_models, lbw_folder):
    import comfy.lora
    import comfy.utils
    first, _ = two_lbw_models
    norm = {"norm_out.lora_up.weight": torch.randn(SIZE, RANK), "norm_out.lora_down.weight": torch.randn(RANK, SIZE)}
    patches = comfy.lora.load_lora(norm, {"norm_out": ("diffusion_model.final_layer.adaLN_modulation.1.weight", None, comfy.utils.swap_scale_shift)})
    below = {"blocks": {key: (patch, 1.0) for key, patch in patches.items()}, "muted": []}
    with pytest.raises(ValueError, match="'diffusion_model.final_layer.adaLN_modulation.1.weight'.*'swap_scale_shift'"):
        pack.lora_block_weight.SaveLBW().doit(stack(pack, first, 1.0, 1.0, prev_lbw_model=below)[0], "unit")
    assert not any(lbw_folder.iterdir())


def test_a_loaded_stack_saved_again_applies_the_same(pack, tiny, two_lbw_models, lbw_folder):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    loaded = saved_and_loaded(pack, stacked(pack, first, second), lbw_folder)
    (file,) = lbw_folder.iterdir()
    file.unlink()
    assert_equal_weights(weights(*nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, saved_and_loaded(pack, loaded, lbw_folder))), chained(pack, tiny, first, second))


def test_one_lora_is_saved_in_the_file_format_of_the_older_versions(pack, tiny, two_lbw_models, lbw_folder):
    from safetensors import safe_open
    first, second = two_lbw_models
    pack.lora_block_weight.SaveLBW().doit(first, "one")
    pack.lora_block_weight.SaveLBW().doit(stacked(pack, first, second), "two")
    one, two = sorted(lbw_folder.iterdir())
    with safe_open(one, framework="pt") as file:
        metadata = file.metadata()
    assert metadata["format"] == "Inspire LBW 1.0" and set(metadata) == {"format", "muted_blocks", "blocks", "prompt"}
    assert isinstance(json.loads(metadata["blocks"]), dict)
    with safe_open(two, framework="pt") as file:
        metadata = file.metadata()
    assert metadata["format"] == "Inspire LBW 2.0" and isinstance(json.loads(metadata["blocks"]), list)


ZIMAGE = {"image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": 8, "n_layers": 30, "n_heads": 1, "n_kv_heads": 1,
          "axes_dims": [4, 2, 2], "axes_lens": [8, 8, 8], "cap_feat_dim": 8, "qk_norm": True, "z_image_modulation": True, "multiple_of": 4}
ZIMAGE_LORA_LAYER = ["attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0", "feed_forward.w1"]
ZIMAGE_LORA_OUTSIDE = ["noise_refiner.0.attention.to_out.0", "context_refiner.1.feed_forward.w1", "x_embedder"]
ZIMAGE_OUTSIDE = ["noise_refiner.0.attention.out", "context_refiner.1.feed_forward.w1", "x_embedder", TEXT]
DEFAULT_VECTOR = "1,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1"


@pytest.fixture
def tiny_zimage(pack):
    import comfy.lora
    import comfy.model_patcher
    import comfy.supported_models
    text = tiny_models([])
    cpu = torch.device("cpu")
    unet = comfy.supported_models.ZImage(ZIMAGE).get_model({}, device=cpu)
    for weight in unet.parameters():
        weight.data.normal_()
    key_map, state_dict = comfy.lora.model_lora_keys_unet(unet, {}), unet.state_dict()
    lora = dict(text.lora)
    for name in [f"layers.{n}.{w}" for n in range(30) for w in ZIMAGE_LORA_LAYER] + ZIMAGE_LORA_OUTSIDE:
        to = key_map["diffusion_model." + name]
        weight, rows = (to[0], to[1][2]) if isinstance(to, tuple) else (to, state_dict[to].shape[0])
        lora[f"diffusion_model.{name}.lora_B.weight"] = torch.randn(rows, RANK)
        lora[f"diffusion_model.{name}.lora_A.weight"] = torch.randn(RANK, state_dict[weight].shape[1])
    return SimpleNamespace(model=comfy.model_patcher.ModelPatcher(unet, cpu, cpu), clip=text.clip, lora=lora)


def zimage_shares(got, tiny):
    base, full = weights(tiny.model, tiny.clip), comfy_lora(tiny)

    def share(key):
        diff = full[key] - base[key]
        return round(float(((got[key] - base[key]) * diff).sum() / diff.pow(2).sum()), 3)
    layers = [{share(f"layers.{n}.{w}") for w in ("attention.qkv", "attention.out", "feed_forward.w1")} for n in range(30)]
    assert all(len(layer) == 1 for layer in layers), layers
    return [layer.pop() for layer in layers], {key: share(key) for key in ZIMAGE_OUTSIDE}


@pytest.mark.parametrize("inverse", [False, True])
def test_a_zimage_lora_takes_a_value_for_each_of_its_30_layers_and_the_first_value_for_the_refiners_and_the_rest(pack, tiny_zimage, inverse):
    layers = [[1, 0.5, 0][n % 3] for n in range(30)]
    vector = [0.25] + layers
    if inverse:
        vector = [1 - x for x in vector]
    got, populated = lbw(pack, tiny_zimage, ",".join(map(str, vector)), inverse=inverse)
    assert (populated, zimage_shares(got, tiny_zimage)) == (",".join(map(str, [0.25] + layers)), (layers, dict.fromkeys(ZIMAGE_OUTSIDE, 0.25)))


def test_the_default_vector_leaves_out_layers_0_to_6_of_a_zimage_lora(pack, tiny_zimage):
    got, populated = lbw(pack, tiny_zimage, DEFAULT_VECTOR)
    assert (populated, zimage_shares(got, tiny_zimage)) == (DEFAULT_VECTOR, ([0] * 7 + [1] * 23, dict.fromkeys(ZIMAGE_OUTSIDE, 1)))


@pytest.mark.parametrize("spec,base,layers", [
    ("%base=0.5,default=0,layer1-10=1,layer21-30=0.25", 0.5, [1] * 10 + [0] * 10 + [0.25] * 10),
    ("%layer=0.5,layer12=1", 1, [0.5] * 11 + [1] + [0.5] * 18),
])
def test_a_block_spec_names_the_layers_of_a_zimage_lora_as_layer(pack, tiny_zimage, spec, base, layers):
    got, populated = lbw(pack, tiny_zimage, spec)
    assert (populated, zimage_shares(got, tiny_zimage)) == (",".join(map(str, [base] + layers)), (layers, dict.fromkeys(ZIMAGE_OUTSIDE, base)))


@pytest.mark.parametrize("name,on", [("ZIMAGE-ALL", range(30)), ("ZIMAGE-1to10", range(0, 10)), ("ZIMAGE-11to20", range(10, 20)), ("ZIMAGE-21to30", range(20, 30))])
def test_the_zimage_presets_apply_the_lora_to_their_layers(pack, tiny_zimage, name, on):
    layers = [1 if n in on else 0 for n in range(30)]
    got, populated = lbw(pack, tiny_zimage, name)
    assert (populated, zimage_shares(got, tiny_zimage)) == (",".join(map(str, [1] + layers)), (layers, dict.fromkeys(ZIMAGE_OUTSIDE, 1)))


def test_lora_block_info_lists_the_layers_of_a_zimage_lora(pack, tiny_zimage, tmp_path, monkeypatch):
    lora_name = saved_lora(pack, tiny_zimage.lora, tmp_path, monkeypatch)
    pack.lora_block_weight.LoraBlockInfo().doit(tiny_zimage.model, tiny_zimage.clip, lora_name, "", "5")
    ((_, data),) = pack.prompt_server.sent
    text = data["data"]
    assert "-------[Layers(DiT)] (30, Subs=150)-------\n LAYER0: 5\n LAYER1: 5\n LAYER2: 5\n" in text and " LAYER10: 5\n" in text and " LAYER29: 5\n" in text
    assert "[Base blocks] (4, Subs=4)" in text and " TXT_ENC0: 1\n" in text
    assert " context_refiner.1.feed_forward.w1.weight\n noise_refiner.0.attention.out.weight\n x_embedder.weight\n" in text


SD15_EVERY_BLOCK = [f"input_blocks.{n}.0" for n in range(12)] + [f"middle_block.{n}.0" for n in range(3)] + [f"output_blocks.{n}.0" for n in range(12)]
SD15_IDS = ["IN1", "IN2", "IN4", "IN5", "IN7", "IN8", "MID1"] + [f"OUT{n}" for n in range(3, 12)]


@pytest.fixture
def tiny_full(pack):
    return tiny_models(SD15_EVERY_BLOCK + SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE], SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE])


def sd15(base, rest, values):
    return ",".join([base] + [values.get(block, rest) for block in SD15_IDS])


OUTS = dict.fromkeys(SD15_IDS[7:], "1")


@pytest.mark.parametrize("spec,populated", [
    ("%default=0, base=1, in5=1", sd15("1", "0", {"IN7": "1"})),
    ("%default=0, base=1, IN7=1", sd15("1", "0", {"IN7": "1"})),
    ("%default=0, base=1, IN07=1", sd15("1", "0", {"IN7": "1"})),
    ("%default=0, base=1, MID=1", sd15("1", "0", {"MID1": "1"})),
    ("%default=0, base=1, OUT3-5=1", sd15("1", "0", {"OUT3": "1", "OUT4": "1", "OUT5": "1"})),
    ("%default=0, base=1, out1-2=0.5, OUT9-11=0.25", sd15("1", "0", {"OUT3": "0.5", "OUT4": "0.5", "OUT9": "0.25", "OUT10": "0.25", "OUT11": "0.25"})),
    ("%default=0, base=1, all2of2=1", sd15("1", "0", OUTS)),
    ("%default=0, base=1, all2-3of3=1", sd15("1", "0", {"MID1": "1", **OUTS})),
    ("%default=0, base=1, in2of2=1", sd15("1", "0", {"IN7": "1", "IN8": "1"})),
    ("%default=0, base=1, IN2of2=1", sd15("1", "0", {"IN7": "1", "IN8": "1"})),
    ("%all1of3=1, all2of3=0.6, all3of3=0.2", sd15("1", "1", {"MID1": "0.6", **dict.fromkeys(OUTS, "0.2")})),
    ("%all=~[1,0.6,0.2]", sd15("1", "1", {"MID1": "0.6", **dict.fromkeys(OUTS, "0.2")})),
    ("%all=~[1,0.6,0.2], IN8=0", sd15("1", "1", {"IN8": "0", "MID1": "0.6", **dict.fromkeys(OUTS, "0.2")})),
    ("%default=0, in=~[0,1]", sd15("0", "0", {"IN7": "1", "IN8": "1"})),
    ("%default=0, base=1, in=[0.2,0.4,0.6]", sd15("1", "0", {"IN1": "0.2", "IN2": "0.4", "IN4": "0.6", "IN5": "0.6", "IN7": "0.6", "IN8": "0.6"})),
    ("%default=0.7, base=1, OUT9-11=0.3", sd15("1", "0.7", {"OUT9": "0.3", "OUT10": "0.3", "OUT11": "0.3"})),
])
def test_a_named_weight_picks_blocks_by_their_order_in_the_lora_their_place_in_the_model_or_a_part_of_the_model(pack, tiny_full, spec, populated):
    from comfy_execution.utils import CurrentNodeContext
    with CurrentNodeContext("prompt", "7"):
        got, shown = lbw(pack, tiny_full, spec)
    assert (shown, pack.prompt_server.sent) == (populated, [])
    assert shares(got, tiny_full, SD15_BLOCKS_IN_VECTOR_ORDER) == [float(value) for value in populated.split(",")[1:]]


def test_an_id_picks_the_same_block_of_a_lora_and_of_a_locon(pack, tiny_full):
    locon = tiny_models(SD15_EVERY_BLOCK + SD15_BLOCKS_IN_VECTOR_ORDER + [OUTSIDE])
    for tiny in (tiny_full, locon):
        got, _ = lbw(pack, tiny, "%default=0, base=1, IN7=0.5")
        assert shares(got, tiny, ["input_blocks.7.1.proj_in", "input_blocks.8.1.proj_in"]) == [0.5, 0]


FLUX_DOUBLE = ["img_attn.qkv", "txt_attn.qkv", "img_mlp.0", "txt_mlp.0"]
FLUX_BLOCKS = [f"double_blocks.{n}.{w}" for n in range(4) for w in FLUX_DOUBLE] + [f"single_blocks.{n}.linear1" for n in range(8)]


@pytest.fixture
def tiny_flux(pack):
    return tiny_models(FLUX_BLOCKS + ["final_layer.linear"])


@pytest.mark.parametrize("spec,doubles,singles", [
    ("%default=0, base=1, double=[0.1,0.2]", ["0.1", "0.2", "0.2", "0.2"], ["0"] * 8),
    ("%double=[0 1 0.5]", ["0 1 0.5 0.5"] * 4, ["1"] * 8),
    ("%double.img=[0 0.5,1]", ["0 1 0.5 1", "1", "1", "1"], ["1"] * 8),
    ("%single=~[0,1]", ["1"] * 4, ["0"] * 4 + ["1"] * 4),
    ("%SINGLE2-5=~[0,1]", ["1"] * 4, ["1", "1", "0", "0", "1", "1", "1", "1"]),
    ("%single3-6=~[0,1]", ["1"] * 4, ["1", "1", "0", "0", "1", "1", "1", "1"]),
    ("%DOUBLE1-2=0.5, SINGLE0=0", ["1", "0.5", "0.5", "1"], ["0"] + ["1"] * 7),
    ("%double.text=0", ["1 0 1 0"] * 4, ["1"] * 8),
    ("%double.image=0", ["0 1 0 1"] * 4, ["1"] * 8),
    ("%all.image=0.5", ["0.5 1 0.5 1"] * 4, ["1"] * 8),
    ("%double.mlp=0", ["1 1 0 0"] * 4, ["1"] * 8),
    ("%default=0, base=1, double=1, double.text=0", ["1 0 1 0"] * 4, ["0"] * 8),
    ("%layer=0.5", ["1"] * 4, ["0.5"] * 8),
])
def test_a_value_goes_to_the_picked_blocks_in_turn_stretched_or_to_the_picked_weights_of_a_block(pack, tiny_flux, spec, doubles, singles):
    got, populated = lbw(pack, tiny_flux, spec)
    assert populated == ",".join(["1"] + doubles + singles)
    applied = [value.split() for value in doubles] + [[value] for value in singles]
    expected = [float(block[min(k, len(block) - 1)]) for block, n in zip(applied, [4] * 4 + [1] * 8) for k in range(n)]
    assert shares(got, tiny_flux, FLUX_BLOCKS) == expected


@pytest.mark.parametrize("spec,text", [
    ("%all.cross=0.5", "no weight for .cross in all"),
    ("%single.text=0", "no weight for .text in single"),
    ("%double=[1,1,1,1,1]", "used 4 of 5 entries of double"),
    ("%DOUBLE0=[0 1 0.5 0.7 0.9], double=[1,1 1 1 1 1]", "more values than sub-blocks in DOUBLE0; more values than sub-blocks in DOUBLE1, DOUBLE2, DOUBLE3"),
    ("%SD-OUTALL", "used 13 of 17 entries of SD-OUTALL"),
    ("%in=1, OUT3=1, double5=1", "the LoRA has no block for in=1, OUT3=1, double5=1"),
    ("%ALL=1, all=-1, in=~1, out=[1,A], double1of0=1, single=[], NO-SUCH-PRESET, default=x", "not read: ALL=1, all=-1, in=~1, out=[1,A], double1of0=1, single=[], NO-SUCH-PRESET, default=x"),
])
def test_named_weights_that_do_not_fit_are_named_and_the_rest_apply(pack, tiny_flux, caplog, spec, text):
    with caplog.at_level(logging.WARNING):
        assert marks(pack, tiny_flux, spec) == [{"node_id": "7", "text": text}]


@pytest.mark.parametrize("model,spec,short,facts", [
    ("tiny_flux", "%in=1", "the LoRA has no block for in=1", ["input blocks of a UNet", "its body is 4 double and 8 single blocks", "use double or single, or all"]),
    ("tiny_flux", "%OUT3=1", "the LoRA has no block for OUT3=1", ["output blocks of a UNet", "4 double and 8 single blocks", "use DOUBLE or SINGLE, or all"]),
    ("tiny", "%double=1", "the LoRA has no block for double=1", ["two-stream blocks", "FLUX", "its body is 9 in, 2 mid and 12 out blocks", "use in, mid or out, or all"]),
    ("tiny_wan", "%layer=1, IN3=1", "the LoRA has no block for IN3=1", ["input blocks of a UNet", "its body is 6 single blocks", "use SINGLE, or all"]),
    ("tiny_no_mid", "%mid=1", "the LoRA has no block for mid=1", ["the model has 2 mid blocks, MID0 to MID1", "this LoRA changes none of them"]),
    ("tiny", "%in7=1", "the LoRA has no block for in7=1", ["this LoRA changes 6 in blocks, IN1, IN2, IN4, IN5, IN7, IN8", "from 1 to 6"]),
    ("tiny_full", "%IN3=1", "the LoRA has no block for IN3=1", ["this LoRA changes IN1, IN2, IN4, IN5, IN7, IN8", "none in IN3."]),
    ("tiny_full", "%IN9-11=1", "the LoRA has no block for IN9-11=1", ["none in IN9 to IN11"]),
    ("tiny_full", "%IN15=1", "the LoRA has no block for IN15=1", ["IN15 is past", "IN0 to IN11"]),
    ("tiny_full", "%in1of12=1", "the LoRA has no block for in1of12=1", ["none in IN0."]),
    ("tiny_flux", "%all.cross=0.5", "no weight for .cross in all", ["attn2, cross_attn", "DOUBLE0", "img_attn.qkv.weight, txt_attn.qkv.weight, img_mlp.0.weight, txt_mlp.0.weight"]),
    ("tiny_flux", "%single.text=0", "no weight for .text in single", [".text needs a two-stream block", "single blocks"]),
    ("tiny_flux", "%double=[1,1,1,1,1]", "used 4 of 5 entries of double", ["4 blocks", "5 entries", "left out 5."]),
    ("tiny_flux", "%SD-OUTALL", "used 13 of 17 entries of SD-OUTALL", ["17 entries", "this LoRA has 12 blocks", "left out 14 to 17."]),
    ("tiny_flux", "%DOUBLE0=[0 1 0.5 0.7 0.9]", "more values than sub-blocks in DOUBLE0", ["DOUBLE0: 4 sub-blocks", "5 values"]),
    ("tiny_flux", "%double.img=[0 1 0.5]", "more values than sub-blocks in DOUBLE0, DOUBLE1, DOUBLE2, DOUBLE3", ["DOUBLE3: 2 sub-blocks that .img picks", "3 values"]),
    ("tiny_flux", "%ALL=1", "not read: ALL=1", ["'ALL' is none of the names", "all, in, IN, mid, MID, out, OUT, double, DOUBLE, single, SINGLE, LAYER, layer, default or base"]),
    ("tiny_flux", "%all=-1, out=[1,A]", "not read: all=-1, out=[1,A]", ["'-1' is not a number", "'[1,A]' is not a number"]),
    ("tiny_flux", "%NO-SUCH-PRESET, default=x", "not read: NO-SUCH-PRESET, default=x", ["not the name of a preset", "default takes a number"]),
])
def test_the_why_of_a_named_weight_that_does_not_fit_says_what_the_model_and_the_lora_have(pack, request, model, spec, short, facts):
    why = whys(pack, request.getfixturevalue(model), spec)[short]
    assert all(fact in why for fact in facts), why


def test_the_why_of_items_that_do_not_fit_has_a_line_for_each_item(pack, tiny):
    found = whys(pack, tiny, "%default=0, in7=1, double=1, foo=1")
    assert [line.partition(": ")[0] for line in found["the LoRA has no block for in7=1, double=1"].splitlines()] == ["in7=1", "double=1", "The node applied the other items."]
    assert found["not read: foo=1"].splitlines()[0].startswith("foo=1: 'foo' is none of the names")


WAN_BLOCK = ["self_attn.q", "cross_attn.q", "ffn.0"]
WAN_BLOCKS = [f"blocks.{n}.{w}" for n in range(6) for w in WAN_BLOCK]
WAN_OUTSIDE = ["noise_refiner.0.attention.qkv", "text_embedding.0"]


@pytest.fixture
def tiny_wan(pack):
    return tiny_models(WAN_BLOCKS + WAN_OUTSIDE)


@pytest.mark.parametrize("spec,base,entry,block", [
    ("%default=0, base=0.5, single=1", "0.5", "1", [1, 1, 1]),
    ("%default=0, base=0.5, layer=1", "0.5", "1", [1, 1, 1]),
    ("%all.cross=0", "1", "1 0 1", [1, 0, 1]),
    ("%all.self=0.5, all.ff=0", "1", "0.5 1 0", [0.5, 1, 0]),
    ("%all.attn.q=0.5", "1", "0.5 0.5 1", [0.5, 0.5, 1]),
    ("%single.attn=[0 0.5]", "1", "0 0.5 1", [0, 0.5, 1]),
    ("%default=0.7, base=1, all.cross=0.35", "1", "0.7 0.35 0.7", [0.7, 0.35, 0.7]),
])
def test_a_model_without_well_known_stacks_reads_the_role_of_a_stack_and_leaves_a_refiner_with_the_base(pack, tiny_wan, spec, base, entry, block):
    got, populated = lbw(pack, tiny_wan, spec)
    assert populated == ",".join([base] + [entry] * 6)
    assert shares(got, tiny_wan, WAN_BLOCKS + WAN_OUTSIDE) == block * 6 + [float(base)] * 2


@pytest.mark.parametrize("outside", ["llm_adapter.blocks.0.self_attn.q", "txtfusion.layerwise_blocks.0.attn.wq", "visual.blocks.0.attn.qkv"])
def test_a_stack_of_the_text_side_or_of_the_picture_encoder_of_a_model_stays_with_the_base(pack, outside):
    tiny = tiny_models(WAN_BLOCKS + [outside])
    got, populated = lbw(pack, tiny, "%default=0, base=0.5, all=1")
    assert populated == ",".join(["0.5"] + ["1"] * 6)
    assert shares(got, tiny, [outside]) == [0.5]


BOOGU_DOUBLE = ["img_instruct_attn.processor.img_to_q", "img_instruct_attn.processor.instruct_to_q", "img_self_attn.to_q", "instruct_feed_forward.linear_1"]


def test_the_text_side_of_a_block_whose_text_parts_start_with_instruct(pack):
    tiny = tiny_models([f"double_stream_layers.{n}.{w}" for n in range(2) for w in BOOGU_DOUBLE])
    assert lbw(pack, tiny, "%double.text=0")[1] == "1,1 0 1 0,1 0 1 0"
    assert lbw(pack, tiny, "%double.image=0")[1] == "1,0 1 0 1,0 1 0 1"


def test_an_element_picks_the_weights_of_a_block_whose_name_holds_it(pack, tiny_sub, tiny_wan):
    got, populated = lbw(pack, tiny_sub, "%IN1.proj=0")
    assert (populated, shares(got, tiny_sub, IN1_SUB_BLOCKS)) == (",".join(["1", "0 0 1"] + ["1"] * 15), [0, 0, 1])
    got, populated = lbw(pack, tiny_wan, "%SINGLE2.cross_attn.q=0")
    assert (populated, shares(got, tiny_wan, WAN_BLOCKS[6:9])) == ("1,1,1,1 0 1,1,1,1", [1, 0, 1])


def test_lora_block_info_gives_the_id_a_named_weight_takes(pack, tiny_wan, tmp_path, monkeypatch):
    lora_name = saved_lora(pack, tiny_wan.lora, tmp_path, monkeypatch)
    pack.lora_block_weight.LoraBlockInfo().doit(tiny_wan.model, tiny_wan.clip, lora_name, "", "5")
    ((_, data),) = pack.prompt_server.sent
    text = data["data"]
    assert "-------[blocks] (6, Subs=18)-------\n SINGLE0: 3\n SINGLE1: 3\n" in text and " SINGLE5: 3\n" in text
    assert "[Base blocks] (3, Subs=3)" in text and " noise_refiner.0.attention.qkv.weight\n text_embedding.0.weight\n" in text


def lbw_blocks(pack, folder, custom):
    shutil.copy(ROOT / "resources" / "lbw-blocks.yaml", folder)
    (folder / "lbw-blocks.custom.yaml").write_text(custom, encoding="utf-8")
    return pack.lora_block_weight.load_lbw_blocks(folder)


@pytest.mark.parametrize("custom,populated,blocks,refiner", [
    ("", "0.5,0,0,0,0,0,0", 0, 0.5),
    ("stacks:\n  blocks: double\n", "0.5,1,1,1,1,1,1", 1, 0.5),
    ("stacks:\n  noise_refiner: double\n", "0.5,0,0,0,0,0,0,1", 0, 1),
    ("stacks:\n  blocks: none\n", "0.5", 0.5, 0.5),
])
def test_a_stack_the_custom_file_names_takes_its_role_or_stays_with_the_base(pack, tiny_wan, tmp_path, monkeypatch, custom, populated, blocks, refiner):
    monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", lbw_blocks(pack, tmp_path, custom))
    got, shown = lbw(pack, tiny_wan, "%default=0, base=0.5, double=1")
    assert (shown, shares(got, tiny_wan, WAN_BLOCKS + WAN_OUTSIDE)) == (populated, [blocks] * 18 + [refiner, 0.5])


def test_the_custom_file_names_a_stack_by_its_whole_name_before_its_last_part(pack, tmp_path, monkeypatch):
    tiny = tiny_models(["main.blocks.0.attn.q", "main.blocks.1.attn.q", "refiner.blocks.0.attn.q"])
    monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", lbw_blocks(pack, tmp_path, "stacks:\n  blocks: double\n"))
    assert lbw(pack, tiny, "%default=0, base=0.5, double=1")[1] == "0.5,1,1,1"
    monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", lbw_blocks(pack, tmp_path, "stacks:\n  blocks: double\n  refiner.blocks: none\n"))
    assert lbw(pack, tiny, "%default=0, base=0.5, double=1")[1] == "0.5,1,1"


@pytest.mark.parametrize("custom,spec,block,before,after", [
    ("elements:\n  cross: [cross_attention]\n", "%all.cross=0", ["cross_attn.q", "cross_attention.q", "ffn.0"], "0 1 1", "0 0 1"),
    ("elements:\n  kv: [to_k, to_v]\n", "%all.kv=0", ["attn.to_q", "attn.to_k", "attn.to_v"], "1", "1 0 0"),
])
def test_an_element_also_picks_the_weights_with_a_word_the_custom_file_gives_it(pack, tmp_path, monkeypatch, custom, spec, block, before, after):
    tiny = tiny_models([f"blocks.{n}.{w}" for n in range(2) for w in block])
    assert lbw(pack, tiny, spec)[1] == f"1,{before},{before}"
    monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", lbw_blocks(pack, tmp_path, custom))
    got, populated = lbw(pack, tiny, spec)
    assert (populated, shares(got, tiny, [f"blocks.1.{w}" for w in block])) == (f"1,{after},{after}", [float(v) for v in after.split()])


@pytest.mark.parametrize("custom,left_out", [
    ("- stacks\n", "is not read"),
    ("elements: [attn3]\n", "elements is left out"),
    ("stack:\n  blocks: double\n", "stack is left out"),
    ("stacks:\n  blocks: doubel\n", "stacks: blocks is left out: 'doubel'"),
    ("elements:\n  cross: attn3\n", "elements: cross is left out: 'attn3'"),
    ("rules:\n  two_streams: [[img_, txt_, vid_]]\n", "rules: two_streams is left out"),
    ("rules:\n  doubel: [twin]\n", "rules: doubel is left out"),
    ("well_known:\n  blocks: {role: single}\n", "well_known: blocks is left out"),
    ("stacks: {blocks: [double\n", "is not read"),
])
def test_a_custom_file_of_the_wrong_shape_is_left_out_and_named_in_the_log(pack, tmp_path, caplog, custom, left_out):
    shipped = lbw_blocks(pack, tmp_path, "")
    with caplog.at_level(logging.WARNING):
        assert lbw_blocks(pack, tmp_path, custom) == shipped
    assert f"[Inspire Pack] LoRA Block Weight: {tmp_path / 'lbw-blocks.custom.yaml'}" in caplog.text and left_out in caplog.text


def test_a_wrong_entry_of_the_custom_file_is_left_out_and_its_other_entries_apply(pack, tiny_wan, tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", lbw_blocks(pack, tmp_path, "stacks:\n  noise_refiner: doubel\n  blocks: double\nelements:\n  cross: attn3\n"))
    assert "stacks: noise_refiner is left out" in caplog.text and "elements: cross is left out" in caplog.text
    assert lbw(pack, tiny_wan, "%default=0, base=0.5, double=1")[1] == "0.5,1,1,1,1,1,1"


@pytest.mark.parametrize("shipped", [None, "stacks: {blocks: [double\n", "- a list\n"])
def test_a_shipped_file_that_cannot_be_read_stops_nothing_and_every_weight_goes_with_the_base(pack, tiny, tmp_path, monkeypatch, caplog, shipped):
    if shipped is not None:
        (tmp_path / "lbw-blocks.yaml").write_text(shipped, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        monkeypatch.setattr(pack.lora_block_weight, "LBW_BLOCKS", pack.lora_block_weight.load_lbw_blocks(tmp_path))
    assert f"{tmp_path / 'lbw-blocks.yaml'} is not read" in caplog.text
    assert lbw(pack, tiny, "0.5,1,1")[1] == "0.5"
    assert lbw(pack, tiny, "%default=0, base=0.5, in=1, all.cross=1, double.image=1")[1] == "0.5"


def lbw_example():
    return (ROOT / "resources" / "lbw-blocks.custom.yaml.example").read_text(encoding="utf-8")


def uncommented_lbw_example():
    return re.sub(r"^  # ", "  ", lbw_example(), flags=re.M)


def test_the_example_of_the_custom_file_changes_nothing_until_its_lines_are_used(pack, tmp_path):
    shipped = lbw_blocks(pack, tmp_path, "")
    assert lbw_blocks(pack, tmp_path, lbw_example()) == shipped
    assert lbw_blocks(pack, tmp_path, uncommented_lbw_example()) != shipped


def test_no_line_of_the_example_of_the_custom_file_is_left_out_when_it_is_used(pack, tmp_path, caplog):
    lbw_blocks(pack, tmp_path, uncommented_lbw_example())
    assert caplog.messages == []


@pytest.mark.parametrize("spec,populated", [
    ("%SD-OUTALL, MID=0.5", sd15("1", "0", {"MID1": "0.5", **OUTS})),
    ("%SD-OUTALL, base=0", sd15("0", "0", OUTS)),
    ("%base=0.5, SD-OUTALL", sd15("0.5", "0", OUTS)),
    ("%MID=0.5, SD-OUTALL", sd15("1", "0", OUTS)),
    ("%SD-AOUT, MID=0.5", sd15("4.0", "1", {"MID1": "0.5", **dict.fromkeys(SD15_IDS[11:], "4.0")})),
    ("%OUT-ALL, MID=0.5", sd15("1", "0", {"MID1": "0.5", **OUTS})),
    ("ALL-BACK-HALF:%default=0, base=1, all2of2=1", sd15("1", "0", OUTS)),
])
def test_a_named_weight_line_starts_from_a_preset_and_a_preset_can_be_a_named_weight_line(pack, tiny_full, spec, populated):
    assert lbw(pack, tiny_full, spec)[1] == populated


@pytest.mark.parametrize("name,sd15_on,flux_on", [
    ("ALL-FRONT-HALF", SD15_IDS[:7], range(6)),
    ("ALL-BACK-HALF", SD15_IDS[7:], range(6, 12)),
    ("ALL-1of3", SD15_IDS[:6], range(4)),
    ("ALL-2of3", ["MID1"], range(4, 8)),
    ("ALL-3of3", SD15_IDS[7:], range(8, 12)),
    ("IN-ALL", SD15_IDS[:6], []),
    ("MID-ALL", ["MID1"], []),
    ("OUT-ALL", SD15_IDS[7:], []),
    ("DOUBLE-ALL", [], range(4)),
    ("SINGLE-ALL", [], range(4, 12)),
])
def test_the_presets_of_named_weights_say_the_same_on_every_model(pack, tiny_full, tiny_flux, name, sd15_on, flux_on):
    assert lbw(pack, tiny_full, name)[1] == sd15("1", "0", dict.fromkeys(sd15_on, "1"))
    assert lbw(pack, tiny_flux, name)[1] == ",".join(["1"] + ["1" if n in flux_on else "0" for n in range(12)])


def test_a_preset_that_leads_back_to_itself_is_named(pack, tiny_full, monkeypatch):
    nodes = pack.lora_block_weight
    shipped = nodes.load_preset_dict()
    monkeypatch.setattr(nodes, "load_preset_dict", lambda: {**shipped, "LOOP-A": "%default=0, LOOP-B, out=1", "LOOP-B": "%LOOP-A, MID=1", "BAD": "1,0,x"})
    assert marks(pack, tiny_full, "LOOP-A") == [{"node_id": "7", "text": "the preset LOOP-B leads back to itself"}]
    assert "LOOP-B uses LOOP-A, LOOP-A uses LOOP-B." in whys(pack, tiny_full, "LOOP-A")["the preset LOOP-B leads back to itself"]
    assert lbw(pack, tiny_full, "%LOOP-B")[1] == sd15("0", "0", {"MID1": "1", **OUTS})
    assert whys(pack, tiny_full, "%BAD, out=1")["not read: BAD"].startswith("BAD: the preset is not a block vector: 1,0,x")


@pytest.mark.parametrize("vector", [",".join(["1", "0 1 0.5"] + ["1"] * 15), "%IN1=[0 1 0.5]"])
def test_the_values_of_sub_blocks_reach_the_same_weights_in_whatever_order_comfyui_loads_the_patches(pack, tiny_sub, monkeypatch, vector):
    import comfy.lora
    load_lora = comfy.lora.load_lora
    for order in (lambda patches: patches, lambda patches: dict(reversed(patches.items()))):
        monkeypatch.setattr(comfy.lora, "load_lora", lambda lora, key_map: order(load_lora(lora, key_map)))
        got, populated = lbw(pack, tiny_sub, vector)
        assert (populated.split(",")[1], shares(got, tiny_sub, IN1_SUB_BLOCKS)) == ("0 1 0.5", [0, 1, 0.5])


def test_the_lora_keys_of_one_model_do_not_reach_the_next_model(pack, tiny, tmp_path, monkeypatch):
    other = tiny_models(SD15_BLOCKS_IN_VECTOR_ORDER[:5] + [OUTSIDE])
    nodes = pack.lora_block_weight
    lora_name = saved_lora(pack, tiny.lora, tmp_path, monkeypatch)
    for target in (tiny, other):
        made, populated = nodes.MakeLBW().doit(target.model, target.clip, lora_name, False, 0, 4.0, 1.0, "Preset", ONES)
        own = set(target.model.model.state_dict()) | set(target.clip.cond_stage_model.state_dict())
        assert {key[0] if isinstance(key, tuple) else key for key in made["blocks"]} <= own
    assert populated == "1,1,1,1,1,1"


def test_the_xy_input_runs_a_preset_of_named_weights(pack, tiny_full, tmp_path, monkeypatch):
    nodes = pack.lora_block_weight
    lora_name = saved_lora(pack, tiny_full.lora, tmp_path, monkeypatch)
    (_, (x,)), (_, y) = nodes.XYInput_LoraBlockWeight().doit(lora_name, 0.8, 0.5, False, 0, 4.0, 1.0, "Preset", "ALL-BACK-HALF:%default=0, base=1, all2of2=1/ALL-FRONT-HALF",
                                                             "viridis", 0.8, 1.5, "Diff")
    y[1].set_x_capsule(x)
    for capsule, preset in ((x, "ALL-BACK-HALF"), (y[1], "ALL-FRONT-HALF")):
        assert_same_weights(weights(*capsule.patch_model(tiny_full.model, tiny_full.clip)), lbw(pack, tiny_full, preset)[0])
    assert x.getLabel() == "ALL-BACK-HALF"
