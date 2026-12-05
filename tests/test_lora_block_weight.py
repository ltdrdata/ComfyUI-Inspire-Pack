import json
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


def tiny_models(unet_weights):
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
    for key, name in [(key, "lora_unet_" + key.replace(".", "_")) for key in unet_weights] + [(TEXT, "lora_te_text_model_encoder_layers_0_mlp_fc1")]:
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


@pytest.mark.parametrize("vector,populated", [
    ("SD-INS", "1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0"),
    ("SD-OUTS:1,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1", "1,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1"),
    ("%default=0,in=1", "0,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0"),
    ("%mid=0", "1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1"),
    ("%base=0", "0," + ",".join(["1"] * 16)),
])
def test_presets_and_block_specs_give_a_vector(pack, tiny, vector, populated):
    assert lbw(pack, tiny, vector)[1] == populated


@pytest.mark.parametrize("vector", ["1,0,x,1,1,1,1,1,1,1,1,1,1,1,1,1,1", "1,0,1", "NO-SUCH-PRESET"])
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
    vector = ",".join([base] + ["1"] * 11)
    nodes = pack.lora_block_weight
    lora_name = saved_lora(pack, tiny_sd3.lora, tmp_path, monkeypatch)
    loaded, populated = lbw(pack, tiny_sd3, vector)
    lbw_model, _ = nodes.MakeLBW().doit(tiny_sd3.model, tiny_sd3.clip, lora_name, False, 0, 4.0, 1.0, "Preset", vector)
    applied = weights(*nodes.ApplyLBW.doit(tiny_sd3.model, tiny_sd3.clip, 0.8, 0.5, lbw_model))
    assert populated == base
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


def test_a_stack_of_three_patches_in_the_order_they_were_stacked(pack, tiny, two_lbw_models, lora_file):
    nodes = pack.lora_block_weight
    first, second = two_lbw_models
    third = make_lbw(pack, tiny, lora_file, ONES)
    three = make_on(pack, tiny, lora_file, ONES, stack(pack, second, 0.3, 0.7, prev_lbw_model=first)[0])
    model, _ = nodes.ApplyLBW.doit(tiny.model, tiny.clip, 1.0, 1.0, three)
    key = "diffusion_model." + SD15_BLOCKS_IN_VECTOR_ORDER[2] + ".weight"
    assert [entry[1] for entry in model.patches[key]] == [first["blocks"][key][0], second["blocks"][key][0], three["layers"][2]["blocks"][key][0]]
    assert [entry[0] for entry in model.patches[key]] == [first["blocks"][key][1], 0.3 * second["blocks"][key][1], third["blocks"][key][1]]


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
