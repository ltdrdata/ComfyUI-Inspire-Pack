import pytest

from test_prompt_handlers import events, saved, submit, values_by_name

TEXT = "a {red|blue|green|white} fox"
LORA = "Select the LoRA to add to the text"
WILDCARD = "Select the Wildcard to add to the text"
WIDGETS_BEFORE_WILDCARD_TEXT = {
    "WildcardEncode //Inspire": {"token_normalization": "none", "weight_interpretation": "comfy"},
    "RegionalWildcardEncode //Inspire": {},
    "RegionalWildcardEncodeColorMask //Inspire": {"mask_color": "#FF0000"},
}
each_wildcard_encode = pytest.mark.parametrize("node", WIDGETS_BEFORE_WILDCARD_TEXT)


def encode(mode, seed=3, populated="kept {x|y}", text=TEXT, node="WildcardEncode //Inspire"):
    return {"class_type": node, "inputs": {
        "model": ["1", 0], "clip": ["1", 1], **WIDGETS_BEFORE_WILDCARD_TEXT[node],
        "wildcard_text": text, "populated_text": populated, "mode": mode,
        "Select to add LoRA": LORA, "Select to add Wildcard": WILDCARD, "seed": seed}}


def pipe(mode, seed=3, negative="blurry {a|b|c|d}"):
    return {"class_type": "MakeBasicPipe //Inspire", "inputs": {
        "ckpt_name": "unit.safetensors", "ckpt_key_opt": "", "positive_wildcard_text": TEXT, "negative_wildcard_text": negative,
        "Add selection to": True, "Select to add LoRA": LORA, "Select to add Wildcard": WILDCARD, "wildcard_mode": mode,
        "positive_populated_text": "kept {x|y}", "negative_populated_text": "kept", "token_normalization": "none",
        "weight_interpretation": "comfy", "stop_at_clip_layer": -2, "seed": seed}}


def widget_values(node, populated="kept {x|y}", mode="populate"):
    return [*WIDGETS_BEFORE_WILDCARD_TEXT[node].values(), TEXT, populated, mode, LORA, WILDCARD, 3, "fixed"]


def page_workflow(node):
    return {"nodes": [{"id": 9, "type": node, "widgets_values": widget_values(node)}]}


def pipe_workflow():
    return {"nodes": [{"id": 9, "type": "MakeBasicPipe //Inspire",
                       "widgets_values": ["unit.safetensors", "", TEXT, "blurry {a|b|c|d}", True, LORA, WILDCARD,
                                          "populate", "kept {x|y}", "kept", "none", "comfy", -2, 3, "fixed"]}]}


def feedback(pack):
    return [(data["node_id"], data["widget_name"], data["data"]) for data in events(pack, "inspire-node-feedback")]


@each_wildcard_encode
def test_wildcard_encode_populates_its_text_with_its_seed(pack, wildcards, node):
    assert wildcards.process(text=TEXT, seed=3) != wildcards.process(text=TEXT, seed=5)  # else a seed that is ignored would pass
    for seed in (3, 5):
        pack.prompt_server.sent.clear()
        data = submit(pack, {"9": encode("populate", seed, node=node)}, page_workflow(node))
        populated = wildcards.process(text=TEXT, seed=seed)
        assert data["prompt"]["9"]["inputs"]["populated_text"] == populated
        assert data["prompt"]["9"]["inputs"]["mode"] == "reproduce"
        assert feedback(pack) == [("9", "populated_text", populated), ("9", "mode", "populate")]
        assert saved(data, 9) == widget_values(node, populated, "reproduce")


@each_wildcard_encode
def test_the_workflow_saved_with_the_picture_holds_the_populated_text_and_the_mode_by_name_too(pack, wildcards, node):
    workflow = page_workflow(node)
    names = [*WIDGETS_BEFORE_WILDCARD_TEXT[node], "wildcard_text", "populated_text", "mode", "Select to add LoRA", "Select to add Wildcard", "seed"]
    workflow["nodes"][0]["widgets_values_named"] = dict(zip(names, widget_values(node)))
    data = submit(pack, {"9": encode("populate", node=node)}, workflow)
    assert values_by_name(data, 9) == dict(zip(names, widget_values(node, wildcards.process(text=TEXT, seed=3), "reproduce")))


def test_the_workflow_saved_with_the_picture_holds_the_populated_texts_and_the_mode_of_make_basic_pipe_by_name_too(pack, wildcards):
    workflow, widgets = pipe_workflow(), pipe("populate")["inputs"]
    workflow["nodes"][0]["widgets_values_named"] = widgets
    data = submit(pack, {"9": pipe("populate")}, workflow)
    assert values_by_name(data, 9) == {**widgets, "wildcard_mode": "reproduce", "positive_populated_text": wildcards.process(text=TEXT, seed=3),
                                       "negative_populated_text": wildcards.process(text="blurry {a|b|c|d}", seed=3)}


def test_a_linked_populated_text_of_make_basic_pipe_keeps_its_widget_value_in_the_workflow_saved_with_the_picture(pack, wildcards):
    workflow, node = pipe_workflow(), pipe("populate")
    workflow["nodes"][0]["widgets_values_named"] = pipe("populate")["inputs"]
    node["inputs"]["negative_populated_text"] = ["4", 0]
    data = submit(pack, {"9": node}, workflow)
    populated = {"wildcard_mode": "reproduce", "positive_populated_text": wildcards.process(text=TEXT, seed=3), "negative_populated_text": "kept"}
    assert saved(data, 9)[7:10] == list(populated.values())
    assert values_by_name(data, 9) == {**pipe("populate")["inputs"], **populated}


def test_wildcard_encode_saved_with_the_old_boolean_mode_populates(pack, wildcards):
    data = submit(pack, {"9": encode(True)})
    assert data["prompt"]["9"]["inputs"]["populated_text"] == wildcards.process(text=TEXT, seed=3)


@each_wildcard_encode
def test_wildcard_encode_takes_the_seed_of_a_linked_rgthree_seed_node(pack, wildcards, node):
    prompt = {"4": {"class_type": "Seed (rgthree)", "inputs": {"seed": 5}}, "9": encode("populate", ["4", 0], node=node)}
    data = submit(pack, prompt)
    assert data["prompt"]["9"]["inputs"]["populated_text"] == wildcards.process(text=TEXT, seed=5)


@each_wildcard_encode
def test_wildcard_encode_with_a_linked_text_that_is_not_known_yet_populates_during_the_run(pack, wildcards, node):
    data = submit(pack, {"4": {"class_type": "StringConcatenate", "inputs": {}}, "9": encode("populate", text=["4", 0], node=node)}, page_workflow(node))
    assert (data["prompt"]["9"]["inputs"]["populated_text"], data["prompt"]["9"]["inputs"]["mode"]) == (["4", 0], "populate")
    assert feedback(pack) == []
    assert saved(data, 9) == widget_values(node)


@each_wildcard_encode
def test_wildcard_encode_in_fixed_mode_keeps_its_populated_text(pack, wildcards, node):
    data = submit(pack, {"9": encode("fixed", node=node)}, page_workflow(node))
    assert data["prompt"]["9"]["inputs"] == encode("fixed", node=node)["inputs"]
    assert feedback(pack) == []
    assert saved(data, 9) == widget_values(node)


@each_wildcard_encode
def test_wildcard_encode_in_reproduce_mode_runs_once_with_its_text_and_turns_the_page_back_to_populate(pack, wildcards, node):
    data = submit(pack, {"9": encode("reproduce", node=node)})
    assert data["prompt"]["9"]["inputs"]["populated_text"] == "kept {x|y}"
    assert feedback(pack) == [("9", "mode", "populate")]


def test_make_basic_pipe_populates_both_texts_with_its_seed(pack, wildcards):
    data = submit(pack, {"9": pipe("populate", 5)}, pipe_workflow())
    inputs = data["prompt"]["9"]["inputs"]
    positive, negative = wildcards.process(text=TEXT, seed=5), wildcards.process(text="blurry {a|b|c|d}", seed=5)
    assert (inputs["positive_populated_text"], inputs["negative_populated_text"]) == (positive, negative)
    assert inputs["wildcard_mode"] == "reproduce"
    assert feedback(pack) == [("9", "positive_populated_text", positive), ("9", "negative_populated_text", negative),
                              ("9", "wildcard_mode", "populate")]
    widgets = pipe_workflow()["nodes"][0]["widgets_values"]
    assert saved(data, 9)[7:10] == ["reproduce", positive, negative]
    assert saved(data, 9)[:7] + saved(data, 9)[10:] == widgets[:7] + widgets[10:]


def test_make_basic_pipe_in_fixed_mode_keeps_its_populated_texts(pack, wildcards):
    data = submit(pack, {"9": pipe("fixed")})
    assert data["prompt"]["9"]["inputs"] == pipe("fixed")["inputs"]
    assert feedback(pack) == []


def test_the_mode_feedback_carries_its_value_under_the_key_the_page_reads(pack, wildcards):
    submit(pack, {"9": encode("reproduce"), "10": pipe("reproduce")})
    assert events(pack, "inspire-node-feedback") == [
        {"node_id": "9", "widget_name": "mode", "type": "text", "data": "populate"},
        {"node_id": "10", "widget_name": "wildcard_mode", "type": "text", "data": "populate"}]


def test_without_advanced_clip_text_encode_the_wildcard_nodes_ask_to_install_it_and_name_themselves(pack, monkeypatch):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "BNK_CLIPTextEncodeAdvanced", raising=False)
    asked = []
    monkeypatch.setattr(pack.utils, "try_install_custom_node", lambda url, msg: asked.append((url, msg)))
    with pytest.raises(Exception, match="Make Basic Pipe"):
        pack.prompt_support.BNK_EncoderWrapper("none", "comfy").encode("clip", "a fox")
    assert asked == [("https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb",
                      "To use 'Wildcard Encode (Inspire)' or 'Make Basic Pipe (Inspire)', 'ComfyUI_ADV_CLIP_emb' extension is required.")]
