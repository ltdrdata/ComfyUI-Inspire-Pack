import copy

import pytest

MAX_SEED = 2**32 - 1
GS = "GlobalSeed //Inspire"


def submit(pack, prompt, workflow=None):
    data = {"prompt": copy.deepcopy(prompt)}
    if workflow is not None:
        data["extra_data"] = {"extra_pnginfo": {"workflow": copy.deepcopy(workflow)}}
    return pack.server.PromptServer.trigger_on_prompt(pack.prompt_server, data)


def workflow_node(data, node_id):
    return next(node for node in data["extra_data"]["extra_pnginfo"]["workflow"]["nodes"] if node["id"] == node_id)


def saved(data, node_id):
    return workflow_node(data, node_id)["widgets_values"]


def events(pack, name):
    return [data for event, data in pack.prompt_server.sent if event == name]


def seeded(value, mode, action, last_seed="7"):
    prompt = {
        "1": {"class_type": GS, "inputs": {"value": value, "mode": mode, "action": action, "last_seed": last_seed}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 11, "sampler_name": "euler", "scheduler": "normal"}},
        "4": {"class_type": "RandomNoise", "inputs": {"noise_seed": 12}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 13, "sampler_name": "euler", "scheduler": "normal"}},
        "6": {"class_type": "KSampler", "inputs": {"seed": ["9", 0], "sampler_name": "euler", "scheduler": "normal"}},
        "9": {"class_type": "PrimitiveInt", "inputs": {"value": 99}},
    }
    workflow = {
        "nodes": [{"id": 1, "type": GS, "widgets_values": [value, mode, action, last_seed]},
                  {"id": 3, "type": "KSampler", "widgets_values": [11, "fixed", 20, 8, "euler", "normal", 1]},
                  {"id": 4, "type": "RandomNoise", "widgets_values": [12, "fixed"]},
                  {"id": 5, "type": "KSampler", "widgets_values": [13, "fixed", 20, 8, "euler", "normal", 1]},
                  {"id": 6, "type": "KSampler", "widgets_values": [20, 8, "euler", "normal", 1]},
                  {"id": 9, "type": "PrimitiveInt", "widgets_values": [99, "fixed"]}],
        "widget_idx_map": {"3": {"seed": 0, "sampler_name": 4, "scheduler": 5}, "4": {"noise_seed": 0},
                           "5": {"seed": 0, "sampler_name": 4, "scheduler": 5}, "6": {"sampler_name": 2, "scheduler": 3}},
    }
    return prompt, workflow


def seeds(data):
    prompt = data["prompt"]
    return [prompt["3"]["inputs"]["seed"], prompt["4"]["inputs"]["noise_seed"], prompt["5"]["inputs"]["seed"]]


@pytest.mark.parametrize("mode,action,used,shown", [
    (True, "fixed", 100, 100),
    (False, "fixed", 100, 100),
    (True, "increment", 101, 101),
    (False, "increment", 100, 101),
    (True, "decrement", 99, 99),
    (False, "decrement", 100, 99),
])
def test_global_seed_gives_every_seed_widget_one_value(pack, mode, action, used, shown):
    prompt, workflow = seeded(100, mode, action)
    data = submit(pack, prompt, workflow)
    assert seeds(data) == [used] * 3
    assert data["prompt"]["6"]["inputs"]["seed"] == ["9", 0]
    assert data["prompt"]["1"]["inputs"]["value"] == shown
    assert events(pack, "inspire-global-seed") == [{"value": shown, "seed_map": {"3": used, "4": used, "5": used}}]
    assert [saved(data, 3)[0], saved(data, 4)[0], saved(data, 5)[0]] == [used] * 3
    assert saved(data, 6) == workflow["nodes"][4]["widgets_values"]


@pytest.mark.parametrize("mode,action,used,shown", [
    (True, "increment for each node", [101, 102, 103], 101),
    (False, "increment for each node", [100, 101, 102], 101),
    (True, "decrement for each node", [99, 98, 97], 99),
    (False, "decrement for each node", [100, 99, 98], 99),
])
def test_global_seed_for_each_node_counts_on_in_the_order_of_the_prompt(pack, mode, action, used, shown):
    prompt, workflow = seeded(100, mode, action)
    data = submit(pack, prompt, workflow)
    assert seeds(data) == used
    assert data["prompt"]["1"]["inputs"]["value"] == shown
    assert events(pack, "inspire-global-seed")[0]["seed_map"] == dict(zip(["3", "4", "5"], used))


@pytest.mark.parametrize("value,action,used", [
    (MAX_SEED, "increment", [0, 0, 0]),
    (0, "decrement", [MAX_SEED] * 3),
    (MAX_SEED - 1, "increment for each node", [MAX_SEED, 0, 1]),
    (0, "decrement for each node", [MAX_SEED, MAX_SEED - 1, MAX_SEED - 2]),
    (1, "decrement for each node", [0, MAX_SEED, MAX_SEED - 1]),
])
def test_global_seed_wraps_around_at_the_ends_of_its_range(pack, value, action, used):
    data = submit(pack, *seeded(value, True, action))
    assert seeds(data) == used


@pytest.mark.parametrize("action,used", [
    ("increment", [5000000001] * 3),
    ("increment for each node", [5000000001, 5000000002, 5000000003]),
    ("decrement", [4999999999] * 3),
])
def test_global_seed_counts_on_from_a_value_above_the_range_that_it_goes_round_in(pack, action, used):
    data = submit(pack, *seeded(5000000000, True, action))
    assert seeds(data) == used
    assert data["prompt"]["1"]["inputs"]["value"] == used[0]


def test_global_seed_randomize_gives_one_new_value_to_all(pack):
    data = submit(pack, *seeded(100, True, "randomize"))
    used = seeds(data)
    assert len(set(used)) == 1 and 0 <= used[0] <= MAX_SEED
    assert data["prompt"]["1"]["inputs"]["value"] == used[0]
    again = submit(pack, *seeded(100, True, "randomize"))
    assert seeds(again) != used


def test_global_seed_randomize_for_each_node_gives_each_its_own_value(pack):
    data = submit(pack, *seeded(100, True, "randomize for each node"))
    used = seeds(data)
    assert len(set(used)) == 3 and all(0 <= seed <= MAX_SEED for seed in used)
    assert used[0] == data["prompt"]["1"]["inputs"]["value"]


@pytest.mark.parametrize("mode", [True, False])
def test_the_workflow_saved_with_the_picture_reproduces_the_seed(pack, mode):
    data = submit(pack, *seeded(100, mode, "increment"))
    if mode:
        assert saved(data, 1) == [101, True, "fixed", 100]
    else:
        assert saved(data, 1) == [100, False, "increment", "7"]
    assert "mode" not in workflow_node(data, 1)


@pytest.mark.parametrize("mode", [True, False])
@pytest.mark.parametrize("action", ["increment for each node", "decrement for each node", "randomize for each node"])
def test_the_workflow_saved_with_a_picture_of_a_run_for_each_node_holds_the_seeds_and_a_muted_global_seed(pack, mode, action):
    data = submit(pack, *seeded(100, mode, action))
    assert [saved(data, 3)[0], saved(data, 4)[0], saved(data, 5)[0]] == seeds(data)
    assert workflow_node(data, 1)["mode"] == 2
    assert saved(data, 1) == [100, mode, action, "7"]


def test_a_seed_that_comes_from_a_link_stays_out_of_the_saved_workflow_and_of_the_page(pack):
    prompt, workflow = seeded(100, True, "increment")
    linked = next(node for node in workflow["nodes"] if node["id"] == 6)
    linked["widgets_values"] = [20, "fixed", 20, 8, "euler", "normal", 1]
    workflow["widget_idx_map"]["6"]["seed"] = 0
    data = submit(pack, prompt, workflow)
    assert data["prompt"]["6"]["inputs"]["seed"] == ["9", 0]
    assert saved(data, 6) == [20, "fixed", 20, 8, "euler", "normal", 1]
    assert events(pack, "inspire-global-seed")[0]["seed_map"] == {"3": 101, "4": 101, "5": 101}


INNER = "5c8a2323-3962-42a4-be50-8ac3215cf956"
OUTER = "7b7e3e39-abbc-4a59-809b-6e60f27b8d4a"


def subgraphed(hosts):
    """Subgraph nodes `hosts` of one subgraph that holds Seed Logger 4 and KSampler 5, as frontend 1.59 saves them: the seed
    of the KSampler is promoted to the widget seed_1 of each subgraph node, the seed of the Seed Logger is not."""
    prompt = {"1": {"class_type": GS, "inputs": {"value": 100, "mode": True, "action": "increment for each node", "last_seed": "7"}}}
    workflow = {
        "nodes": [{"id": 1, "type": GS, "widgets_values": [100, True, "increment for each node", "7"]}],
        "definitions": {"subgraphs": [{"id": INNER, "nodes": [{"id": 4, "type": "SeedLogger //Inspire", "widgets_values": [2, "fixed", "", 3]},
                                                              {"id": 5, "type": "KSampler", "widgets_values": [3, "fixed", 20, 8, "euler", "normal", 1]}]}]},
        "widget_idx_map": {},
    }
    for host in hosts:
        prompt[f"{host}:4"] = {"class_type": "SeedLogger //Inspire", "inputs": {"seed": 2, "seeds": "", "limit": 3}}
        prompt[f"{host}:5"] = {"class_type": "KSampler", "inputs": {"seed": 3, "sampler_name": "euler", "scheduler": "normal"}}
        workflow["nodes"].append({"id": host, "type": INNER, "widgets_values": [3]})
        workflow["widget_idx_map"][f"{host}:4"] = {"seed": 0}
        workflow["widget_idx_map"][f"{host}:5"] = {"seed": 0, "sampler_name": 4, "scheduler": 5, "promoted_seed": [[str(host), 0, "seed"]]}
    return prompt, workflow


def definition(data, subgraph_id):
    (found,) = [d for d in data["extra_data"]["extra_pnginfo"]["workflow"]["definitions"]["subgraphs"] if d["id"] == subgraph_id]
    return {node["id"]: node["widgets_values"] for node in found["nodes"]}


def test_the_workflow_saved_with_the_picture_holds_a_promoted_seed_on_its_subgraph_node(pack):
    data = submit(pack, *subgraphed([8]))
    used = {key: data["prompt"][key]["inputs"]["seed"] for key in ("8:4", "8:5")}
    assert used == {"8:4": 101, "8:5": 102}
    assert saved(data, 8) == [102]
    assert definition(data, INNER) == {4: [101, "fixed", "", 3], 5: [102, "fixed", 20, 8, "euler", "normal", 1]}
    assert events(pack, "inspire-global-seed")[0]["seed_map"] == used


def with_values_by_name(prompt, workflow):
    names = {GS: ["value", "mode", "action", "last_seed"], "RandomNoise": ["noise_seed", "control_after_generate"],
             "KSampler": ["seed", "control_after_generate", "steps", "cfg", "sampler_name", "scheduler", "denoise"], INNER: ["seed"]}
    definitions = [node for subgraph in workflow.get("definitions", {}).get("subgraphs", []) for node in subgraph["nodes"]]
    for node in workflow["nodes"] + definitions:
        if len(names.get(node["type"], [])) == len(node["widgets_values"]):
            node["widgets_values_named"] = dict(zip(names[node["type"]], node["widgets_values"]))
    return prompt, workflow


def values_by_name(data, node_id):
    return workflow_node(data, node_id)["widgets_values_named"]


def test_the_workflow_saved_with_the_picture_holds_the_values_of_the_run_by_name_too(pack):
    data = submit(pack, *with_values_by_name(*seeded(100, True, "increment")))
    assert values_by_name(data, 1) == {"value": 101, "mode": True, "action": "fixed", "last_seed": 100}
    assert (values_by_name(data, 3)["seed"], values_by_name(data, 4)["noise_seed"], values_by_name(data, 5)["seed"]) == (101, 101, 101)

    data = submit(pack, *with_values_by_name(*subgraphed([8])))
    assert values_by_name(data, 8) == {"seed": 102}
    (inner,) = data["extra_data"]["extra_pnginfo"]["workflow"]["definitions"]["subgraphs"]
    assert [node["widgets_values_named"]["seed"] for node in inner["nodes"] if node["type"] == "KSampler"] == [102]


def test_a_page_loaded_before_the_server_was_updated_still_gets_its_promoted_seed_saved_by_position(pack):
    prompt, workflow = with_values_by_name(*subgraphed([8]))
    workflow["widget_idx_map"]["8:5"]["promoted_seed"] = [["8", 0]]
    data = submit(pack, prompt, workflow)
    assert saved(data, 8) == [102]
    assert values_by_name(data, 8) == {"seed": 3}
    assert events(pack, "inspire-global-seed")[0]["seed_map"] == {"8:4": 101, "8:5": 102}


def test_the_workflow_saved_with_the_picture_holds_the_sampler_of_global_sampler_by_name_too(pack):
    prompt, workflow = with_values_by_name(*seeded(100, True, "fixed"))
    prompt["2"] = {"class_type": "GlobalSampler //Inspire", "inputs": {"sampler_name": "dpmpp_2m", "scheduler": "karras"}}
    data = submit(pack, prompt, workflow)
    assert (values_by_name(data, 3)["sampler_name"], values_by_name(data, 3)["scheduler"]) == ("dpmpp_2m", "karras")


def test_two_subgraph_nodes_of_one_subgraph_each_save_their_own_seed(pack):
    data = submit(pack, *subgraphed([8, 9]))
    assert data["prompt"]["8:5"]["inputs"]["seed"] != data["prompt"]["9:5"]["inputs"]["seed"]
    assert saved(data, 8) == [data["prompt"]["8:5"]["inputs"]["seed"]]
    assert saved(data, 9) == [data["prompt"]["9:5"]["inputs"]["seed"]]


def test_a_seed_promoted_through_a_subgraph_inside_a_subgraph_is_saved_on_both_subgraph_nodes(pack):
    prompt, workflow = subgraphed([8])
    # Subgraph node 9 holds subgraph node 8: the seed of the Seed Logger is promoted to seed of 8 and on to seed of 9.
    prompt = {key.replace("8:", "9:8:"): node for key, node in prompt.items()}
    host = workflow["nodes"].pop()
    host["widgets_values"] = [2, 3]
    workflow["nodes"].append({"id": 9, "type": OUTER, "widgets_values": [5555]})
    workflow["definitions"]["subgraphs"].append({"id": OUTER, "nodes": [host]})
    workflow["widget_idx_map"] = {"9:8:4": {"seed": 0, "promoted_seed": [["9:8", 0, "seed"], ["9", 0, "seed"]]},
                                  "9:8:5": {"seed": 0, "sampler_name": 4, "scheduler": 5, "promoted_seed": [["9:8", 1, "seed_1"]]}}
    data = submit(pack, prompt, workflow)
    assert (data["prompt"]["9:8:4"]["inputs"]["seed"], data["prompt"]["9:8:5"]["inputs"]["seed"]) == (101, 102)
    assert saved(data, 9) == [101]
    assert definition(data, OUTER) == {8: [101, 102]}


def test_global_seed_value_replaces_its_placeholder_in_text(pack):
    prompt, workflow = seeded(100, True, "increment")
    prompt["7"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "seed_$GlobalSeed.value$_x"}}
    data = submit(pack, prompt, workflow)
    assert data["prompt"]["7"]["inputs"]["filename_prefix"] == "seed_101_x"


def test_seeds_are_left_alone_without_a_global_seed(pack):
    prompt, workflow = seeded(100, True, "increment")
    del prompt["1"]
    data = submit(pack, prompt, workflow)
    assert seeds(data) == [11, 12, 13]
    assert events(pack, "inspire-global-seed") == []


def test_a_prompt_without_the_workflow_of_the_page_is_passed_on_unchanged(pack):
    prompt, _ = seeded(100, True, "increment")
    prompt["8"] = {"class_type": "GlobalSampler //Inspire", "inputs": {"sampler_name": "dpmpp_2m", "scheduler": "karras"}}
    data = submit(pack, prompt)
    assert data["prompt"] == prompt
    assert pack.prompt_server.sent == []


def sampled(sampler="dpmpp_2m", scheduler="karras"):
    prompt = {
        "2": {"class_type": "GlobalSampler //Inspire", "inputs": {"sampler_name": sampler, "scheduler": scheduler}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 1, "sampler_name": "euler", "scheduler": "normal"}},
        "4": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 1, "sampler_name": "euler", "scheduler": ["9", 0]}},
    }
    workflow = {
        "nodes": [{"id": 2, "type": "GlobalSampler //Inspire", "widgets_values": [sampler, scheduler]},
                  {"id": 3, "type": "KSampler", "widgets_values": [1, "fixed", 20, 8, "euler", "normal", 1]},
                  {"id": 4, "type": "KSamplerSelect", "widgets_values": ["euler"]},
                  {"id": 5, "type": "KSampler", "widgets_values": [1, "fixed", 20, 8, "euler", 1]},
                  {"id": 8, "widgets_values": []}],
        "widget_idx_map": {"3": {"seed": 0, "sampler_name": 4, "scheduler": 5}, "4": {"sampler_name": 0},
                           "5": {"seed": 0, "sampler_name": 4}},
    }
    return prompt, workflow


def test_global_sampler_sets_the_nodes_that_have_both_widgets(pack):
    data = submit(pack, *sampled())
    prompt = data["prompt"]
    assert (prompt["3"]["inputs"]["sampler_name"], prompt["3"]["inputs"]["scheduler"]) == ("dpmpp_2m", "karras")
    assert saved(data, 3)[4:6] == ["dpmpp_2m", "karras"]
    assert prompt["4"]["inputs"]["sampler_name"] == "euler"
    feedback = [(data["node_id"], data["widget_name"], data["data"]) for data in events(pack, "inspire-node-feedback")]
    assert ("3", "sampler_name", "dpmpp_2m") in feedback and ("3", "scheduler", "karras") in feedback
    assert not [item for item in feedback if item[0] == "4"]


def test_global_sampler_leaves_a_linked_scheduler_linked(pack):
    data = submit(pack, *sampled())
    assert data["prompt"]["5"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert data["prompt"]["5"]["inputs"]["scheduler"] == ["9", 0]
    assert saved(data, 5) == [1, "fixed", 20, 8, "dpmpp_2m", 1]


def test_global_sampler_leaves_a_scheduler_that_the_node_does_not_offer(pack, comfyui):
    prompt, workflow = sampled(scheduler="AYS SD1")
    prompt["6"] = {"class_type": "KSampler //Inspire", "inputs": {"seed": 1, "sampler_name": "euler", "scheduler": "normal"}}
    workflow["nodes"].append({"id": 6, "type": "KSampler //Inspire", "widgets_values": [1, "fixed", 20, 8, "euler", "normal", 1]})
    workflow["widget_idx_map"]["6"] = {"seed": 0, "sampler_name": 4, "scheduler": 5}
    data = submit(pack, prompt, workflow)
    assert (data["prompt"]["3"]["inputs"]["sampler_name"], data["prompt"]["3"]["inputs"]["scheduler"]) == ("dpmpp_2m", "normal")
    assert saved(data, 3)[4:6] == ["dpmpp_2m", "normal"]
    assert (data["prompt"]["6"]["inputs"]["sampler_name"], data["prompt"]["6"]["inputs"]["scheduler"]) == ("dpmpp_2m", "AYS SD1")
    feedback = [(item["node_id"], item["widget_name"]) for item in events(pack, "inspire-node-feedback")]
    assert ("3", "scheduler") not in feedback and ("6", "scheduler") in feedback


def test_global_sampler_sets_the_scheduler_of_a_node_that_lists_its_options_as_a_v3_node_does(pack, monkeypatch):
    import nodes

    class Sampler:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"sampler_name": ("COMBO", {"options": ["euler", "dpmpp_2m"]}),
                                 "scheduler": ("COMBO", {"options": ["normal", "karras"], "multiselect": False})}}

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SamplerOfTheTest", Sampler)
    for scheduler, expected in (("karras", "karras"), ("AYS SD1", "normal")):
        prompt, workflow = sampled(scheduler=scheduler)
        prompt["6"] = {"class_type": "SamplerOfTheTest", "inputs": {"sampler_name": "euler", "scheduler": "normal"}}
        workflow["nodes"].append({"id": 6, "type": "SamplerOfTheTest", "widgets_values": ["euler", "normal"]})
        workflow["widget_idx_map"]["6"] = {"sampler_name": 0, "scheduler": 1}
        data = submit(pack, prompt, workflow)
        assert saved(data, 6) == ["dpmpp_2m", expected]
        assert data["prompt"]["6"]["inputs"]["scheduler"] == expected


def test_a_muted_global_sampler_changes_nothing(pack):
    prompt, workflow = sampled()
    del prompt["2"]
    data = submit(pack, prompt, workflow)
    assert data["prompt"] == prompt
    assert saved(data, 3) == workflow["nodes"][1]["widgets_values"]


def test_global_seed_and_sampler_together_in_a_workflow_with_a_node_without_type(pack):
    prompt, workflow = seeded(100, True, "fixed")
    prompt["2"] = {"class_type": "GlobalSampler //Inspire", "inputs": {"sampler_name": "dpmpp_2m", "scheduler": "karras"}}
    workflow["nodes"] += [{"id": 2, "type": "GlobalSampler //Inspire", "widgets_values": ["dpmpp_2m", "karras"]},
                          {"id": 30, "widgets_values": []}]
    data = submit(pack, prompt, workflow)
    assert seeds(data) == [100] * 3
    assert data["prompt"]["3"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert data["prompt"]["6"]["inputs"]["scheduler"] == "karras"


def test_load_image_inspire_is_validated_by_its_data_not_by_the_files_of_the_input_folder(pack, comfyui):
    prompt = {
        "1": {"class_type": "LoadImage //Inspire", "inputs": {"image": "unit-not-in-this-input-folder.png", "image_data": "data:image/png;base64,AA=="}},
        "2": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit", "tag": "image", "data": ["1", 0]}},
    }
    assert not comfyui.validate(prompt)
    data = submit(pack, prompt)
    assert data["prompt"]["1"]["inputs"]["image"] == "#DATA"
    assert comfyui.validate(data["prompt"])


def test_prompt_builder_is_validated_whatever_category_the_workflow_holds(pack, comfyui):
    prompt = {
        "1": {"class_type": "PromptBuilder //Inspire", "inputs": {"category": "unit category of another machine", "preset": "#PRESET", "text": "a fox"}},
        "2": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit", "tag": "text", "data": ["1", 0]}},
    }
    assert not comfyui.validate(prompt)
    data = submit(pack, prompt)
    assert data["prompt"]["1"]["inputs"]["category"] == "#PLACEHOLDER"
    assert comfyui.validate(data["prompt"])
    comfyui.execute(data["prompt"], ["2"])
    assert pack.backend_support.cache["unit"] == ("text", (False, "a fox"))


def test_list_counter_starts_again_when_a_prompt_runs_not_when_one_is_queued(pack):
    from comfy_execution.utils import CurrentNodeContext
    counter = pack.prompt_support.ListCounter()
    queued = {"4": {"class_type": "ListCounter //Inspire", "inputs": {"signal": ["1", 0], "base_value": 10}}}

    def counts(prompt_id, times):
        with CurrentNodeContext(prompt_id, "4", 0):
            return [counter.doit("x", 10, "4")[0] for _ in range(times)]

    submit(pack, queued)
    submit(pack, queued)
    assert counts("first", 2) == [10, 11]
    submit(pack, queued)
    assert counts("first", 1) == [12]
    assert counts("second", 3) == [10, 11, 12]


def test_random_generator_for_list_draws_the_same_values_in_the_next_prompt_also_when_both_were_queued_at_once(pack):
    from comfy_execution.utils import CurrentNodeContext
    generator = pack.prompt_support.RandomGeneratorForList()
    queued = {"4": {"class_type": "RandomGeneratorForList //Inspire", "inputs": {"signal": ["1", 0], "seed": 7}}}

    def values(prompt_id):
        with CurrentNodeContext(prompt_id, "4", 0):
            return [generator.doit("x", 7, "4")[1] for _ in range(3)]

    submit(pack, queued)
    submit(pack, queued)
    assert values("first") == values("second")
