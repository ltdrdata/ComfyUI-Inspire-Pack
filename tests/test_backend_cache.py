import os
from types import SimpleNamespace
from uuid import uuid4

import pytest


def test_a_tag_keeps_as_many_entries_as_its_setting_and_drops_the_least_recently_used(pack):
    cache = pack.utils.TaggedCache({"ckpt": 2})
    for key in ("a", "b"):
        cache[key] = ("ckpt", key)
    assert cache["a"] == ("ckpt", "a")
    cache["c"] = ("ckpt", "c")
    assert "b" not in cache and "a" in cache and "c" in cache


@pytest.mark.parametrize("tag,size", [("unit ckpt shared", 5), ("latent", 100), ("image", 100), ("unit other", 20)])
def test_a_tag_without_a_setting_gets_the_default_size_of_its_kind(pack, tag, size):
    cache = pack.utils.TaggedCache({})
    for index in range(size + 1):
        cache[index] = (tag, index)
    assert [key for key, _ in cache.items()] == list(range(1, size + 1))


def test_a_key_stored_again_under_another_tag_moves_to_it(pack):
    cache = pack.utils.TaggedCache({})
    cache["k"] = ("first", 1)
    cache["k"] = ("second", 2)
    assert list(cache.items()) == [("k", ("second", 2))]
    del cache["k"]
    assert "k" not in cache and cache.get("k", "none") == "none"
    with pytest.raises(KeyError):
        cache["k"]


def test_cached_data_comes_back_from_retrieve(pack, run):
    nodes = pack.backend_support
    assert run(nodes.CacheBackendData, key=["unit key"], tag=["latent"], data=["L"]) == [["L"]]
    assert run(nodes.RetrieveBackendData, key=["unit key"]) == [["L"]]
    assert run(nodes.CacheBackendDataNumberKey, key=[7], tag=["image"], data=["I"]) == [["I"]]
    assert run(nodes.RetrieveBackendDataNumberKey, key=[7]) == [["I"]]
    assert run(nodes.RetrieveBackendData, key=["unit missing"]) == [[None]]


def test_a_cached_list_comes_back_as_the_same_list(pack, run):
    nodes = pack.backend_support
    assert run(nodes.CacheBackendDataList, key=["unit list"], tag=["image"], data=["a", "b", "c"]) == [["a", "b", "c"]]
    assert run(nodes.RetrieveBackendData, key=["unit list"]) == [["a", "b", "c"]]
    run(nodes.CacheBackendDataNumberKeyList, key=[3], tag=["image"], data=["x", "y"])
    assert run(nodes.RetrieveBackendDataNumberKey, key=[3]) == [["x", "y"]]


def test_the_reserved_key_is_not_stored(pack, run):
    nodes = pack.backend_support
    assert run(nodes.CacheBackendData, key=["*"], tag=["tag"], data=["data"]) == [[None]]
    assert run(nodes.CacheBackendDataList, key=["*"], tag=["tag"], data=["a", "b"]) == [[None]]
    assert list(nodes.cache.items()) == []


def test_retrieve_runs_again_when_its_key_is_stored_again(pack):
    nodes = pack.backend_support
    nodes.CacheBackendData.doit("unit key", "", 1)
    first = nodes.RetrieveBackendData.IS_CHANGED("unit key")
    assert nodes.RetrieveBackendData.IS_CHANGED("unit key") == first
    nodes.CacheBackendData.doit("unit key", "", 2)
    assert nodes.RetrieveBackendData.IS_CHANGED("unit key") != first


def test_remove_drops_one_key_and_the_reserved_key_drops_all(pack):
    nodes = pack.backend_support
    for key in ("unit a", "unit b"):
        nodes.CacheBackendData.doit(key, "", key)
    nodes.CacheBackendDataNumberKey.doit(5, "", 5)
    assert nodes.RemoveBackendData.doit("unit a", "signal") == ("signal",)
    assert "unit a" not in nodes.cache and "unit b" in nodes.cache
    assert nodes.RemoveBackendDataNumberKey.doit(5) == (None,)
    assert 5 not in nodes.cache
    nodes.RemoveBackendData.doit("*")
    assert list(nodes.cache.items()) == []


def test_the_reserved_key_drops_every_key_and_keeps_the_saved_tag_sizes(pack):
    nodes = pack.backend_support
    nodes.CacheBackendData.doit("unit model", "ckpt", "M")
    nodes.ShowCachedInfo.set_cache_settings(nodes.ShowCachedInfo.get_data().replace("ckpt: 5", "ckpt: 1"))
    nodes.RemoveBackendData.doit("*")
    assert list(nodes.cache.items()) == []
    assert "ckpt: 1\n" in nodes.ShowCachedInfo.get_data()


def test_is_cached_tells_whether_a_key_is_stored_and_runs_again_when_that_changes(pack):
    nodes = pack.backend_support
    node = nodes.IsCached()
    assert node.doit("unit key", "4") == (False,)
    unchanged = nodes.IsCached.IS_CHANGED("unit key", "4")
    assert nodes.IsCached.IS_CHANGED("unit key", "4") == unchanged
    nodes.CacheBackendData.doit("unit key", "", 1)
    assert node.doit("unit key", "4") == (True,)
    stored = nodes.IsCached.IS_CHANGED("unit key", "4")
    assert stored != unchanged and nodes.IsCached.IS_CHANGED("unit key", "4") == stored


def test_show_cached_info_writes_the_list_into_its_widget(pack):
    nodes = pack.backend_support
    nodes.CacheBackendData.doit("unit key", "latent", 1)
    assert nodes.ShowCachedInfo().doit("", "", "8") == {}
    ((event, data),) = pack.prompt_server.sent
    assert (event, data["node_id"], data["widget_name"]) == ("inspire-node-feedback", "8", "cache_info")
    assert data["data"] == nodes.ShowCachedInfo.get_data() and "unit key: latent\n" in data["data"]


def test_the_shared_checkpoint_loader_gives_the_cached_checkpoint_without_loading_it(pack):
    nodes = pack.backend_support
    nodes.update_cache("unit model key", "ckpt", (False, ("MODEL", "CLIP", "VAE")))
    nodes.update_cache("unit.safetensors", "ckpt", (False, ("M2", "C2", "V2")))
    loader = nodes.CheckpointLoaderSimpleShared()
    assert loader.doit("unit-not-on-disk.safetensors", " unit model key ") == ("MODEL", "CLIP", "VAE", "unit model key")
    assert loader.doit("unit.safetensors", "") == ("M2", "C2", "V2", "unit.safetensors")
    assert loader.doit("unit-not-on-disk.safetensors", "unit model key", "Read Only") == ("MODEL", "CLIP", "VAE", "unit model key")
    with pytest.raises(Exception, match="key_opt cannot be omit"):
        loader.doit("unit.safetensors", "", "Read Only")


def test_the_shared_checkpoint_loader_runs_again_when_its_key_is_cached_again(pack):
    nodes = pack.backend_support
    changed = nodes.CheckpointLoaderSimpleShared.IS_CHANGED
    first = changed("unit.safetensors", "unit key")
    assert changed("unit.safetensors", "unit key") == first
    nodes.update_cache("unit key", "ckpt", (False, ("M", "C", "V")))
    nodes.update_cache("unit key", "ckpt", (False, ("M", "C", "V")))
    assert changed("unit.safetensors", "unit key") != first


OLD_TEXT_ENCODER_TYPES = ["stable_diffusion", "stable_cascade", "sd3", "stable_audio", "mochi", "ltxv", "pixart", "cosmos", "sdxl", "flux", "hunyuan_video"]


@pytest.fixture
def text_encoders(pack, tmp_path, monkeypatch):
    import comfy.sd
    import folder_paths
    import nodes
    from comfy_extras.nodes_sd3 import TripleCLIPLoader
    loaded = []

    def load_clip(ckpt_paths, embedding_directory=None, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION, model_options={}, disable_dynamic=False):
        loaded.append(([os.path.basename(path) for path in ckpt_paths], clip_type))
        return f"clip {len(loaded)}"

    monkeypatch.setattr(comfy.sd, "load_clip", load_clip)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TripleCLIPLoader", TripleCLIPLoader)
    for name in ("qwen_2.5_vl_7b_fp8_scaled.safetensors", "clip_l.safetensors", "clip_g.safetensors", "t5xxl_fp16.safetensors"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "text_encoders", ([str(tmp_path)], folder_paths.supported_pt_extensions))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    return loaded


def test_the_shared_text_encoder_loader_offers_every_type_of_the_core_text_encoder_loaders(pack):
    import nodes
    types = pack.backend_support.LoadTextEncoderShared.INPUT_TYPES()["required"]["type"][0]
    single = nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
    dual = nodes.DualCLIPLoader.INPUT_TYPES()["required"]["type"][0]
    assert sorted(types) == sorted(set(single) | set(dual))
    assert types[0] == "stable_diffusion" and set(OLD_TEXT_ENCODER_TYPES) <= set(types)


def test_the_shared_text_encoder_loader_loads_qwen_image_from_one_text_encoder(pack, comfyui, text_encoders):
    import comfy.sd
    prompt = {"1": {"class_type": "LoadTextEncoderShared //Inspire",
                    "inputs": {"model_name1": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "model_name2": "None", "model_name3": "None",
                               "type": "qwen_image", "key_opt": "", "mode": "Auto", "device": "default"}},
              "2": {"class_type": "CacheBackendData //Inspire", "inputs": {"key": "unit clip", "tag": "clip", "data": ["1", 0]}}}
    assert comfyui.validate(prompt)
    comfyui.execute(prompt, ["2"])
    assert text_encoders == [(["qwen_2.5_vl_7b_fp8_scaled.safetensors"], comfy.sd.CLIPType.QWEN_IMAGE)]


@pytest.mark.parametrize("names,type,clip_type", [
    (["clip_l.safetensors", "None", "None"], "stable_diffusion", "STABLE_DIFFUSION"),
    (["clip_l.safetensors", "t5xxl_fp16.safetensors", "None"], "flux", "FLUX"),
    (["clip_l.safetensors", "None", "clip_g.safetensors"], "sdxl", "STABLE_DIFFUSION"),
    (["clip_l.safetensors", "clip_g.safetensors", "t5xxl_fp16.safetensors"], "sd3", "STABLE_DIFFUSION"),
], ids=["one", "two", "two-in-model_name3", "three"])
def test_the_shared_text_encoder_loader_loads_an_old_type_as_before(pack, text_encoders, names, type, clip_type):
    import comfy.sd
    clip, _ = pack.backend_support.LoadTextEncoderShared().doit(*names, type, "")
    assert clip == "clip 1" and text_encoders == [([name for name in names if name != "None"], comfy.sd.CLIPType[clip_type])]


@pytest.mark.parametrize("second,third,type,message,listed", [
    ("None", "None", "flux", "The type `flux` does not take one text encoder. Types for one text encoder: stable_diffusion, ", "qwen_image"),
    ("t5xxl_fp16.safetensors", "None", "qwen_image", "The type `qwen_image` does not take two text encoders. Types for two text encoders: sdxl, ", "flux"),
    ("clip_g.safetensors", "t5xxl_fp16.safetensors", "flux", "The type `flux` does not take three text encoders. Types for three text encoders: ", "sd3"),
], ids=["flux-with-one", "qwen_image-with-two", "flux-with-three"])
def test_the_shared_text_encoder_loader_refuses_a_type_for_another_number_of_text_encoders(pack, text_encoders, second, third, type, message, listed):
    with pytest.raises(ValueError) as error:
        pack.backend_support.LoadTextEncoderShared().doit("clip_l.safetensors", second, third, type, "")
    assert str(error.value).startswith(f"[LoadTextEncoderShared] {message}") and listed in str(error.value)
    assert text_encoders == []


def test_the_shared_text_encoder_loader_keeps_its_cache_key_and_modes(pack, text_encoders):
    loader = pack.backend_support.LoadTextEncoderShared()
    key = "clip_l.safetensors_None_None_stable_diffusion_default"
    assert loader.doit("clip_l.safetensors", "None", "None", "stable_diffusion", "") == ("clip 1", key)
    assert loader.doit("clip_l.safetensors", "None", "None", "stable_diffusion", "") == ("clip 1", key)
    assert loader.doit("clip_l.safetensors", "None", "None", "stable_diffusion", "", "Override Cache") == ("clip 2", key)
    assert loader.doit("clip_l.safetensors", "None", "None", "stable_diffusion", " shared clip ") == ("clip 3", "shared clip")
    assert loader.doit("t5xxl_fp16.safetensors", "None", "None", "sd3", "shared clip", "Read Only") == ("clip 3", "shared clip")
    assert len(text_encoders) == 3


SHARED_LOADERS = [("CheckpointLoaderSimpleShared", ("unit.safetensors",)), ("LoadDiffusionModelShared", ("unit.safetensors", "default")),
                  ("LoadTextEncoderShared", ("clip_l.safetensors", "None", "None", "stable_diffusion"))]


@pytest.mark.parametrize("loader,inputs", SHARED_LOADERS)
def test_a_shared_loader_set_to_read_only_stops_at_a_key_that_is_not_cached_and_loads_nothing(pack, text_encoders, monkeypatch, loader, inputs):
    nodes = pack.backend_support
    loaded = []
    monkeypatch.setattr(nodes.CheckpointLoaderSimpleShared, "load_checkpoint", lambda self, ckpt_name: loaded.append(ckpt_name) or ("MODEL", "CLIP", "VAE"))
    monkeypatch.setattr(nodes.LoadDiffusionModelShared, "load_unet", lambda self, unet_name, weight_dtype: loaded.append(unet_name) or ("MODEL",))
    with pytest.raises(Exception, match="Nothing is cached under 'no such key'"):
        getattr(nodes, loader)().doit(*inputs, " no such key ", "Read Only")
    assert loaded == [] and text_encoders == [] and "no such key" not in nodes.cache


def test_show_cached_info_lists_a_shared_text_encoder_under_the_tag_clip(pack, text_encoders):
    _, key = pack.backend_support.LoadTextEncoderShared().doit("clip_l.safetensors", "None", "None", "stable_diffusion", "")
    assert f"{key}: clip\n" in pack.backend_support.ShowCachedInfo.get_data()


class Source:
    made = []

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {}), "count": ("INT", {"default": 1})}}

    RETURN_TYPES = ("*",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "make"
    CATEGORY = "unit"

    def make(self, text, count):
        values = [{"text": text} for _ in range(count)]
        Source.made.append(values)
        return (values,)


class Taker:
    taken = []

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"data": ("*",)}}

    INPUT_IS_LIST = True
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "take"
    CATEGORY = "unit"

    def take(self, data):
        Taker.taken.append(data)
        return ()


A, B, C = [{"text": "A"}], [{"text": "B"}], [{"text": "C"}]
ALL = {"before", "bridge", "after"}


@pytest.fixture
def bridge(pack, comfyui, monkeypatch):
    import execution
    import nodes
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitSource", Source)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "UnitTaker", Taker)
    monkeypatch.setattr(Source, "made", [])
    monkeypatch.setattr(Taker, "taken", [])
    executor = execution.PromptExecutor(pack.prompt_server, cache_type=execution.CacheType.RAM_PRESSURE,
                                        cache_args={"lru": 0, "ram": 4.0, "ram_inactive": 4.0})

    def errors(prompt):
        assert comfyui.validate(prompt)
        pack.prompt_server.sent.clear()
        executor.execute(prompt, str(uuid4()), {"client_id": "unit"}, ["after"])
        return [data for event, data in executor.status_messages if event == "execution_error"]

    def execute(prompt):
        taken = len(Taker.taken)
        assert errors(prompt) == []
        ran = {data["node"] for event, data in pack.prompt_server.sent if event == "executing" and data["node"] is not None}
        return (Taker.taken[taken] if len(Taker.taken) > taken else None), ran

    def with_before_muted(trigger):
        return {"bridge": {"class_type": "CacheBridge //Inspire", "inputs": {"key": "unit bridge", "tag": "unit", "trigger": trigger}},
                "after": {"class_type": "UnitTaker", "inputs": {"data": ["bridge", 0]}}}

    def with_before(trigger, text, count):
        prompt = with_before_muted(trigger)
        prompt["before"] = {"class_type": "UnitSource", "inputs": {"text": text, "count": count}}
        prompt["bridge"]["inputs"]["data"] = ["before", 0]
        return prompt

    def retrieve():
        return execute({"retrieve": {"class_type": "RetrieveBackendData //Inspire", "inputs": {"key": "unit bridge"}},
                        "after": {"class_type": "UnitTaker", "inputs": {"data": ["retrieve", 0]}}})
    return SimpleNamespace(queue=lambda trigger, text, count=1: execute(with_before(trigger, text, count)),
                           queue_with_before_muted=lambda trigger: execute(with_before_muted(trigger)),
                           error_with_before_muted=lambda trigger: errors(with_before_muted(trigger))[0],
                           retrieve=retrieve)


def test_the_cache_bridge_caches_what_it_takes_under_its_key(pack, bridge):
    nodes = pack.backend_support
    assert bridge.queue(False, "A") == (A, ALL)
    (retrieved,) = nodes.RetrieveBackendData.doit("unit bridge")
    assert retrieved == A and retrieved[0] is Source.made[0][0]
    assert "unit bridge: unit\n" in nodes.ShowCachedInfo.get_data()


def test_a_flip_either_way_takes_the_input_and_either_position_holds(bridge):
    assert bridge.queue(False, "A") == (A, ALL)
    assert bridge.queue(False, "B") == (A, {"bridge", "after"})
    assert bridge.queue(True, "B") == (B, ALL)
    assert bridge.queue(True, "C") == (B, {"bridge", "after"})
    assert bridge.queue(False, "C") == (C, ALL)
    assert bridge.queue(False, "D") == (C, {"bridge", "after"})


def test_after_a_flip_the_same_prompt_queued_again_runs_nothing(bridge):
    bridge.queue(False, "A")
    assert bridge.queue(True, "B") == (B, ALL)
    assert bridge.queue(True, "B") == (None, set())
    assert bridge.queue(True, "C") == (B, {"bridge", "after"})


def test_a_key_removed_from_the_backend_cache_is_taken_again_with_nothing_else_changed(pack, bridge):
    bridge.queue(False, "A")
    assert bridge.queue(False, "A") == (None, set())
    pack.backend_support.RemoveBackendData.doit("unit bridge")
    assert bridge.queue(False, "A") == (A, {"bridge", "after"})
    assert pack.backend_support.RetrieveBackendData.doit("unit bridge") == (A,)


def test_data_that_cache_backend_data_stores_under_the_key_goes_on_without_a_flip(pack, bridge):
    bridge.queue(False, "A")
    pack.backend_support.CacheBackendData.doit("unit bridge", "unit", "other")
    assert bridge.queue(False, "A") == (["other"], {"bridge", "after"})


def test_a_flip_with_data_unlinked_gives_the_cached_data_until_data_is_linked(bridge):
    bridge.queue(False, "A")
    assert bridge.queue_with_before_muted(True) == (A, {"bridge", "after"})
    assert bridge.queue_with_before_muted(True) == (None, set())
    assert bridge.queue(True, "B") == (B, ALL)


def test_with_data_unlinked_and_nothing_cached_the_cache_bridge_stops_the_run(bridge):
    error = bridge.error_with_before_muted(False)
    assert (error["node_id"], error["exception_type"]) == ("bridge", "ValueError")
    assert Taker.taken == []


def test_the_cache_bridge_caches_a_list_whole(pack, bridge):
    assert bridge.queue(False, "A", count=3) == (A * 3, ALL)
    assert pack.backend_support.RetrieveBackendData.doit("unit bridge") == (A * 3,)
    again, ran = bridge.queue(False, "B", count=3)
    assert len(again) == 3 and all(value is made for value, made in zip(again, Source.made[0]))
    assert ran == {"bridge", "after"}


def test_retrieve_backend_data_runs_again_after_the_cache_bridge_stores(bridge):
    bridge.queue(False, "A")
    assert bridge.retrieve() == (A, {"retrieve", "after"})
    assert bridge.retrieve() == (None, set())
    bridge.queue(True, "B")
    assert bridge.retrieve() == (B, {"retrieve", "after"})


def test_retrieve_backend_data_gives_nothing_after_its_key_is_removed(pack, bridge):
    pack.backend_support.CacheBackendData.doit("unit bridge", "unit", "A")
    assert bridge.retrieve() == (["A"], {"retrieve", "after"})
    assert bridge.retrieve() == (None, set())
    pack.backend_support.RemoveBackendData.doit("unit bridge")
    assert bridge.retrieve() == ([None], {"retrieve", "after"})
    assert bridge.retrieve() == (None, set())


def test_retrieve_backend_data_gives_the_data_stored_after_it_found_nothing(pack, bridge):
    assert bridge.retrieve() == ([None], {"retrieve", "after"})
    pack.backend_support.CacheBackendData.doit("unit bridge", "unit", "A")
    assert bridge.retrieve() == (["A"], {"retrieve", "after"})
