import os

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
