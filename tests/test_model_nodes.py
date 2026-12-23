import os
import re
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import safetensors.torch
import torch

CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
EXTRA_MODEL_PATHS = """unit:
  base_path: {base}
  ipadapter: ipadapter/
  clip_vision: clip_vision/
  loras: loras/
"""
# the keys of a pickle of IPAdapter Plus and of the InstantX file for SD3.5 Large
IPADAPTER_PLUS_SD = {"image_proj": {"proj.weight": torch.zeros(1)}, "ip_adapter": {"1.to_k_ip.weight": torch.zeros(1)}}
IPADAPTER_SD35_SD = {"image_proj": {"time_embedding.linear_1.weight": torch.zeros(1)}, "ip_adapter": {"0.norm_ip.linear.weight": torch.zeros(1)}}


@pytest.fixture
def models(pack, tmp_path, monkeypatch):
    for path in ("models/ipadapter/ip-adapter-faceid_sd15.bin", "models/ipadapter/notes.txt", "models/clip_vision/" + CLIP_VISION,
                 "models/loras/ip-adapter-faceid_sd15_lora.safetensors", "extra/ipadapter/unit/unit-ipadapter.safetensors",
                 "extra/clip_vision/unit-clip-vision.safetensors", "extra/loras/unit-lora.safetensors"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"")
    torch.save(IPADAPTER_PLUS_SD, tmp_path / "models/ipadapter/ip-adapter-faceid_sd15.bin")
    folder_paths = pack.folder_paths
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    for name in ("ipadapter", "ipadapter-flux", "clip_vision", "loras"):
        monkeypatch.setitem(folder_paths.folder_names_and_paths, name, ([str(tmp_path / "models" / name)], folder_paths.supported_pt_extensions))
    import utils.extra_config
    (tmp_path / "extra_model_paths.yaml").write_text(EXTRA_MODEL_PATHS.format(base=tmp_path / "extra"))
    utils.extra_config.load_extra_path_config(str(tmp_path / "extra_model_paths.yaml"))


@pytest.fixture
def loaded(pack, monkeypatch):
    import nodes
    calls = []

    class IPAdapterModelLoader:
        def load_ipadapter_model(self, ipadapter_file):
            calls.append(("ipadapter", ipadapter_file))
            return (("IPADAPTER", ipadapter_file),)

    class IPAdapterInsightFaceLoader:
        def load_insightface(self, provider, model_name):
            calls.append(("insightface", provider, model_name))
            return (("INSIGHTFACE", provider, model_name),)

    class CLIPVisionLoader:
        def load_clip(self, clip_name):
            calls.append(("clip_vision", clip_name))
            return (("CLIP_VISION", clip_name),)

    class LoraLoader:
        def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
            calls.append(("lora", model, clip, lora_name, strength_model, strength_clip))
            return (model, lora_name), (clip, lora_name)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapter", object)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterModelLoader", IPAdapterModelLoader)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapterInsightFaceLoader", IPAdapterInsightFaceLoader)
    monkeypatch.setattr(nodes, "CLIPVisionLoader", CLIPVisionLoader)
    monkeypatch.setattr(nodes, "LoraLoader", LoraLoader)
    return calls


def labels(pack):
    return [(data["node_id"], data["output_idx"], data["label"]) for event, data in pack.prompt_server.sent if event == "inspire-node-output-label"]


def sdxl_clip():
    from comfy import sdxl_clip
    return SimpleNamespace(tokenizer=object.__new__(sdxl_clip.SDXLTokenizer))


def test_the_preset_helper_loads_the_files_of_its_preset(pack, models, loaded):
    clip = SimpleNamespace(tokenizer=None)
    pipe, ipadapter, clip_vision, insightface, model, lora_clip, icache_key, ccache_key = pack.model_nodes.IPAdapterModelHelper().doit(
        "MODEL", "SD1.5 FaceID", 0.6, 0.4, "CPU", clip=clip, cache_mode="all", unique_id="7")
    assert loaded == [("ipadapter", "ip-adapter-faceid_sd15.bin"), ("clip_vision", CLIP_VISION),
                      ("lora", "MODEL", clip, "ip-adapter-faceid_sd15_lora.safetensors", 0.6, 0.4), ("insightface", "CPU", "buffalo_l")]
    assert (ipadapter, clip_vision, insightface) == (("IPADAPTER", "ip-adapter-faceid_sd15.bin"), ("CLIP_VISION", CLIP_VISION), ("INSIGHTFACE", "CPU", "buffalo_l"))
    assert (model, lora_clip) == (("MODEL", "ip-adapter-faceid_sd15_lora.safetensors"), (clip, "ip-adapter-faceid_sd15_lora.safetensors"))
    assert pipe[:4] == (ipadapter, model, clip_vision, insightface)
    assert (icache_key, ccache_key) == ("insightface-buffalo_l-CPU", CLIP_VISION)
    assert pack.backend_support.cache[CLIP_VISION] == ("clipvision", (False, clip_vision))
    assert labels(pack) == [("7", 1, "IPADAPTER"), ("7", 2, "CLIP_VISION"), ("7", 4, "MODEL"), ("7", 5, "CLIP"), ("7", 3, "INSIGHTFACE")]


@pytest.mark.parametrize("cache_mode", ["insightface only", "clip_vision only", "all", "none"])
def test_the_preset_helper_loads_the_picked_insightface_model_in_every_cache_mode(pack, models, loaded, cache_mode):
    _, _, _, insightface, _, _, _, _ = pack.model_nodes.IPAdapterModelHelper().doit(
        "MODEL", "SD1.5 FaceID", 1.0, 1.0, "CUDA", clip=SimpleNamespace(tokenizer=None), cache_mode=cache_mode, unique_id="7", insightface_model_name="antelopev2")
    assert loaded[-1] == ("insightface", "CUDA", "antelopev2")
    assert insightface == ("INSIGHTFACE", "CUDA", "antelopev2")


@pytest.mark.parametrize("cache_mode", ["insightface only", "all"])
def test_the_cache_keeps_each_insightface_model_apart(pack, models, loaded, cache_mode):
    helper = pack.model_nodes.IPAdapterModelHelper()
    runs = [helper.doit("MODEL", "SD1.5 FaceID", 1.0, 1.0, "CPU", clip=SimpleNamespace(tokenizer=None), cache_mode=cache_mode, unique_id="7",
                        insightface_model_name=name) for name in ("buffalo_l", "antelopev2", "buffalo_l")]
    assert [run[3] for run in runs] == [("INSIGHTFACE", "CPU", "buffalo_l"), ("INSIGHTFACE", "CPU", "antelopev2"), ("INSIGHTFACE", "CPU", "buffalo_l")]
    assert [run[6] for run in runs] == ["insightface-buffalo_l-CPU", "insightface-antelopev2-CPU", "insightface-buffalo_l-CPU"]
    assert [call for call in loaded if call[0] == "insightface"] == [("insightface", "CPU", "buffalo_l"), ("insightface", "CPU", "antelopev2")]


class IPAdapterPlusPreset(NamedTuple):
    ipadapter: str
    clip_vision: str
    lora: str | None = None
    takes_insightface: bool = False


VIT_H, VIT_G, VIT_L = CLIP_VISION, "CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors", "clip-vit-large-patch14-336.bin"
# The files are those that the README of IPAdapter Plus (a0f451a) lists for its models, and they go together as there and in get_clipvision_file and
# get_ipadapter_file of its utils.py.
IPADAPTER_PLUS = {
    "SD1.5": IPAdapterPlusPreset("ip-adapter_sd15.safetensors", VIT_H),
    "SD1.5 Light v11": IPAdapterPlusPreset("ip-adapter_sd15_light_v11.bin", VIT_H),
    "SD1.5 Light": IPAdapterPlusPreset("ip-adapter_sd15_light.safetensors", VIT_H),
    "SD1.5 Plus": IPAdapterPlusPreset("ip-adapter-plus_sd15.safetensors", VIT_H),
    "SD1.5 Plus Face": IPAdapterPlusPreset("ip-adapter-plus-face_sd15.safetensors", VIT_H),
    "SD1.5 Full Face": IPAdapterPlusPreset("ip-adapter-full-face_sd15.safetensors", VIT_H),
    "SD1.5 ViT-G": IPAdapterPlusPreset("ip-adapter_sd15_vit-G.safetensors", VIT_G),
    "SDXL": IPAdapterPlusPreset("ip-adapter_sdxl.safetensors", VIT_G),
    "SDXL ViT-H": IPAdapterPlusPreset("ip-adapter_sdxl_vit-h.safetensors", VIT_H),
    "SDXL Plus ViT-H": IPAdapterPlusPreset("ip-adapter-plus_sdxl_vit-h.safetensors", VIT_H),
    "SDXL Plus Face ViT-H": IPAdapterPlusPreset("ip-adapter-plus-face_sdxl_vit-h.safetensors", VIT_H),
    "Kolors Plus": IPAdapterPlusPreset("Kolors-IP-Adapter-Plus.bin", VIT_L),
    "SD1.5 FaceID": IPAdapterPlusPreset("ip-adapter-faceid_sd15.bin", VIT_H, lora="ip-adapter-faceid_sd15_lora.safetensors", takes_insightface=True),
    "SD1.5 FaceID Plus v2": IPAdapterPlusPreset("ip-adapter-faceid-plusv2_sd15.bin", VIT_H, lora="ip-adapter-faceid-plusv2_sd15_lora.safetensors", takes_insightface=True),
    "SD1.5 FaceID Plus": IPAdapterPlusPreset("ip-adapter-faceid-plus_sd15.bin", VIT_H, lora="ip-adapter-faceid-plus_sd15_lora.safetensors", takes_insightface=True),
    "SD1.5 FaceID Portrait v11": IPAdapterPlusPreset("ip-adapter-faceid-portrait-v11_sd15.bin", VIT_H, takes_insightface=True),
    "SD1.5 FaceID Portrait": IPAdapterPlusPreset("ip-adapter-faceid-portrait_sd15.bin", VIT_H, takes_insightface=True),
    "SDXL FaceID": IPAdapterPlusPreset("ip-adapter-faceid_sdxl.bin", VIT_H, lora="ip-adapter-faceid_sdxl_lora.safetensors", takes_insightface=True),
    "SDXL FaceID Plus v2": IPAdapterPlusPreset("ip-adapter-faceid-plusv2_sdxl.bin", VIT_H, lora="ip-adapter-faceid-plusv2_sdxl_lora.safetensors", takes_insightface=True),
    "SDXL FaceID Portrait": IPAdapterPlusPreset("ip-adapter-faceid-portrait_sdxl.bin", VIT_H, takes_insightface=True),
    "SDXL FaceID Portrait unnorm": IPAdapterPlusPreset("ip-adapter-faceid-portrait_sdxl_unnorm.bin", VIT_H, takes_insightface=True),
    "Kolors FaceID Plus": IPAdapterPlusPreset("Kolors-IP-Adapter-FaceID-Plus.bin", VIT_L, takes_insightface=True),
    "SD1.5 Plus Composition": IPAdapterPlusPreset("ip_plus_composition_sd15.safetensors", VIT_H),
    "SDXL Plus Composition": IPAdapterPlusPreset("ip_plus_composition_sdxl.safetensors", VIT_H),
}


@pytest.fixture
def ipadapter_plus_files(pack, tmp_path, monkeypatch):
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    presets = IPADAPTER_PLUS.values()
    for folder, files in (("ipadapter", {preset.ipadapter for preset in presets}), ("clip_vision", {preset.clip_vision for preset in presets}),
                          ("loras", {preset.lora for preset in presets if preset.lora})):
        (tmp_path / folder).mkdir()
        monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, folder, ([str(tmp_path / folder)], pack.folder_paths.supported_pt_extensions))
        for file in files:
            (tmp_path / folder / file).write_bytes(b"")


@pytest.mark.parametrize("preset", list(IPADAPTER_PLUS))
def test_a_preset_of_ipadapter_plus_loads_and_gives_the_models_its_readme_names(pack, loaded, ipadapter_plus_files, preset):
    ipadapter, clip_vision, lora, takes_insightface = IPADAPTER_PLUS[preset]
    clip = sdxl_clip() if "SDXL" in preset else SimpleNamespace(tokenizer=None)
    pipe, *outputs = pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 0.6, 0.4, "ROCM", clip=clip, cache_mode="none", unique_id="7")
    loads = [("ipadapter", ipadapter), ("clip_vision", clip_vision)]
    adapter, vision, face, model = ("IPADAPTER", ipadapter), ("CLIP_VISION", clip_vision), None, "MODEL"
    if lora:
        loads.append(("lora", "MODEL", clip, lora, 0.6, 0.4))
        model, clip = ("MODEL", lora), (clip, lora)
    if takes_insightface:
        loads.append(("insightface", "ROCM", "buffalo_l"))
        face = ("INSIGHTFACE", "ROCM", "buffalo_l")
    assert loaded == loads
    assert outputs == [adapter, vision, face, model, clip, "", ""]
    assert pipe[:4] == (adapter, model, vision, face)


NATIVE = {"FLUX.1 InstantX": ("IPAdapter FLUX", "ipadapter-flux", "ip-adapter.bin", "sigclip_vision_patch14_384.safetensors"),
          "FLUX.1 XLabs": ("IPAdapter FLUX", "ipadapter-flux", "ip_adapter.safetensors", "clip_vision_l.safetensors"),
          "SD3.5 Large InstantX": ("IPAdapter SD3.5", "ipadapter", "InstantX-SD3.5-Large/ip-adapter.bin", "sigclip_vision_patch14_384.safetensors")}


def test_the_preset_helper_offers_the_presets_of_ipadapter_plus_and_those_inspire_implements_itself(pack):
    presets, _ = pack.model_nodes.IPAdapterModelHelper.INPUT_TYPES()["required"]["preset"]
    assert sorted(presets) == sorted([*IPADAPTER_PLUS, *NATIVE])


@pytest.fixture
def native_loads(pack, models, tmp_path, monkeypatch):
    """The files of the FLUX.1 and SD3.5 presets in their folders, and stand-ins for the loaders of those IP-Adapters."""
    (tmp_path / "models" / "ipadapter-flux").mkdir()
    (tmp_path / "models" / "ipadapter" / "InstantX-SD3.5-Large").mkdir()
    for _, folder, ipadapter, clip_vision in NATIVE.values():
        (tmp_path / "models" / folder / ipadapter).write_bytes(b"")
        (tmp_path / "models" / "clip_vision" / clip_vision).write_bytes(b"")
    torch.save(IPADAPTER_SD35_SD, tmp_path / "models" / "ipadapter" / NATIVE["SD3.5 Large InstantX"][2])
    calls = []
    for loader in ("load_ipadapter_flux", "load_ipadapter_sd3"):
        monkeypatch.setattr(pack.regional_adapters, loader, lambda *inputs, loader=loader: calls.append((loader, *inputs)) or
                            SimpleNamespace(clip_vision=("CLIP_VISION", inputs[1]), entry=lambda *settings: ("entry", inputs[0], *settings)))
    return calls


@pytest.mark.parametrize("preset", list(NATIVE))
@pytest.mark.parametrize("clip", ["sdxl", None], ids=["an SDXL clip", "no clip"])
def test_a_flux1_or_sd35_preset_gives_a_pipe_of_five_values_that_makes_the_entries_of_its_ipadapter(pack, native_loads, monkeypatch, preset, clip):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapter", raising=False)  # IPAdapter Plus is not needed
    family, _, ipadapter, clip_vision = NATIVE[preset]
    clip = sdxl_clip() if clip else None
    pipe, *outputs = pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 0.6, 0.4, "CUDA", clip=clip, cache_mode="clip_vision only", unique_id="7",
                                                                  insightface_model_name="antelopev2")
    loader = "load_ipadapter_flux" if family == "IPAdapter FLUX" else "load_ipadapter_sd3"
    assert native_loads == [(loader, ipadapter, clip_vision, "clip_vision only")]
    assert outputs == [None, ("CLIP_VISION", clip_vision), None, "MODEL", clip, "", clip_vision]
    assert tuple(pipe)[:4] == (None, "MODEL", ("CLIP_VISION", clip_vision), None) and pipe[4]("MODEL") == "MODEL"
    (entry,) = pack.regional_nodes.RegionalAdapterNode.doit(pipe, 0.5, 0.1, 0.9, image="IMAGE", mask="MASK")
    assert entry == ("entry", ipadapter, "IMAGE", "MASK", 0.5, 0.1, 0.9)
    assert sorted(labels(pack)) == [("7", 1, "IPADAPTER (N/A)"), ("7", 2, "CLIP_VISION"), ("7", 3, "INSIGHTFACE (N/A)"), ("7", 4, "MODEL"), ("7", 5, "CLIP")]


@pytest.mark.parametrize("preset,clip_vision,missing", [
    ("FLUX.1 InstantX", True, "the IP-Adapter `ip-adapter` in `models/ipadapter-flux`"),
    ("FLUX.1 XLabs", True, "the IP-Adapter `ip_adapter` in `models/xlabs/ipadapters`"),
    ("FLUX.1 XLabs", False, "the IP-Adapter `ip_adapter` in `models/xlabs/ipadapters`, the CLIP vision model `clip_vision_l` or `clip-vit-large-patch14` in `models/clip_vision`"),
    ("SD3.5 Large InstantX", False, "the IP-Adapter `ip-adapter` in `models/ipadapter`, the CLIP vision model `sigclip_vision_patch14_384` in `models/clip_vision`"),
])
def test_a_flux1_or_sd35_preset_whose_files_are_missing_names_each_with_the_folder_of_its_nodepack(pack, models, tmp_path, monkeypatch, preset, clip_vision, missing):
    (tmp_path / "models" / "ipadapter-flux").mkdir()
    if clip_vision:
        (tmp_path / "models" / "clip_vision" / f"{NATIVE[preset][3]}").write_bytes(b"")
    with pytest.raises(Exception) as error:
        pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 1.0, 1.0, "CPU", unique_id="7")
    assert str(error.value) == f"[Inspire Pack] IPAdapter Model Helper: the preset `{preset}` needs files that are not there: {missing}."


@pytest.mark.parametrize("files,picked", [(["clip_vision_l.safetensors", "clip-vit-large-patch14.safetensors"], "clip_vision_l.safetensors"),
                                          (["clip-vit-large-patch14.bin"], "clip-vit-large-patch14.bin")], ids=["both names", "only the second name"])
def test_the_xlabs_preset_takes_clip_vision_l_first_and_clip_vit_large_patch14_without_it(pack, native_loads, tmp_path, monkeypatch, files, picked):
    folder = tmp_path / "models" / "clip_vision"
    (folder / "clip_vision_l.safetensors").unlink()
    for name in files:
        (folder / name).write_bytes(b"")
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    pack.model_nodes.IPAdapterModelHelper().doit("MODEL", "FLUX.1 XLabs", 1.0, 1.0, "CPU", unique_id="7")
    assert native_loads == [("load_ipadapter_flux", "ip_adapter.safetensors", picked, "none")]


@pytest.mark.parametrize("preset,clip,ipadapter", [("SD1.5 Plus Composition", None, "ip_plus_composition_sd15.safetensors"),
                                                   ("SDXL Plus Composition", "sdxl", "ip_plus_composition_sdxl.safetensors")])
def test_the_composition_presets_load_the_composition_adapters_with_vit_h(pack, models, loaded, tmp_path, preset, clip, ipadapter):
    for path in ("ipadapter/ip-adapter_sd15.safetensors", "ipadapter/ip-adapter_sdxl.safetensors", "ipadapter/ip_plus_composition_sd15.safetensors",
                 "ipadapter/ip_plus_composition_sdxl.safetensors", "clip_vision/CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors"):
        (tmp_path / "models" / path).write_bytes(b"")
    pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 1.0, 1.0, "CPU", clip=sdxl_clip() if clip else None, unique_id="7")
    assert loaded == [("ipadapter", ipadapter), ("clip_vision", CLIP_VISION)]


@pytest.mark.parametrize("preset,clip,files,label,missing", [
    ("SD1.5 Plus Composition", None, [], (1, "IPADAPTER (FAIL)"), "the IPAdapter model `ip_plus_composition_sd15` in `models/ipadapter`"),
    ("SDXL", "sdxl", ["ipadapter/ip-adapter_sdxl.safetensors"], (2, "CLIP_VISION (FAIL)"), "the CLIP vision model `CLIP-ViT-bigG-14-laion2B-39B-b160k` in `models/clip_vision`"),
    ("SDXL FaceID", "sdxl", [], (4, "MODEL (fail)"),
     "the IPAdapter model `ip-adapter-faceid_sdxl` in `models/ipadapter`, the LoRA `ip-adapter-faceid_sdxl_lora` in `models/loras`"),
])
def test_a_preset_whose_files_are_missing_names_each_with_its_folder_before_loading(pack, models, loaded, tmp_path, preset, clip, files, label, missing):
    for path in files:
        (tmp_path / "models" / path).write_bytes(b"")
    with pytest.raises(Exception) as error:
        pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 1.0, 1.0, "CPU", clip=sdxl_clip() if clip else None, unique_id="7")
    assert str(error.value) == f"[Inspire Pack] IPAdapter Model Helper: the preset `{preset}` needs files that are not there: {missing}."
    assert loaded == []
    assert ("7", *label) in labels(pack)


@pytest.mark.parametrize("preset,clip", [("SDXL", None), ("SD1.5", "sdxl")])
def test_the_preset_helper_refuses_to_mix_sdxl_and_sd15(pack, models, loaded, preset, clip):
    with pytest.raises(Exception, match="cannot mix SDXL and SD1.5"):
        pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 1.0, 1.0, "CPU", clip=sdxl_clip() if clip else None, unique_id="7")
    assert loaded == []
    assert labels(pack) == [("7", 1, "IPADAPTER (fail)"), ("7", 2, "CLIP_VISION (fail)"), ("7", 3, "INSIGHTFACE (fail)"), ("7", 4, "MODEL (fail)"), ("7", 5, "CLIP (fail)")]


def test_the_manual_helper_lists_the_model_files_also_of_the_folders_of_extra_model_paths(pack, models):
    required = pack.model_nodes.IPAdapterModelHelperManual.INPUT_TYPES()["required"]
    assert required["ipadapter_model"][0] == ["ip-adapter-faceid_sd15.bin", "unit/unit-ipadapter.safetensors"]
    assert required["clip_vision_model"][0] == [CLIP_VISION, "unit-clip-vision.safetensors"]
    assert required["lora_model"][0] == ["None", "ip-adapter-faceid_sd15_lora.safetensors", "unit-lora.safetensors"]


def test_the_manual_helper_loads_the_picked_files(pack, models, loaded):
    pipe, ipadapter, clip_vision, insightface, model, clip, icache_key, ccache_key = pack.model_nodes.IPAdapterModelHelperManual().doit(
        "MODEL", "unit/unit-ipadapter.safetensors", "unit-clip-vision.safetensors", "unit-lora.safetensors", True, 0.6, 0.4, "CUDA",
        clip="CLIP", cache_mode="all", unique_id="9", insightface_model_name="antelopev2")
    assert loaded == [("ipadapter", "unit/unit-ipadapter.safetensors"), ("clip_vision", "unit-clip-vision.safetensors"),
                      ("lora", "MODEL", "CLIP", "unit-lora.safetensors", 0.6, 0.4), ("insightface", "CUDA", "antelopev2")]
    assert (ipadapter, clip_vision, insightface) == (("IPADAPTER", "unit/unit-ipadapter.safetensors"), ("CLIP_VISION", "unit-clip-vision.safetensors"), ("INSIGHTFACE", "CUDA", "antelopev2"))
    assert (model, clip) == (("MODEL", "unit-lora.safetensors"), ("CLIP", "unit-lora.safetensors"))
    assert pipe[:4] == (ipadapter, model, clip_vision, insightface)
    assert (icache_key, ccache_key) == ("insightface-antelopev2-CUDA", "unit-clip-vision.safetensors")
    assert labels(pack) == [("9", 1, "IPADAPTER"), ("9", 3, "INSIGHTFACE")]


def test_the_manual_helper_without_a_lora_or_insightface_passes_the_model_on_whatever_the_checkpoint(pack, models, loaded):
    clip = sdxl_clip()
    pipe, _, _, insightface, model, clip_out, icache_key, ccache_key = pack.model_nodes.IPAdapterModelHelperManual().doit(
        "MODEL", "ip-adapter-faceid_sd15.bin", CLIP_VISION, "None", False, 1.0, 1.0, "CPU", clip=clip, cache_mode="insightface only", unique_id="9")
    assert [call[0] for call in loaded] == ["ipadapter", "clip_vision"]
    assert (insightface, model, clip_out, icache_key, ccache_key) == (None, "MODEL", clip, "", "")
    assert pipe[4]("other model") == "other model"
    assert labels(pack) == [("9", 1, "IPADAPTER"), ("9", 3, "INSIGHTFACE (N/A)")]


def test_both_helpers_ask_for_ipadapter_plus_before_anything_else(pack, models, monkeypatch):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapter", raising=False)
    helpers = pack.model_nodes
    with pytest.raises(Exception, match="install 'ComfyUI IPAdapter Plus'"):
        helpers.IPAdapterModelHelper().doit("MODEL", "SDXL", 1.0, 1.0, "CPU", unique_id="7")
    with pytest.raises(Exception, match="install 'ComfyUI IPAdapter Plus'"):
        helpers.IPAdapterModelHelperManual().doit("MODEL", "ip-adapter-faceid_sd15.bin", CLIP_VISION, "None", False, 1.0, 1.0, "CPU", unique_id="9")
    assert labels(pack) == []


# the entry of the Manual helper for the file of each FLUX.1 or SD3.5 preset
MANUAL = {"FLUX.1 InstantX": "ip-adapter.bin (FLUX.1)", "FLUX.1 XLabs": "ip_adapter.safetensors (FLUX.1)", "SD3.5 Large InstantX": "InstantX-SD3.5-Large/ip-adapter.bin"}


def test_the_manual_helper_lists_the_files_of_models_ipadapter_as_before_and_after_them_the_flux1_files_marked(pack, native_loads):
    assert pack.model_nodes.IPAdapterModelHelperManual.INPUT_TYPES()["required"]["ipadapter_model"][0] == [
        "InstantX-SD3.5-Large/ip-adapter.bin", "ip-adapter-faceid_sd15.bin", "unit/unit-ipadapter.safetensors", "ip-adapter.bin (FLUX.1)", "ip_adapter.safetensors (FLUX.1)"]


@pytest.mark.parametrize("preset", list(NATIVE))
def test_a_flux1_or_sd35_file_in_the_manual_helper_gives_what_its_preset_gives_without_ipadapter_plus(pack, native_loads, monkeypatch, preset):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "IPAdapter", raising=False)
    runs = []
    for helper in (lambda: pack.model_nodes.IPAdapterModelHelper().doit("MODEL", preset, 0.6, 0.4, "CUDA", clip="CLIP", cache_mode="clip_vision only", unique_id="7"),
                   lambda: pack.model_nodes.IPAdapterModelHelperManual().doit("MODEL", MANUAL[preset], NATIVE[preset][3], "None", True, 0.6, 0.4, "CUDA",
                                                                              clip="CLIP", cache_mode="clip_vision only", unique_id="7")):
        pack.prompt_server.sent.clear()
        pipe, *outputs = helper()
        (entry,) = pack.regional_nodes.RegionalAdapterNode.doit(pipe, 0.5, 0.1, 0.9, image="IMAGE", mask="MASK")
        runs.append((type(pipe), tuple(pipe)[:4], pipe[4]("MODEL"), entry, outputs, sorted(labels(pack))))
    assert runs[1] == runs[0]
    assert native_loads[1] == native_loads[0]


@pytest.mark.parametrize("sd,plain", [(IPADAPTER_SD35_SD, "load_ipadapter_sd3"), (IPADAPTER_PLUS_SD, "ipadapter")], ids=["the SD3.5 file", "an IPAdapter Plus file"])
def test_a_name_in_models_ipadapter_and_in_a_flux1_folder_goes_to_the_loader_of_each_file(pack, native_loads, loaded, tmp_path, sd, plain):
    torch.save(sd, tmp_path / "models" / "ipadapter" / "ip-adapter.bin")
    helper = pack.model_nodes.IPAdapterModelHelperManual()
    helper.doit("MODEL", "ip-adapter.bin (FLUX.1)", "sigclip_vision_patch14_384.safetensors", "None", False, 1.0, 1.0, "CPU", unique_id="9")
    assert (native_loads, loaded) == ([("load_ipadapter_flux", "ip-adapter.bin", "sigclip_vision_patch14_384.safetensors", "none")], [])
    native_loads.clear()
    helper.doit("MODEL", "ip-adapter.bin", "sigclip_vision_patch14_384.safetensors", "None", False, 1.0, 1.0, "CPU", unique_id="9")
    assert [call[:2] for call in native_loads + loaded] == [(plain, "ip-adapter.bin")] + ([("clip_vision", "sigclip_vision_patch14_384.safetensors")] if plain == "ipadapter" else [])


@pytest.mark.parametrize("preset", ["FLUX.1 XLabs", "SD3.5 Large InstantX"])
def test_a_flux1_or_sd35_file_in_the_manual_helper_applies_the_picked_lora_to_model_and_clip(pack, native_loads, loaded, preset):
    pipe, _, _, _, model, clip, _, _ = pack.model_nodes.IPAdapterModelHelperManual().doit(
        "MODEL", MANUAL[preset], NATIVE[preset][3], "unit-lora.safetensors", False, 0.6, 0.4, "CPU", clip="CLIP", unique_id="9")
    assert loaded == [("lora", "MODEL", "CLIP", "unit-lora.safetensors", 0.6, 0.4)]
    assert (model, clip, pipe[1]) == (("MODEL", "unit-lora.safetensors"), ("CLIP", "unit-lora.safetensors"), ("MODEL", "unit-lora.safetensors"))
    assert [call[0] for call in native_loads] == ["load_ipadapter_flux" if preset.startswith("FLUX") else "load_ipadapter_sd3"]


def test_the_manual_helper_labels_its_ipadapter_output_again_when_an_ipadapter_plus_file_follows_a_flux1_file(pack, native_loads, loaded):
    helper = pack.model_nodes.IPAdapterModelHelperManual()
    helper.doit("MODEL", "ip-adapter.bin (FLUX.1)", "sigclip_vision_patch14_384.safetensors", "None", False, 1.0, 1.0, "CPU", unique_id="9")
    helper.doit("MODEL", "ip-adapter-faceid_sd15.bin", CLIP_VISION, "None", False, 1.0, 1.0, "CPU", unique_id="9")
    assert {idx: label for _, idx, label in labels(pack)} == {1: "IPADAPTER", 2: "CLIP_VISION", 3: "INSIGHTFACE (N/A)", 4: "MODEL", 5: "CLIP"}


PULID = "ip-adapter_pulid_sdxl_fp16.safetensors"


def pulid_folder(pack, tmp_path, monkeypatch, files):
    for name, key in files.items():
        (tmp_path / "pulid").mkdir(exist_ok=True)
        safetensors.torch.save_file({key: torch.zeros(1)}, str(tmp_path / "pulid" / name))
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "pulid", ([str(tmp_path / "pulid")], pack.folder_paths.supported_pt_extensions))


class Named(torch.nn.Module):
    def __init__(self, *name):
        super().__init__()
        self.name = name


@pytest.fixture
def pulid_loaders(pack, tmp_path, monkeypatch):
    """Stand-ins for what the loaders of PuLID read: the PuLID file, the EVA-CLIP file and InsightFace's antelopev2; the loads."""
    pulid_folder(pack, tmp_path, monkeypatch, {PULID: "image_proj.mapping_0.0.weight"})
    calls = []

    class FaceAnalysis:
        def __init__(self, name, root, providers):
            calls.append(("face_analysis", providers))
            self.name = ("FACEANALYSIS", name, providers)

        def prepare(self, ctx_id, det_size):
            assert (ctx_id, det_size) == (0, (640, 640))

    monkeypatch.setattr(pack.regional_adapters, "pulid_sdxl_model", lambda pulid_file: calls.append(("pulid", pulid_file)) or Named("PULID", pulid_file))
    monkeypatch.setattr(pack.regional_adapters, "eva_clip_model", lambda: calls.append(("eva_clip",)) or Named("EVA_CLIP"))
    monkeypatch.setattr(pack.regional_adapters, "FaceAnalysis", FaceAnalysis)
    return calls


@pytest.mark.parametrize("cache_mode,second_run", [("insightface only", ["pulid", "eva_clip"]), ("eva_clip only", ["pulid", "face_analysis"]),
                                                   ("all", ["pulid"]), ("none", ["pulid", "eva_clip", "face_analysis"])])
def test_the_pulid_helper_loads_the_models_of_pulid_and_keeps_those_its_cache_mode_names(pack, pulid_loaders, cache_mode, second_run):
    _, *models = pack.model_nodes.PulidModelHelper().doit(PULID, "CUDA", cache_mode)
    assert [model.name for model in models] == [("PULID", PULID), ("EVA_CLIP",), ("FACEANALYSIS", "antelopev2", ["CUDAExecutionProvider"])]
    assert pulid_loaders == [("pulid", PULID), ("eva_clip",), ("face_analysis", ["CUDAExecutionProvider"])]
    pulid_loaders.clear()
    _, *again = pack.model_nodes.PulidModelHelper().doit(PULID, "CUDA", cache_mode)
    assert [model.name for model in again] == [model.name for model in models]
    assert [call[0] for call in pulid_loaders] == second_run


def test_the_pulid_helper_caches_the_face_analysis_under_its_model_and_provider_and_eva_clip_in_its_model_patcher(pack, pulid_loaders):
    pipe, _, eva_clip, face_analysis = pack.model_nodes.PulidModelHelper().doit(PULID, "ROCM", "all")
    assert pack.backend_support.cache["insightface-antelopev2-ROCM"] == ("insightface", (False, face_analysis))
    assert pack.backend_support.cache["pulid-eva_clip"] == ("eva_clip", (False, pipe.eva_clip))
    assert pipe.eva_clip.model is eva_clip


PULID_FLUX = "pulid_flux_v0.9.1.safetensors"


@pytest.mark.parametrize("cache_mode", ["eva_clip only", "all"])
def test_the_eva_clip_that_a_flux1_file_keeps_serves_an_sdxl_file(pack, pulid_loaders, cache_mode):
    flux_eva_clip, _ = pack.regional_adapters.load_adapter_models("PuLID FLUX", cache_mode, pulid_file=PULID_FLUX, provider="CPU")
    _, sdxl_eva_clip, _ = pack.regional_adapters.load_adapter_models("PuLID", cache_mode, pulid_file=PULID, provider="CPU")
    assert sdxl_eva_clip is flux_eva_clip
    assert [call[0] for call in pulid_loaders].count("eva_clip") == 1


def test_the_pulid_helper_gives_an_sdxl_file_to_the_loaders_of_pulid_sdxl_and_labels_its_outputs(pack, pulid_loaders):
    pack.model_nodes.PulidModelHelper().doit(PULID, "CPU", "none", unique_id="5")
    assert [call[0] for call in pulid_loaders] == ["pulid", "eva_clip", "face_analysis"]
    assert labels(pack) == [("5", 1, "PULID")]


def test_the_pulid_helper_gives_a_flux1_file_to_pulid_flux_and_says_that_it_has_no_pulid_output(pack, pulid_loaders, tmp_path, monkeypatch):
    pulid_folder(pack, tmp_path, monkeypatch, {PULID_FLUX: "pulid_encoder.id_embedding_mapping.0.weight"})
    pipe = SimpleNamespace(eva_clip=SimpleNamespace(model="EVA_CLIP"), face_analysis="FACEANALYSIS")
    loads = []
    monkeypatch.setattr(pack.regional_adapters, "load_pulid_flux", lambda *inputs: loads.append(inputs) or pipe)
    assert pack.model_nodes.PulidModelHelper().doit(PULID_FLUX, "CPU", "insightface only", unique_id="5") == (pipe, None, "EVA_CLIP", "FACEANALYSIS")
    assert loads == [(PULID_FLUX, "CPU", "insightface only")]
    assert pulid_loaders == []
    assert labels(pack) == [("5", 1, "PULID (N/A)")]


def test_the_pulid_helper_says_which_file_is_a_pulid_model_neither_for_sdxl_nor_for_flux1_before_it_loads_anything(pack, pulid_loaders, tmp_path, monkeypatch):
    pulid_folder(pack, tmp_path, monkeypatch, {"ip-adapter_sdxl.safetensors": "image_proj.proj.weight"})
    with pytest.raises(Exception, match="ip-adapter_sdxl.safetensors is not a PuLID model for SDXL or FLUX.1"):
        pack.model_nodes.PulidModelHelper().doit("ip-adapter_sdxl.safetensors", "CPU", "none")
    assert pulid_loaders == []


@pytest.mark.parametrize("file,key", [(PULID, "image_proj.mapping_0.0.weight"), (PULID_FLUX, "pulid_encoder.id_embedding_mapping.0.weight")])
def test_the_pulid_helper_names_the_python_packages_of_pulid_when_they_are_missing(pack, pulid_loaders, tmp_path, monkeypatch, file, key):
    pulid_folder(pack, tmp_path, monkeypatch, {file: key})
    monkeypatch.setattr(pack.regional_adapters, "FaceAnalysis", None)
    with pytest.raises(Exception, match=re.escape("PuLID needs the Python packages insightface and facexlib (pip install -r additional_requirements.txt")):
        pack.model_nodes.PulidModelHelper().doit(file, "CPU", "none")
    assert pulid_loaders == []


EVA_CLIP = "EVA02_CLIP_L_336_psz14_s6B.pt"
# the keys and shapes of that file, those of EVAVisionTransformer in eva_vit_model.py of EVA-CLIP
EVA_CLIP_WEIGHTS = {
    "visual.cls_token": (1, 1, 1024), "visual.pos_embed": (1, 577, 1024),
    "visual.patch_embed.proj.weight": (1024, 3, 14, 14), "visual.patch_embed.proj.bias": (1024,),
    "visual.norm.weight": (1024,), "visual.norm.bias": (1024,),
    "visual.head.weight": (768, 1024), "visual.head.bias": (768,),
}
EVA_CLIP_BLOCK = {
    "norm1.weight": (1024,), "norm1.bias": (1024,),
    "attn.q_bias": (1024,), "attn.v_bias": (1024,),
    "attn.q_proj.weight": (1024, 1024), "attn.k_proj.weight": (1024, 1024), "attn.v_proj.weight": (1024, 1024),
    "attn.inner_attn_ln.weight": (1024,), "attn.inner_attn_ln.bias": (1024,),
    "attn.proj.weight": (1024, 1024), "attn.proj.bias": (1024,),
    "norm2.weight": (1024,), "norm2.bias": (1024,),
    "mlp.w1.weight": (2730, 1024), "mlp.w1.bias": (2730,), "mlp.w2.weight": (2730, 1024), "mlp.w2.bias": (2730,),
    "mlp.ffn_ln.weight": (2730,), "mlp.ffn_ln.bias": (2730,),
    "mlp.w3.weight": (1024, 2730), "mlp.w3.bias": (1024,),
}
EVA_CLIP_KEYS_THE_TOWER_DOES_NOT_TAKE = {
    "visual.rope.freqs_cos": (576, 64), "visual.rope.freqs_sin": (576, 64),
    "visual.blocks.0.attn.rope.freqs_cos": (576, 64), "visual.blocks.0.attn.rope.freqs_sin": (576, 64),
    "text.positional_embedding": (77, 768), "logit_scale": (),
}


@pytest.fixture
def eva_clip_places(pack, tmp_path, monkeypatch):
    places = {"models/clip_vision": tmp_path / "clip_vision", "the Hugging Face cache": tmp_path / "QuanSun" / "EVA-CLIP"}
    for folder in places.values():
        folder.mkdir(parents=True)

    def try_to_load_from_cache(repo_id, filename):
        file = tmp_path / repo_id / filename
        return str(file) if file.exists() else None

    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "clip_vision", ([str(places["models/clip_vision"])], pack.folder_paths.supported_pt_extensions))
    monkeypatch.setattr(pack.regional_adapters.huggingface_hub, "try_to_load_from_cache", try_to_load_from_cache)
    return places


def test_without_its_file_eva_clip_says_what_to_put_where_and_downloads_nothing(pack, eva_clip_places):
    with pytest.raises(Exception, match=re.escape(f"put {EVA_CLIP} of https://huggingface.co/QuanSun/EVA-CLIP (856 MB) in models/clip_vision")):
        pack.regional_adapters.eva_clip_model()


def weight_stored_as_one_row(shape):
    return torch.randn(shape[-1:], dtype=torch.float16).expand(shape)


def eva_clip_weights():
    blocks = {f"visual.blocks.{i}.{name}": shape for i in range(24) for name, shape in EVA_CLIP_BLOCK.items()}
    return {key: weight_stored_as_one_row(shape) for key, shape in (EVA_CLIP_WEIGHTS | blocks | EVA_CLIP_KEYS_THE_TOWER_DOES_NOT_TAKE).items()}


def named_as_in_the_tower(weights):
    return {key.removeprefix("visual.").replace("q_bias", "q_proj.bias").replace("v_bias", "v_proj.bias"): weight
            for key, weight in weights.items() if key not in EVA_CLIP_KEYS_THE_TOWER_DOES_NOT_TAKE}


@pytest.mark.parametrize("files,read", [(["models/clip_vision"], "models/clip_vision"), (["the Hugging Face cache"], "the Hugging Face cache"),
                                        (["models/clip_vision", "the Hugging Face cache"], "models/clip_vision")], ids=["clip_vision", "cache", "both"])
def test_eva_clip_loads_the_vision_tower_of_the_file_in_models_clip_vision_or_without_one_in_the_hugging_face_cache(pack, eva_clip_places, files, read):
    in_files = {place: eva_clip_weights() for place in files}
    for place in files:
        torch.save(in_files[place], eva_clip_places[place] / EVA_CLIP)
    weights = named_as_in_the_tower(in_files[read])
    loaded = pack.regional_adapters.eva_clip_model().state_dict()
    assert loaded.keys() == weights.keys()
    assert [name for name in weights if loaded[name].dtype != weights[name].dtype or not torch.equal(loaded[name], weights[name])] == []


@pytest.mark.parametrize("folder", ["pulid", "instantid"])
def test_the_model_folder_of_an_adapter_family_is_listed_without_its_pack(pack, folder):
    folder_paths = pack.folder_paths
    assert os.path.join(folder_paths.models_dir, folder) in folder_paths.get_folder_paths(folder)
    assert ".safetensors" in folder_paths.folder_names_and_paths[folder][1]


INSTANTID_CN = "instantid/diffusion_pytorch_model.safetensors"


@pytest.fixture
def instantid_loaders(pack, monkeypatch):
    import nodes
    calls = []

    class InstantIDModelLoader:
        def load_model(self, instantid_file):
            calls.append(("instantid", instantid_file))
            return (("INSTANTID", instantid_file),)

    class InstantIDFaceAnalysis:
        def load_insight_face(self, provider):
            calls.append(("insightface", provider))
            return (("FACEANALYSIS", provider),)

    class ControlNetLoader:
        def load_controlnet(self, control_net_name):
            calls.append(("control_net", control_net_name))
            return (("CONTROL_NET", control_net_name),)

    for loader in (InstantIDModelLoader, InstantIDFaceAnalysis, ControlNetLoader):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, loader.__name__, loader)
    return calls


@pytest.mark.parametrize("cache_mode,second_run", [("insightface only", ["instantid", "control_net"]), ("none", ["instantid", "insightface", "control_net"])])
def test_the_instantid_helper_loads_the_models_of_instantid_and_keeps_those_its_cache_mode_names(pack, instantid_loaders, cache_mode, second_run):
    _, *models = pack.model_nodes.InstantIDModelHelper().doit("ip-adapter.bin", INSTANTID_CN, "CoreML", cache_mode)
    assert models == [("INSTANTID", "ip-adapter.bin"), ("FACEANALYSIS", "CoreML"), ("CONTROL_NET", INSTANTID_CN)]
    assert instantid_loaders == [("instantid", "ip-adapter.bin"), ("insightface", "CoreML"), ("control_net", INSTANTID_CN)]
    instantid_loaders.clear()
    _, *again = pack.model_nodes.InstantIDModelHelper().doit("ip-adapter.bin", INSTANTID_CN, "CoreML", cache_mode)
    assert again == models
    assert [call[0] for call in instantid_loaders] == second_run


def test_the_pulid_and_instantid_helpers_share_the_cached_face_analysis(pack, pulid_loaders, instantid_loaders):
    _, _, _, face_analysis = pack.model_nodes.PulidModelHelper().doit(PULID, "CPU", "insightface only")
    _, _, insightface, _ = pack.model_nodes.InstantIDModelHelper().doit("ip-adapter.bin", INSTANTID_CN, "CPU", "insightface only")
    assert insightface is face_analysis
    assert [call[0] for call in instantid_loaders] == ["instantid", "control_net"]


def test_the_instantid_helper_asks_for_comfyui_instantid_when_it_is_missing(pack, monkeypatch):
    requests = []
    monkeypatch.setattr(pack.utils, "try_install_custom_node", lambda url, msg: requests.append(url))
    with pytest.raises(Exception, match="install 'ComfyUI InstantID'"):
        pack.model_nodes.InstantIDModelHelper().doit("ip-adapter.bin", INSTANTID_CN, "CPU", "none")
    assert requests == ["https://github.com/cubiq/ComfyUI_InstantID"]


REDUX, SIGLIP = "flux1-redux-dev.safetensors", "sigclip_vision_patch14_384.safetensors"


@pytest.fixture
def core_loaders(pack, monkeypatch):
    import nodes
    calls = []

    class StyleModelLoader:
        def load_style_model(self, style_model_name):
            calls.append(("style_model", style_model_name))
            return (("STYLE_MODEL", style_model_name),)

    class CLIPVisionLoader:
        def load_clip(self, clip_name):
            calls.append(("clip_vision", clip_name))
            return (("CLIP_VISION", clip_name),)

    for loader in (StyleModelLoader, CLIPVisionLoader):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, loader.__name__, loader)
    monkeypatch.setattr(nodes, "CLIPVisionLoader", CLIPVisionLoader)
    return calls


@pytest.mark.parametrize("cache_mode,second_run", [("clip_vision only", ["style_model"]), ("none", ["style_model", "clip_vision"])])
def test_the_redux_helper_loads_the_style_model_and_clip_vision_of_core_and_keeps_those_its_cache_mode_names(pack, core_loaders, cache_mode, second_run):
    helper = pack.regional_adapters.ReduxModelHelper()
    _, *models = helper.doit(REDUX, SIGLIP, cache_mode)
    assert models == [("STYLE_MODEL", REDUX), ("CLIP_VISION", SIGLIP)]
    assert core_loaders == [("style_model", REDUX), ("clip_vision", SIGLIP)]
    core_loaders.clear()
    assert helper.doit(REDUX, SIGLIP, cache_mode)[1:] == tuple(models)
    assert [call[0] for call in core_loaders] == second_run


def test_the_redux_and_ipadapter_helpers_share_the_cached_clip_vision(pack, models, loaded, core_loaders):
    _, _, clip_vision = pack.regional_adapters.ReduxModelHelper().doit(REDUX, CLIP_VISION, "clip_vision only")
    _, _, ipadapter_clip_vision, *_ = pack.model_nodes.IPAdapterModelHelperManual().doit(
        "MODEL", "ip-adapter-faceid_sd15.bin", CLIP_VISION, "None", False, 1.0, 1.0, "CPU", cache_mode="clip_vision only", unique_id="9")
    assert ipadapter_clip_vision is clip_vision
    assert core_loaders == [("style_model", REDUX), ("clip_vision", CLIP_VISION)]


def ipadapter_flux_folder(pack, tmp_path, monkeypatch, files):
    folder = tmp_path / "ipadapter-flux"
    folder.mkdir()
    for name, sd in files.items():
        if name.endswith(".safetensors"):
            safetensors.torch.save_file(sd, str(folder / name))
        else:
            torch.save(sd, folder / name)
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "ipadapter-flux", ([str(folder)], pack.folder_paths.supported_pt_extensions))


def test_the_ipadapter_flux_loader_says_which_file_is_not_an_ipadapter_flux_model_before_it_loads_the_clip_vision(pack, core_loaders, tmp_path, monkeypatch):
    ipadapter_flux_folder(pack, tmp_path, monkeypatch, {"ip-adapter_sdxl.safetensors": {"image_proj.proj.weight": torch.zeros(1)}})
    with pytest.raises(Exception, match="ip-adapter_sdxl.safetensors is not an IPAdapter FLUX model for FLUX.1"):
        pack.regional_adapters.load_ipadapter_flux("ip-adapter_sdxl.safetensors", SIGLIP, "none")
    assert core_loaders == []


@pytest.mark.parametrize("file,sd,clip_vision,needs", [
    ("ip-adapter.bin", {"ip_adapter": {"0.to_k_ip.weight": torch.zeros(1)}, "image_proj": {"norm.weight": torch.zeros(1)}},
     ("clip_vision_model", {"projection_dim": 768}), "the InstantX file needs SigLIP so400m-patch14-384"),
    ("ip_adapter.safetensors", {"ip_adapter_proj_model.proj.weight": torch.zeros(1)},
     ("siglip_vision_model", {"hidden_size": 1152}), "the XLabs file needs CLIP ViT-L/14 with projection"),
], ids=["InstantX with CLIP ViT-L", "XLabs with SigLIP"])
def test_the_ipadapter_flux_loader_says_which_clip_vision_does_not_fit_the_file(pack, tmp_path, monkeypatch, file, sd, clip_vision, needs):
    import nodes
    ipadapter_flux_folder(pack, tmp_path, monkeypatch, {file: sd})

    class CLIPVisionLoader:
        def load_clip(self, clip_name):
            return (SimpleNamespace(model_type=clip_vision[0], config=clip_vision[1]),)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "CLIPVisionLoader", CLIPVisionLoader)
    with pytest.raises(Exception, match=f"unit-clip-vision.safetensors is not the CLIP vision model of {file}: {needs}"):
        pack.regional_adapters.load_ipadapter_flux(file, "unit-clip-vision.safetensors", "none")


def test_the_ipadapter_flux_loader_lists_the_files_of_both_flux_ipadapter_packs(pack):
    paths = pack.folder_paths.get_folder_paths("ipadapter-flux")
    models_dir = pack.folder_paths.models_dir
    assert os.path.join(models_dir, "ipadapter-flux") in paths and os.path.join(models_dir, "xlabs", "ipadapters") in paths


def ipadapter_sd3_file(pack, tmp_path, monkeypatch, sd):
    folder = tmp_path / "ipadapter"
    folder.mkdir()
    torch.save(sd, folder / "ip-adapter.bin")
    monkeypatch.setattr(pack.folder_paths, "filename_list_cache", {})
    monkeypatch.setitem(pack.folder_paths.folder_names_and_paths, "ipadapter", ([str(folder)], pack.folder_paths.supported_pt_extensions))


def test_the_ipadapter_sd35_loader_says_which_file_is_not_an_ipadapter_sd35_model_before_it_loads_the_clip_vision(pack, core_loaders, tmp_path, monkeypatch):
    ipadapter_sd3_file(pack, tmp_path, monkeypatch, {"image_proj": {"proj.weight": torch.zeros(1)}, "ip_adapter": {"1.to_k_ip.weight": torch.zeros(1)}})
    with pytest.raises(Exception, match="ip-adapter.bin is not an IPAdapter SD3.5 model for SD3.5 Large"):
        pack.regional_adapters.load_ipadapter_sd3("ip-adapter.bin", SIGLIP, "none")
    assert core_loaders == []


def test_the_ipadapter_sd35_loader_says_which_clip_vision_does_not_fit_the_file(pack, tmp_path, monkeypatch):
    import nodes
    ipadapter_sd3_file(pack, tmp_path, monkeypatch, {"image_proj": {"time_embedding.linear_1.weight": torch.zeros(1)}, "ip_adapter": {"0.norm_ip.linear.weight": torch.zeros(1)}})

    class CLIPVisionLoader:
        def load_clip(self, clip_name):
            return (SimpleNamespace(model_type="clip_vision_model", image_size=224),)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "CLIPVisionLoader", CLIPVisionLoader)
    with pytest.raises(Exception, match="unit-clip-vision.safetensors is not the CLIP vision model of ip-adapter.bin: the InstantX SD3.5 file needs SigLIP so400m-patch14-384"):
        pack.regional_adapters.load_ipadapter_sd3("ip-adapter.bin", "unit-clip-vision.safetensors", "none")
