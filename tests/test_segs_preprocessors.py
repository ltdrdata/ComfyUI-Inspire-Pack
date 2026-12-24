import inspect
import os
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web

AUX_URL = "https://github.com/Fannovel16/comfyui_controlnet_aux"
OUTPUT = torch.zeros(1, 8, 8, 3)

AUX_NODES = {
    "DSINE-NormalMapPreprocessor": lambda image, fov=60.0, iterations=5, resolution=512: None,
    "BAE-NormalMapPreprocessor": lambda image, resolution=512: None,
    "Metric3D-NormalMapPreprocessor": lambda image, backbone="vit-small", fx=1000, fy=1000, resolution=512: None,
    "DepthAnythingPreprocessor": lambda image, ckpt_name="depth_anything_vitl14.pth", resolution=512: None,
    "DepthAnythingV2Preprocessor": lambda image, ckpt_name="depth_anything_v2_vitl.pth", resolution=512: None,
    "Zoe-DepthMapPreprocessor": lambda image, resolution=512: None,
}
V1_FILES = ["depth_anything_vitl14.pth", "depth_anything_vitb14.pth", "depth_anything_vits14.pth"]
V2_FILES = ["depth_anything_v2_vitl.pth", "depth_anything_v2_vitb.pth", "depth_anything_v2_vits.pth"]


def stand_in(name, signature, calls):
    class Preprocessor:
        def execute(self, *args, **kwargs):
            bound = inspect.signature(signature).bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            del arguments["image"]
            calls.append((name, arguments))
            return (OUTPUT,)
    return Preprocessor


@pytest.fixture
def aux(monkeypatch):
    import nodes
    calls = []
    for name, signature in AUX_NODES.items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, stand_in(name, signature, calls))
    return calls


def picture():
    return torch.rand(1, 100, 150, 3)


def seg_mask():
    return torch.ones(1, 100, 150)


@pytest.mark.parametrize("model_type,node,arguments", [
    ("DSINE", "DSINE-NormalMapPreprocessor", {"fov": 30.0, "iterations": 7}),
    ("BAE", "BAE-NormalMapPreprocessor", {}),
    ("Metric3D", "Metric3D-NormalMapPreprocessor", {"backbone": "vit-large", "fx": 800, "fy": 600}),
])
def test_normal_map_runs_the_node_of_its_model_with_the_widgets_of_that_model(pack, run, aux, model_type, node, arguments):
    widgets = {"fov (DSINE)": [30.0], "iterations (DSINE)": [7], "backbone (Metric3D)": ["vit-large"], "fx (Metric3D)": [800], "fy (Metric3D)": [600]}
    [[preprocessor]] = run(pack.segs_support.NormalMap_Preprocessor_Provider_for_SEGS, model_type=[model_type], **widgets)
    assert preprocessor.apply(picture()) is OUTPUT
    assert aux == [(node, {**arguments, "resolution": 128})]


def test_normal_map_widgets_left_out_of_a_prompt_take_their_defaults(pack, run, aux):
    [[preprocessor]] = run(pack.segs_support.NormalMap_Preprocessor_Provider_for_SEGS, model_type=["Metric3D"])
    preprocessor.apply(picture())
    assert aux == [("Metric3D-NormalMapPreprocessor", {"backbone": "vit-small", "fx": 1000, "fy": 1000, "resolution": 128})]


def test_depth_anything_offers_the_files_of_both_versions(pack):
    files, _ = pack.segs_support.DepthAnything_Preprocessor_Provider_for_SEGS.INPUT_TYPES()["required"]["ckpt_name"]
    assert sorted(files) == sorted(V1_FILES + V2_FILES)


def test_depth_anything_takes_the_version_from_the_file_unless_one_is_chosen(pack):
    versions, options = pack.segs_support.DepthAnything_Preprocessor_Provider_for_SEGS.INPUT_TYPES()["required"]["version"]
    assert versions == ["auto", "v1", "v2"] and options["default"] == "auto"


@pytest.mark.parametrize("ckpt_name,node", [(name, "DepthAnythingPreprocessor") for name in V1_FILES]
                         + [(name, "DepthAnythingV2Preprocessor") for name in V2_FILES])
def test_depth_anything_on_auto_runs_the_node_of_the_version_its_file_belongs_to(pack, run, aux, caplog, ckpt_name, node):
    [[preprocessor]] = run(pack.segs_support.DepthAnything_Preprocessor_Provider_for_SEGS, version=["auto"], ckpt_name=[ckpt_name])
    assert preprocessor.apply(picture()) is OUTPUT
    assert aux == [(node, {"ckpt_name": ckpt_name, "resolution": 128})]
    assert not caplog.records


@pytest.mark.parametrize("version,ckpt_name,node", [
    ("v1", "depth_anything_v2_vitl.pth", "DepthAnythingPreprocessor"),
    ("v2", "depth_anything_vitl14.pth", "DepthAnythingV2Preprocessor"),
    ("v1", "renamed.pth", "DepthAnythingPreprocessor"),
])
def test_depth_anything_runs_the_node_of_a_chosen_version_whatever_the_file_is_called(pack, run, aux, caplog, version, ckpt_name, node):
    [[preprocessor]] = run(pack.segs_support.DepthAnything_Preprocessor_Provider_for_SEGS, version=[version], ckpt_name=[ckpt_name])
    preprocessor.apply(picture())
    assert aux == [(node, {"ckpt_name": ckpt_name, "resolution": 128})]
    assert not caplog.records


def test_depth_anything_on_auto_warns_about_a_file_whose_name_tells_no_version_and_runs_v2(pack, run, aux, caplog):
    [[preprocessor]] = run(pack.segs_support.DepthAnything_Preprocessor_Provider_for_SEGS, version=["auto"], ckpt_name=["renamed.pth"])
    assert [record.levelname for record in caplog.records] == ["WARNING"] and "renamed.pth" in caplog.text
    preprocessor.apply(picture())
    assert aux == [("DepthAnythingV2Preprocessor", {"ckpt_name": "renamed.pth", "resolution": 128})]


def test_zoe_is_offered_by_its_name_and_runs_the_zoe_node_at_the_short_side_rounded_up_to_a_multiple_of_64(pack, run, aux):
    key = "Zoe_DepthMap_Preprocessor_Provider_for_SEGS //Inspire"
    assert pack.display_names[key] == "Zoe Depth Map Preprocessor Provider (SEGS)"
    [[preprocessor]] = run(pack.mappings[key])
    # the Impact Pack passes the crop and the mask of the SEG
    assert preprocessor.apply(picture(), seg_mask()) is OUTPUT
    assert aux == [("Zoe-DepthMapPreprocessor", {"resolution": 128})]


@pytest.mark.parametrize("provider,inputs", [
    ("NormalMap_Preprocessor_Provider_for_SEGS", {"model_type": ["DSINE"]}),
    ("NormalMap_Preprocessor_Provider_for_SEGS", {"model_type": ["BAE"]}),
    ("NormalMap_Preprocessor_Provider_for_SEGS", {"model_type": ["Metric3D"]}),
    ("DepthAnything_Preprocessor_Provider_for_SEGS", {"version": ["auto"], "ckpt_name": ["depth_anything_vitl14.pth"]}),
    ("DepthAnything_Preprocessor_Provider_for_SEGS", {"version": ["auto"], "ckpt_name": ["depth_anything_v2_vitl.pth"]}),
    ("Zoe_DepthMap_Preprocessor_Provider_for_SEGS", {}),
])
def test_without_controlnet_aux_the_preprocessor_asks_to_install_it_and_stops(pack, run, monkeypatch, provider, inputs):
    import nodes
    for name in AUX_NODES:
        monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, name, raising=False)
    asked = []
    monkeypatch.setattr(pack.utils, "try_install_custom_node", lambda url, msg: asked.append(url))
    [[preprocessor]] = run(pack.mappings[provider + " //Inspire"], **inputs)
    with pytest.raises(Exception, match="ControlNet Auxiliary Preprocessors"):
        preprocessor.apply(picture(), seg_mask())
    assert asked == [AUX_URL]


FACEMESH_SEGS = ((100, 150), [])
DETECTOR_WIDGETS = {"max_faces": [10], "face": [True], "mouth": [False], "left_eyebrow": [False], "left_eye": [False],
                    "left_pupil": [False], "right_eyebrow": [False], "right_eye": [False], "right_pupil": [False]}


@pytest.fixture
def facemesh(monkeypatch):
    import nodes
    calls = []

    class Preprocessor:
        def detect(self, image, max_faces=10, min_confidence=0.5, resolution=512):
            calls.append(("MediaPipe-FaceMeshPreprocessor", {"max_faces": max_faces, "min_confidence": min_confidence, "resolution": resolution}))
            return (image,)

    class ToSEGS:
        def doit(self, image, crop_factor, bbox_fill, crop_min_size, drop_size, dilation, face, mouth,
                 left_eyebrow, left_eye, left_pupil, right_eyebrow, right_eye, right_pupil):
            calls.append(("MediaPipeFaceMeshToSEGS", {"crop_factor": crop_factor, "bbox_fill": bbox_fill, "crop_min_size": crop_min_size,
                                                      "drop_size": drop_size, "dilation": dilation, "face": face}))
            return (FACEMESH_SEGS,)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "MediaPipe-FaceMeshPreprocessor", Preprocessor)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "MediaPipeFaceMeshToSEGS", ToSEGS)
    return calls


@pytest.mark.parametrize("index,bbox_fill", [(0, True), (1, False)])
def test_the_mediapipe_detector_detects_with_the_detailer_hook_the_detector_segs_nodes_pass_in_its_place(pack, run, facemesh, index, bbox_fill):
    detectors = [detector for [detector] in run(pack.segs_support.MediaPipeFaceMeshDetectorProvider, **DETECTOR_WIDGETS)]
    # BBOX Detector (SEGS) and SEGM Detector (SEGS) of the Impact Pack pass detailer_hook as the sixth argument
    assert detectors[index].detect(picture(), 0.5, 10, 3.0, 10, None) is FACEMESH_SEGS
    assert facemesh == [("MediaPipe-FaceMeshPreprocessor", {"max_faces": 10, "min_confidence": 0.5, "resolution": 128}),
                        ("MediaPipeFaceMeshToSEGS", {"crop_factor": 3.0, "bbox_fill": bbox_fill, "crop_min_size": None,
                                                     "drop_size": 10, "dilation": 10, "face": True})]


def test_the_mediapipe_detector_asks_for_a_newer_impact_pack_for_a_detailer_hook_it_cannot_apply(pack, run, facemesh, monkeypatch):
    import nodes
    monkeypatch.delitem(nodes.NODE_CLASS_MAPPINGS, "ImpactSEGSApplyCropRegionHook", raising=False)
    [[detector], _] = run(pack.segs_support.MediaPipeFaceMeshDetectorProvider, **DETECTOR_WIDGETS)
    with pytest.raises(Exception, match="update 'ComfyUI-Impact-Pack' to V9.4 or later"):
        detector.detect(picture(), 0.5, 10, 3.0, 10, object())


@pytest.fixture
def impact_detection(pack, monkeypatch):
    """The SEGS code and the detailer hooks of the Impact Pack at INSPIRE_IMPACT_ROOT, and a face mesh preprocessor that draws one
    face of 40 x 20 pixels in the face colour of MediaPipe."""
    import nodes
    impact_root = os.environ.get("INSPIRE_IMPACT_ROOT")
    if not impact_root:
        pytest.skip("Set INSPIRE_IMPACT_ROOT to an Impact Pack checkout to run the detector with its SEGS nodes and hooks.")
    monkeypatch.syspath_prepend(os.path.join(impact_root, "modules"))
    # the Impact Pack adds its routes to the server when it is imported: give it a server of its own, not the one of this pack's routes
    monkeypatch.setattr(pack.server.PromptServer, "instance", type(pack.prompt_server)(web.RouteTableDef(), []))
    from impact import core, hooks, segs_nodes

    face = torch.zeros(1, 128, 160, 3)
    face[0, 34:54, 60:100] = torch.tensor([0x0A, 0xC8, 0x0A]) / 255.0

    class Preprocessor:
        def detect(self, image, max_faces=10, min_confidence=0.5, resolution=512):
            return (face,)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "MediaPipe-FaceMeshPreprocessor", Preprocessor)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "MediaPipeFaceMeshToSEGS", segs_nodes.MediaPipeFaceMeshToSEGS)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ImpactSEGSApplyCropRegionHook", segs_nodes.SEGSApplyCropRegionHook)
    return SimpleNamespace(core=core, hooks=hooks, mask=face[..., 1] == 0xC8 / 255.0)


@pytest.mark.parametrize("hook", ["CropRegionEqualMarginHook", "CropRegionXYFactorDetailerHook", "SEGSRoundCornersDetailerHook", "SEGSLabelFilterDetailerHook"])
@pytest.mark.parametrize("index,bbox_fill", [(0, True), (1, False)])
def test_the_mediapipe_detector_applies_a_detailer_hook_as_the_detectors_of_the_impact_pack_do(pack, run, impact_detection, hook, index, bbox_fill):
    detailer_hook = {"CropRegionEqualMarginHook": lambda hooks: hooks.CropRegionEqualMarginHook(),
                     "CropRegionXYFactorDetailerHook": lambda hooks: hooks.CropRegionXYFactorDetailerHook(1.5, 4.0),
                     "SEGSRoundCornersDetailerHook": lambda hooks: hooks.SEGSRoundCornersDetailerHook(6),
                     "SEGSLabelFilterDetailerHook": lambda hooks: hooks.SEGSLabelFilterDetailerHook("mouth")}[hook](impact_detection.hooks)
    detectors = [detector for [detector] in run(pack.segs_support.MediaPipeFaceMeshDetectorProvider, **DETECTOR_WIDGETS)]
    shape, segs = detectors[index].detect(torch.rand(1, 128, 160, 3), 0.5, 0, 3.0, 10, detailer_hook)
    expected_shape, expected = detailer_hook.post_detection(impact_detection.core.mask_to_segs(impact_detection.mask.numpy().astype("float32"), False, 3.0, bbox_fill, 10,
                                                                                               "face", detailer_hook=detailer_hook))
    assert shape == expected_shape == (128, 160)
    assert [(list(seg.crop_region), seg.bbox, seg.label) for seg in segs] == [(list(seg.crop_region), seg.bbox, seg.label) for seg in expected]
    assert all((seg.cropped_mask == other.cropped_mask).all() for seg, other in zip(segs, expected))
    assert len(expected) == (0 if hook == "SEGSLabelFilterDetailerHook" else 1)
