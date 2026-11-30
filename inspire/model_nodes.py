import nodes
import folder_paths
import os
import server
from .libs import utils
from . import backend_support
from .regional_adapters import InstantIDModels, adapter_families, is_ipadapter_sd3_file, load_adapter_models, load_native_ipadapter, load_pulid
from .regional_nodes import NativeIPAdapterPipe, adapter_pipes
from comfy import sdxl_clip
import logging


utils.add_folder_path_and_extensions("ipadapter", [os.path.join(folder_paths.models_dir, "ipadapter")], folder_paths.supported_pt_extensions)


model_preset = {
    # base
    "SD1.5":                ("ip-adapter_sd15",                 "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 Light v11":      ("ip-adapter_sd15_light_v11",       "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 Light":          ("ip-adapter_sd15_light",           "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 Plus":           ("ip-adapter-plus_sd15",            "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 Plus Face":      ("ip-adapter-plus-face_sd15",       "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 Full Face":      ("ip-adapter-full-face_sd15",       "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SD1.5 ViT-G":          ("ip-adapter_sd15_vit-G",           "CLIP-ViT-bigG-14-laion2B-39B-b160k", None, False),
    "SDXL":                 ("ip-adapter_sdxl",                 "CLIP-ViT-bigG-14-laion2B-39B-b160k", None, False),
    "SDXL ViT-H":           ("ip-adapter_sdxl_vit-h",           "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SDXL Plus ViT-H":      ("ip-adapter-plus_sdxl_vit-h",      "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SDXL Plus Face ViT-H": ("ip-adapter-plus-face_sdxl_vit-h", "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "Kolors Plus":          ("Kolors-IP-Adapter-Plus",          "clip-vit-large-patch14-336", None, False),

    # faceid
    "SD1.5 FaceID":                ("ip-adapter-faceid_sd15",                 "CLIP-ViT-H-14-laion2B-s32B-b79K", "ip-adapter-faceid_sd15_lora", True),
    "SD1.5 FaceID Plus v2":        ("ip-adapter-faceid-plusv2_sd15",          "CLIP-ViT-H-14-laion2B-s32B-b79K", "ip-adapter-faceid-plusv2_sd15_lora", True),
    "SD1.5 FaceID Plus":           ("ip-adapter-faceid-plus_sd15",            "CLIP-ViT-H-14-laion2B-s32B-b79K", "ip-adapter-faceid-plus_sd15_lora", True),
    "SD1.5 FaceID Portrait v11":   ("ip-adapter-faceid-portrait-v11_sd15",    "CLIP-ViT-H-14-laion2B-s32B-b79K", None, True),
    "SD1.5 FaceID Portrait":       ("ip-adapter-faceid-portrait_sd15",        "CLIP-ViT-H-14-laion2B-s32B-b79K", None, True),
    "SDXL FaceID":                 ("ip-adapter-faceid_sdxl",                 "CLIP-ViT-H-14-laion2B-s32B-b79K", "ip-adapter-faceid_sdxl_lora", True),
    "SDXL FaceID Plus v2":         ("ip-adapter-faceid-plusv2_sdxl",          "CLIP-ViT-H-14-laion2B-s32B-b79K", "ip-adapter-faceid-plusv2_sdxl_lora", True),
    "SDXL FaceID Portrait":        ("ip-adapter-faceid-portrait_sdxl",        "CLIP-ViT-H-14-laion2B-s32B-b79K", None, True),
    "SDXL FaceID Portrait unnorm": ("ip-adapter-faceid-portrait_sdxl_unnorm", "CLIP-ViT-H-14-laion2B-s32B-b79K", None, True),
    "Kolors FaceID Plus":          ("Kolors-IP-Adapter-FaceID-Plus",          "clip-vit-large-patch14-336", None, True),

    # composition
    "SD1.5 Plus Composition":      ("ip_plus_composition_sd15", "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    "SDXL Plus Composition":       ("ip_plus_composition_sdxl", "CLIP-ViT-H-14-laion2B-s32B-b79K", None, False),
    }

# The presets of the IP-Adapters that Inspire implements itself, after those of IPAdapter Plus: (family, IP-Adapter file, the folder
# it is looked up in, the folder its nodepack reads, the names of its CLIP vision model, of which the first found is taken).
native_presets = {
    "FLUX.1 InstantX":      ("IPAdapter FLUX", "ip-adapter", "ipadapter-flux", "ipadapter-flux", ("sigclip_vision_patch14_384",)),
    "FLUX.1 XLabs":         ("IPAdapter FLUX", "ip_adapter", "ipadapter-flux", "xlabs/ipadapters", ("clip_vision_l", "clip-vit-large-patch14")),
    "SD3.5 Large InstantX": ("IPAdapter SD3.5", "ip-adapter", "ipadapter", "ipadapter", ("sigclip_vision_patch14_384",)),
    }

# The mark of the FLUX.1 files in the list of the Manual helper. No file of models/ipadapter is listed under a name that ends so,
# as each name there ends with the extension of its file.
FLUX1_MARK = " (FLUX.1)"


def lookup_model(model_dir, name):
    if name is None:
        return None, "N/A"

    names = [(os.path.splitext(os.path.basename(x))[0], x) for x in folder_paths.get_filename_list(model_dir)]
    resolved_name = [y for x, y in names if x == name]

    if len(resolved_name) > 0:
        return resolved_name[0], "OK"
    else:
        logging.error(f"[Inspire Pack] IPAdapterModelHelper: The `{name}` model file does not exist in `{model_dir}` model dir.")
        return None, "FAIL"


def require_files(preset, files):
    """files: (kind, the names it may have, folder, lookup_model's result) of each file of the preset."""
    missing = [f"the {kind} {' or '.join(f'`{name}`' for name in names)} in `models/{folder}`" for kind, names, folder, ok in files if ok == "FAIL"]
    if missing:
        raise Exception(f"[Inspire Pack] IPAdapter Model Helper: the preset `{preset}` needs files that are not there: {', '.join(missing)}.")


class IPAdapterModelHelper:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (list(model_preset.keys()) + list(native_presets.keys()),
                           {"tooltip": "FLUX.1 InstantX, FLUX.1 XLabs and SD3.5 Large InstantX are the IP-Adapters for FLUX.1 and SD3.5 that Inspire implements itself; "
                                       "their pipe goes to Regional Adapter only. FLUX.1 InstantX: set end_at of Regional Adapter to 0.7, a later end_at lays vertical stripes over the picture."}),
                "lora_strength_model": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "lora_strength_clip": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "insightface_provider": (["CPU", "CUDA", "ROCM"], ),
                "cache_mode": (["insightface only", "clip_vision only", "all", "none"], {"default": "insightface only"}),
            },
            "optional": {
                "clip": ("CLIP",),
                "insightface_model_name": (['buffalo_l', 'antelopev2'],),
            },
            "hidden": {"unique_id": "UNIQUE_ID"}
        }

    RETURN_TYPES = ("IPADAPTER_PIPE", "IPADAPTER", "CLIP_VISION", "INSIGHTFACE", "MODEL", "CLIP", "STRING", "STRING")
    RETURN_NAMES = ("IPADAPTER_PIPE", "IPADAPTER", "CLIP_VISION", "INSIGHTFACE", "MODEL", "CLIP", "insightface_cache_key", "clip_vision_cache_key")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/models"

    def doit(self, model, preset, lora_strength_model, lora_strength_clip, insightface_provider, clip=None, cache_mode="none", unique_id=None, insightface_model_name='buffalo_l'):
        if preset in native_presets:
            return self.load_native(model, clip, preset, cache_mode, unique_id)

        if 'IPAdapter' not in nodes.NODE_CLASS_MAPPINGS:
            utils.try_install_custom_node('https://github.com/cubiq/ComfyUI_IPAdapter_plus',
                                          "To use 'IPAdapterModelHelper' node, 'ComfyUI IPAdapter Plus' extension is required.")
            raise Exception("[ERROR] To use IPAdapterModelHelper, you need to install 'ComfyUI IPAdapter Plus'")

        is_sdxl_preset = 'SDXL' in preset
        if clip is not None:
            is_sdxl_model = isinstance(clip.tokenizer, sdxl_clip.SDXLTokenizer)
        else:
            is_sdxl_model = False

        if is_sdxl_preset != is_sdxl_model:
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 1, "label": "IPADAPTER (fail)"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 2, "label": "CLIP_VISION (fail)"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 3, "label": "INSIGHTFACE (fail)"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 4, "label": "MODEL (fail)"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 5, "label": "CLIP (fail)"})
            logging.error("[Inspire Pack] IPAdapterModelHelper: You cannot mix SDXL and SD1.5 in the checkpoint and IPAdapter.")
            raise Exception("[ERROR] You cannot mix SDXL and SD1.5 in the checkpoint and IPAdapter.")

        ipadapter_name, clipvision_name, lora_name, is_insightface = model_preset[preset]

        ipadapter, ok1 = lookup_model("ipadapter", ipadapter_name)
        clipvision, ok2 = lookup_model("clip_vision", clipvision_name)
        lora, ok3 = lookup_model("loras", lora_name)

        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 1, "label": "IPADAPTER" if ok1 == "OK" else f"IPADAPTER ({ok1})"})
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 2, "label": "CLIP_VISION" if ok2 == "OK" else f"CLIP_VISION ({ok2})"})

        if ok3 == "FAIL":
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 4, "label": "MODEL (fail)"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 5, "label": "CLIP (fail)"})
        else:
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 4, "label": "MODEL"})
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 5, "label": "CLIP"})

        require_files(preset, (("IPAdapter model", (ipadapter_name,), "ipadapter", ok1), ("CLIP vision model", (clipvision_name,), "clip_vision", ok2),
                               ("LoRA", (lora_name,), "loras", ok3)))

        return self.load_models(model, clip, ipadapter, clipvision, lora, is_insightface, lora_strength_model, lora_strength_clip, insightface_provider, cache_mode, unique_id, insightface_model_name)

    @staticmethod
    def load_native(model, clip, preset, cache_mode, unique_id):
        """A FLUX.1 or SD3.5 preset: no IPAdapter Plus model, LoRA or InsightFace, and `model` and `clip` as they came in."""
        family, ipadapter_name, folder, pack_folder, clipvision_names = native_presets[preset]
        ipadapter, ok1 = lookup_model(folder, ipadapter_name)
        found = {os.path.splitext(os.path.basename(x))[0] for x in folder_paths.get_filename_list("clip_vision")}
        clipvision, ok2 = lookup_model("clip_vision", next((name for name in clipvision_names if name in found), clipvision_names[0]))

        IPAdapterModelHelper.native_labels(unique_id, ok2)
        require_files(preset, (("IP-Adapter", (ipadapter_name,), pack_folder, ok1), ("CLIP vision model", clipvision_names, "clip_vision", ok2)))
        return IPAdapterModelHelper.load_native_files(model, clip, family, ipadapter, clipvision, cache_mode)

    @staticmethod
    def native_labels(unique_id, clipvision_ok):
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 1, "label": "IPADAPTER (N/A)"})
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 2, "label": "CLIP_VISION" if clipvision_ok == "OK" else f"CLIP_VISION ({clipvision_ok})"})
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 3, "label": "INSIGHTFACE (N/A)"})
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 4, "label": "MODEL"})
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 5, "label": "CLIP"})

    @staticmethod
    def load_native_files(model, clip, family, ipadapter, clipvision, cache_mode):
        pipe = load_native_ipadapter(family, ipadapter, clipvision, cache_mode)
        ccache_key = clipvision if cache_mode in ["clip_vision only", "all"] else ""
        return NativeIPAdapterPipe(pipe, model, pipe.clip_vision), None, pipe.clip_vision, None, model, clip, "", ccache_key

    @staticmethod
    def load_models(model, clip, ipadapter, clipvision, lora, is_insightface, lora_strength_model, lora_strength_clip, insightface_provider, cache_mode, unique_id, insightface_model_name):
        if ipadapter is not None:
            ipadapter = nodes.NODE_CLASS_MAPPINGS["IPAdapterModelLoader"]().load_ipadapter_model(ipadapter_file=ipadapter)[0]

        ccache_key = ""
        if clipvision is not None:
            if cache_mode in ["clip_vision only", "all"]:
                ccache_key = clipvision
                if ccache_key not in backend_support.cache:
                    backend_support.update_cache(ccache_key, "clipvision", (False, nodes.CLIPVisionLoader().load_clip(clip_name=clipvision)[0]))
                _, (_, clipvision) = backend_support.cache[ccache_key]
            else:
                clipvision = nodes.CLIPVisionLoader().load_clip(clip_name=clipvision)[0]

        if lora is not None:
            model, clip = nodes.LoraLoader().load_lora(model=model, clip=clip, lora_name=lora, strength_model=lora_strength_model, strength_clip=lora_strength_clip)

            def f(x):
                return nodes.LoraLoader().load_lora(model=x, clip=clip, lora_name=lora, strength_model=lora_strength_model, strength_clip=lora_strength_clip)
            lora_loader = f
        else:
            def f(x):
                return x
            lora_loader = f

        if 'IPAdapterInsightFaceLoader' in nodes.NODE_CLASS_MAPPINGS:
            insight_face_loader = nodes.NODE_CLASS_MAPPINGS['IPAdapterInsightFaceLoader']().load_insightface
        else:
            logging.warning("'ComfyUI IPAdapter Plus' extension is either too outdated or not installed.")
            insight_face_loader = None

        icache_key = ""
        if is_insightface:
            if insight_face_loader is None:
                raise Exception("[ERROR] 'ComfyUI IPAdapter Plus' extension is either too outdated or not installed.")

            if cache_mode in ["insightface only", "all"]:
                icache_key = 'insightface-' + insightface_model_name + '-' + insightface_provider
                if icache_key not in backend_support.cache:
                    backend_support.update_cache(icache_key, "insightface", (False, insight_face_loader(provider=insightface_provider, model_name=insightface_model_name)[0]))
                _, (_, insightface) = backend_support.cache[icache_key]
            else:
                insightface = insight_face_loader(provider=insightface_provider, model_name=insightface_model_name)[0]

            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 3, "label": "INSIGHTFACE"})
        else:
            insightface = None
            server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 3, "label": "INSIGHTFACE (N/A)"})

        pipe = ipadapter, model, clipvision, insightface, lora_loader
        return pipe, ipadapter, clipvision, insightface, model, clip, icache_key, ccache_key


class IPAdapterModelHelperManual(IPAdapterModelHelper):
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "ipadapter_model": (folder_paths.get_filename_list("ipadapter") + [name + FLUX1_MARK for name in folder_paths.get_filename_list("ipadapter-flux")],
                                    {"tooltip": "The files marked (FLUX.1), of models/ipadapter-flux and models/xlabs/ipadapters, and the InstantX file for SD3.5 Large are "
                                                "the IP-Adapters that Inspire implements itself; their pipe goes to Regional Adapter only. The InstantX file for FLUX.1: "
                                                "set end_at of Regional Adapter to 0.7, a later end_at lays vertical stripes over the picture."}),
                "clip_vision_model": (folder_paths.get_filename_list("clip_vision"),),
                "lora_model": (["None"] + folder_paths.get_filename_list("loras"),),
                "is_insightface": ("BOOLEAN", {"default": False}),
                "lora_strength_model": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "lora_strength_clip": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "insightface_provider": (["CPU", "CUDA", "ROCM"], ),
                "cache_mode": (["insightface only", "clip_vision only", "all", "none"], {"default": "insightface only"}),
            },
            "optional": {
                "clip": ("CLIP",),
                "insightface_model_name": (['buffalo_l', 'antelopev2'],),
            },
            "hidden": {"unique_id": "UNIQUE_ID"}
        }

    def doit(self, model, ipadapter_model, clip_vision_model, lora_model, is_insightface, lora_strength_model, lora_strength_clip, insightface_provider, clip=None, cache_mode="none", unique_id=None, insightface_model_name='buffalo_l'):
        lora = None if lora_model == "None" else lora_model
        family = "IPAdapter FLUX" if ipadapter_model.endswith(FLUX1_MARK) else "IPAdapter SD3.5" if is_ipadapter_sd3_file(ipadapter_model) else None
        if family is not None:
            self.native_labels(unique_id, "OK")
            if lora is not None:
                model, clip = nodes.LoraLoader().load_lora(model=model, clip=clip, lora_name=lora, strength_model=lora_strength_model, strength_clip=lora_strength_clip)
            return self.load_native_files(model, clip, family, ipadapter_model.removesuffix(FLUX1_MARK), clip_vision_model, cache_mode)

        if 'IPAdapter' not in nodes.NODE_CLASS_MAPPINGS:
            utils.try_install_custom_node('https://github.com/cubiq/ComfyUI_IPAdapter_plus',
                                          "To use 'IPAdapterModelHelper' node, 'ComfyUI IPAdapter Plus' extension is required.")
            raise Exception("[ERROR] To use IPAdapterModelHelper, you need to install 'ComfyUI IPAdapter Plus'")

        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 1, "label": "IPADAPTER"})
        return self.load_models(model, clip, ipadapter_model, clip_vision_model, lora, is_insightface, lora_strength_model, lora_strength_clip, insightface_provider, cache_mode, unique_id, insightface_model_name)


class PulidModelHelper:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "pulid_file": (folder_paths.get_filename_list("pulid"), {"tooltip": "A PuLID model for SDXL or for FLUX.1."}),
                "provider": (["CPU", "CUDA", "ROCM"],),
                "cache_mode": (list(adapter_families["PuLID"]["cache_modes"]),),
            },
            "hidden": {"unique_id": "UNIQUE_ID"}
        }

    RETURN_TYPES = (adapter_pipes["PuLID"], "PULID", "EVA_CLIP", "FACEANALYSIS")
    RETURN_NAMES = ("pulid_pipe", "pulid", "eva_clip", "face_analysis")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/models"

    @staticmethod
    def doit(pulid_file, provider, cache_mode, unique_id=None):
        kind, pipe = load_pulid(pulid_file, provider, cache_mode)
        pulid = pipe.pulid.model if kind == "PuLID" else None
        server.PromptServer.instance.send_sync("inspire-node-output-label", {"node_id": unique_id, "output_idx": 1, "label": "PULID" if pulid else "PULID (N/A)"})
        return pipe, pulid, pipe.eva_clip.model, pipe.face_analysis


class InstantIDModelHelper:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "instantid_file": (folder_paths.get_filename_list("instantid"),),
                "control_net_name": (folder_paths.get_filename_list("controlnet"),),
                "provider": (["CPU", "CUDA", "ROCM", "CoreML"],),
                "cache_mode": (list(adapter_families["InstantID"]["cache_modes"]),),
            },
        }

    RETURN_TYPES = (adapter_pipes["InstantID"], "INSTANTID", "FACEANALYSIS", "CONTROL_NET")
    RETURN_NAMES = ("instantid_pipe", "instantid", "insightface", "control_net")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/models"

    @staticmethod
    def doit(instantid_file, control_net_name, provider, cache_mode):
        instantid, insightface, control_net = load_adapter_models("InstantID", cache_mode, instantid_file=instantid_file, control_net_name=control_net_name, provider=provider)
        return InstantIDModels(instantid, insightface, control_net), instantid, insightface, control_net


NODE_CLASS_MAPPINGS = {
    "IPAdapterModelHelper //Inspire": IPAdapterModelHelper,
    "IPAdapterModelHelperManual //Inspire": IPAdapterModelHelperManual,
    "PulidModelHelper //Inspire": PulidModelHelper,
    "InstantIDModelHelper //Inspire": InstantIDModelHelper,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "IPAdapterModelHelper //Inspire": "IPAdapter Model Helper (Inspire)",
    "IPAdapterModelHelperManual //Inspire": "IPAdapter Model Helper [Manual] (Inspire)",
    "PulidModelHelper //Inspire": "PuLID Model Helper (Inspire)",
    "InstantIDModelHelper //Inspire": "InstantID Model Helper (Inspire)",
}
