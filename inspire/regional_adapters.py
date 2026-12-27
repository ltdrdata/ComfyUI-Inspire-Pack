# The adapter families of Regional Adapter other than IPAdapter Plus: what each loads, how, the pipe of each, which makes the entries
# of its family, and the options nodes of the families that have settings of their own.
# Ported code, modified for ComfyUI's patch mechanisms; the licenses and notices of its sources are in THIRD_PARTY_NOTICES.md.
# append_tokens grows the attention mask as StyleModelApply does: ComfyUI nodes.py (a20552b, GPL-3.0).
# IDFormer, PerceiverAttention, PulidFluxBlock and token_mask: ComfyUI_PuLID_Flux_ll encoders_flux.py, PulidFluxHook.py, pulidflux.py (7c7362b, Apache-2.0).
# id_embedding, pulid_embeds, IDEncoder, PulidSDXL, PulidApplication, PulidAttention and pulid_attention: ApplyPulid, PulidModel, Attn2Replace and
# pulid_attention of PuLID_ComfyUI pulid.py and IDEncoder of encoders.py (1.0.1, Apache-2.0).
# EvaVisionTower, EvaBlock, EvaAttention and eva_rope: EVAVisionTransformer and VisionRotaryEmbeddingFast of EVA-CLIP (baaivision/EVA, MIT,
# adapted there from BEiT, MIT), eva_clip/eva_vit_model.py and rope.py of PuLID_ComfyUI (1.0.1).
# InstantXIPAdapter and the IP attention of IPAdapterFluxQuery: ComfyUI-IPAdapter-Flux ipadapter_flux.py, attention_processor.py, flux/layers.py (eef22b6, Apache-2.0).
# SiglipPoolingHead: SiglipMultiheadAttentionPoolingHead of transformers (4.57.6, Apache-2.0).
# XLabsIPAdapter and IPAdapterFluxBlockOutput: x-flux-comfyui layers.py, nodes.py (0032855, Apache-2.0).
# TimeResampler, IPAttnProcessor and the IP attention of IPSD3Block: ComfyUI-InstantX-IPAdapter-SD3 models/resampler.py, models/jointblock.py, nodes.py (9f9a9a8, Apache-2.0).
# TimePerceiverAttention and feed_forward: OpenFlamingo open_flamingo/src/helpers.py (MIT), through that resampler.
import logging
import math
import os

import comfy.ldm.common_dit
import comfy.ldm.flux.model
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.patcher_extension
import comfy.utils
import folder_paths
import huggingface_hub
import nodes
import numpy as np
import safetensors
import torch
import torchvision.transforms.functional as TF
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.modules.diffusionmodules.mmdit import MMDiT, RMSNorm
from comfy.ldm.modules.diffusionmodules.util import timestep_embedding
from PIL import Image

from . import backend_support
from .libs import utils
from .regional_nodes import RegionalAdapter, adapter_pipes, own_replace_patches, require_image

try:
    from facexlib.parsing import init_parsing_model
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    from insightface.app import FaceAnalysis
except ImportError:  # requirements.txt names neither; load_pulid asks for them
    init_parsing_model = FaceRestoreHelper = FaceAnalysis = None


def load_pulid_sdxl(pulid_file):
    return patcher(pulid_sdxl_model(pulid_file))


def load_eva_clip():
    return patcher(eva_clip_model())


def load_insightface(provider):
    model = FaceAnalysis(name="antelopev2", root=os.path.join(folder_paths.models_dir, "insightface"), providers=[provider + "ExecutionProvider"])
    model.prepare(ctx_id=0, det_size=(640, 640))
    return model


# The node packs of the adapter families: the pack to ask for when a loader is missing (none for the core loaders), the
# model folder it reads, and the loaders whose models load_adapter_models returns, in order, as (node, function, inputs,
# cache name, cache key), or (Inspire's loader, None, ...). cache_modes maps each choice of the helper's cache_mode to the
# cache names it keeps in the backend cache.
adapter_families = {
    "PuLID": {
        "folder": "pulid",
        "loaders": [(load_pulid_sdxl, None, ["pulid_file"], None, None),
                    (load_eva_clip, None, [], "eva_clip", "pulid-eva_clip"),
                    (load_insightface, None, ["provider"], "insightface", "insightface-antelopev2-{provider}")],
        "cache_modes": {"insightface only": ["insightface"], "eva_clip only": ["eva_clip"], "all": ["insightface", "eva_clip"], "none": []},
    },
    "InstantID": {
        "pack": ("ComfyUI InstantID", "https://github.com/cubiq/ComfyUI_InstantID"),
        "folder": "instantid",
        "loaders": [("InstantIDModelLoader", "load_model", ["instantid_file"], None, None),
                    ("InstantIDFaceAnalysis", "load_insight_face", ["provider"], "insightface", "insightface-antelopev2-{provider}"),
                    ("ControlNetLoader", "load_controlnet", ["control_net_name"], None, None)],
        "cache_modes": {"insightface only": ["insightface"], "none": []},
    },
    "Redux": {
        "folder": "style_models",
        "loaders": [("StyleModelLoader", "load_style_model", ["style_model_name"], None, None),
                    ("CLIPVisionLoader", "load_clip", ["clip_name"], "clipvision", "{clip_name}")],
        "cache_modes": {"clip_vision only": ["clipvision"], "none": []},
    },
    "PuLID FLUX": {
        "folder": "pulid",
        "loaders": [(load_eva_clip, None, [], "eva_clip", "pulid-eva_clip"),
                    (load_insightface, None, ["provider"], "insightface", "insightface-antelopev2-{provider}")],
        "cache_modes": {"insightface only": ["insightface"], "eva_clip only": ["eva_clip"], "all": ["insightface", "eva_clip"], "none": []},
    },
    "IPAdapter FLUX": {
        "folder": "ipadapter-flux",
        "loaders": [("CLIPVisionLoader", "load_clip", ["clip_name"], "clipvision", "{clip_name}")],
        "cache_modes": {"insightface only": [], "clip_vision only": ["clipvision"], "all": ["clipvision"], "none": []},
    },
    "IPAdapter SD3.5": {
        "folder": "ipadapter",
        "loaders": [("CLIPVisionLoader", "load_clip", ["clip_name"], "clipvision", "{clip_name}")],
        "cache_modes": {"insightface only": [], "clip_vision only": ["clipvision"], "all": ["clipvision"], "none": []},
    },
}

for family in adapter_families.values():
    utils.add_folder_path_and_extensions(family["folder"], [os.path.join(folder_paths.models_dir, family["folder"])], folder_paths.supported_pt_extensions)


# x-flux-comfyui keeps its IP-Adapters in models/xlabs/ipadapters
folder_paths.add_model_folder_path("ipadapter-flux", os.path.join(folder_paths.models_dir, "xlabs", "ipadapters"))


def load_adapter_models(family_name, cache_mode, **inputs):
    family = adapter_families[family_name]
    if any(function is not None and loader not in nodes.NODE_CLASS_MAPPINGS for loader, function, *_ in family["loaders"]):
        pack, url = family["pack"]
        utils.try_install_custom_node(url, f"To use {family_name}, '{pack}' extension is required.")
        raise Exception(f"[ERROR] To use {family_name}, you need to install '{pack}'")

    models = []
    for loader, function, names, cache_name, cache_key in family["loaders"]:
        def load():
            args = {name: inputs[name] for name in names}
            return loader(**args) if function is None else getattr(nodes.NODE_CLASS_MAPPINGS[loader](), function)(**args)[0]

        if cache_name in family["cache_modes"][cache_mode]:
            key = cache_key.format(**inputs)
            if key not in backend_support.cache:
                backend_support.update_cache(key, cache_name, (False, load()))
            _, (_, model) = backend_support.cache[key]
        else:
            model = load()
        models.append(model)

    return tuple(models)


def require_face(family, face_analysis, image, stop):
    """Stops when no picture of `image` shows a face at the detector sizes the family's pack tries: 640 down to `stop`, in steps of 64."""
    for picture in image.mul(255).clamp(0, 255).byte().cpu()[..., [2, 1, 0]].numpy():
        for size in range(640, stop, -64):
            face_analysis.det_model.input_size = (size, size)
            if face_analysis.get(picture):
                return
    raise Exception(f"[Inspire Pack] Regional Adapter ({family}): no face was found in the reference image.")


def first_picture(family, image):
    if image.shape[0] > 1:
        logging.warning(f"[Inspire Pack] Regional Adapter ({family}): only the first of the {image.shape[0]} pictures of `image` is used.")


# method of Apply PuLID: (zero tokens appended to the face tokens, ortho, ortho_v2)
PULID_METHODS = {"fidelity": (8, False, True), "style": (16, True, False), "neutral": (0, False, False)}


class PulidModels:
    """The PULID_PIPE of an SDXL file: the PuLID model and EVA-CLIP in ModelPatchers, the face analysis and the `method` of Apply PuLID."""
    def __init__(self, pulid, eva_clip, face_analysis, method="fidelity"):
        self.pulid = pulid
        self.eva_clip = eva_clip
        self.face_analysis = face_analysis
        self.method = method

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("PuLID", image)
        require_face("PuLID", self.face_analysis, image, 256)
        embeds = pulid_embeds(self, image)
        if embeds is None:
            logging.warning("[Inspire Pack] Regional Adapter (PuLID): facexlib found no face to align in the reference image; the model is left as it is.")
            return RegionalAdapter(mask)

        def apply_model(model, mask):
            return apply_pulid_sdxl(model, self.pulid, *embeds, weight, start_at, end_at, self.method, mask_batch(mask))

        return RegionalAdapter(mask, apply_model=apply_model)


def keypoints_picture(image, mask):
    """The first reference on a black picture of the mask's size, fitted to the mask's bounding box, centred across it
    and with its centre at a third of its height."""
    mask = mask.reshape(-1, *mask.shape[-2:])[0]
    picture = torch.zeros((1, *mask.shape, 3))
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(ys) == 0:
        return picture

    top, left = int(ys.min()), int(xs.min())
    box_height, box_width = int(ys.max()) + 1 - top, int(xs.max()) + 1 - left
    scale = min(box_width / image.shape[2], box_height / image.shape[1])
    width, height = round(image.shape[2] * scale), round(image.shape[1] * scale)
    x = left + (box_width - width) // 2
    y = top + min(max(round(box_height / 3 - height / 2), 0), box_height - height)
    picture[:, y:y + height, x:x + width] = comfy.utils.common_upscale(image[:1].movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
    return picture


class InstantIDModels:
    """The INSTANTID_PIPE: the models of ComfyUI InstantID, and `controlnet_strength`, `noise` and `image_kps` of Apply InstantID
    Advanced. Without `image_kps`, each entry takes the keypoints of its reference placed in its mask."""
    def __init__(self, instantid, insightface, control_net, controlnet_strength=0.8, noise=0.0, image_kps=None):
        self.instantid = instantid
        self.insightface = insightface
        self.control_net = control_net
        self.controlnet_strength = controlnet_strength
        self.noise = noise
        self.image_kps = image_kps

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("InstantID", image)
        require_face("InstantID", self.insightface, image, 128)

        def apply_model(model, mask):
            return nodes.NODE_CLASS_MAPPINGS['InstantIDAttentionPatch']().patch_attention(self.instantid, self.insightface, image, own_replace_patches(model), weight, start_at, end_at,
                                                                                        noise=self.noise, mask=mask)[0]

        def region_conditioning(positive, negative):
            # weight 0 leaves the model alone and only gives the face embeds
            face_embeds = nodes.NODE_CLASS_MAPPINGS['InstantIDAttentionPatch']().patch_attention(self.instantid, self.insightface, image, None, 0.0, start_at, end_at,
                                                                                               noise=self.noise)[1]
            picture = self.image_kps
            if picture is None:
                # without a mask, the reference itself, as Apply InstantID takes it
                picture = image[:1] if mask is None else keypoints_picture(image, mask)
            kps = nodes.NODE_CLASS_MAPPINGS['FaceKeypointsPreprocessor']().preprocess_image(self.insightface, picture)[0]
            if self.image_kps is not None and not kps.any():
                # no face in the pose picture: it is a keypoints picture already, and Apply InstantID Advanced takes it as it is
                kps = self.image_kps
            # with a mask, this node would put it in place of the masks that the prompt already has
            return nodes.NODE_CLASS_MAPPINGS['ApplyInstantIDControlNet']().apply_controlnet(face_embeds, self.control_net, kps, positive, negative,
                                                                                          self.controlnet_strength, start_at, end_at)

        return RegionalAdapter(mask, apply_model=apply_model, region_conditioning=region_conditioning)


class InstantIDPipeOptions:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "instantid_pipe": (adapter_pipes["InstantID"],),
                "controlnet_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 10.0, "step": 0.01}),
                "noise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.1}),
            },
            "optional": {
                "image_kps": ("IMAGE", {"tooltip": "The pose picture of the regions made from this pipe."}),
            }
        }

    RETURN_TYPES = (adapter_pipes["InstantID"],)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(instantid_pipe, controlnet_strength, noise, image_kps=None):
        pipe = instantid_pipe
        return (InstantIDModels(pipe.instantid, pipe.insightface, pipe.control_net, controlnet_strength, noise, image_kps), )


class ReduxModelHelper:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "style_model_file": (folder_paths.get_filename_list("style_models"),),
                "clip_vision_file": (folder_paths.get_filename_list("clip_vision"),),
                "cache_mode": (list(adapter_families["Redux"]["cache_modes"]), {"default": "none"}),
            },
        }

    RETURN_TYPES = (adapter_pipes["Redux"], "STYLE_MODEL", "CLIP_VISION")
    RETURN_NAMES = ("redux_pipe", "style_model", "clip_vision")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/models"

    @staticmethod
    def doit(style_model_file, clip_vision_file, cache_mode):
        style_model, clip_vision = load_adapter_models("Redux", cache_mode, style_model_name=style_model_file, clip_name=clip_vision_file)
        return ReduxModels(style_model, clip_vision), style_model, clip_vision


BLOCKED = math.log(1e-6)  # finite: core interpolates the mask when the token grid of the latent differs from the mask's


def region_bias(mask, grid):
    """mask [M, H, W] -> [grid tokens]: the log of the share of each token that the region covers, at least BLOCKED."""
    share = torch.nn.functional.interpolate(mask.reshape(-1, 1, *mask.shape[-2:])[:1].float(), size=grid, mode="area")
    return share.flatten().clamp(min=1e-6).log()


def append_tokens(txt, keys, tokens, mask):
    """Appends the tokens to one conditioning entry and grows its attention_mask by quadrants. With a mask, the image tokens
    attend to the new tokens by the share of the region they cover, the earlier tokens do not attend to them, and the new
    tokens do not attend to other regions' tokens."""
    keys = keys.copy()
    out = torch.cat((txt, tokens.to(txt)), dim=1)
    old = keys.get("attention_mask")
    if mask is None and old is None:
        return [out, keys]

    n_txt, n = txt.shape[1], tokens.shape[1]
    grid = keys.get("attention_mask_img_shape", (math.ceil(mask.shape[-2] / 16), math.ceil(mask.shape[-1] / 16)) if mask is not None else (1, 1))
    n_img = grid[0] * grid[1]
    if old is None:
        old = torch.zeros((txt.shape[0], n_txt + n_img, n_txt + n_img), dtype=torch.float16)
    elif old.dtype == torch.bool:
        old = torch.log(old.to(torch.float16))
    new = torch.zeros((txt.shape[0], n_txt + n + n_img, n_txt + n + n_img), dtype=torch.float16)
    new[:, :n_txt, :n_txt] = old[:, :n_txt, :n_txt]
    new[:, :n_txt, n_txt + n:] = old[:, :n_txt, n_txt:]
    new[:, n_txt + n:, :n_txt] = old[:, n_txt:, :n_txt]
    new[:, n_txt + n:, n_txt + n:] = old[:, n_txt:, n_txt:]
    if mask is not None:
        new[:, n_txt:n_txt + n, :n_txt] = new[:, :1, :n_txt]
        new[:, :n_txt, n_txt:n_txt + n] = BLOCKED
        new[:, n_txt + n:, n_txt:n_txt + n] = region_bias(mask, grid)[None, :, None].to(new.dtype)
    keys["attention_mask"] = new
    keys["attention_mask_img_shape"] = grid
    return [out, keys]


class ReduxModels:
    """The REDUX_PIPE: the style model and the CLIP vision model of ComfyUI."""
    def __init__(self, style_model, clip_vision):
        self.style_model = style_model
        self.clip_vision = clip_vision

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("Redux", image)
        # as CLIP Vision Encode (crop center) and Apply Style Model (multiply): the tokens of every picture of `image`
        tokens = self.style_model.get_cond(self.clip_vision.encode_image(image, crop=True)).flatten(start_dim=0, end_dim=1).unsqueeze(dim=0) * weight

        def pieces(item):
            # the range splits the entry into the timestep pieces of Conditioning Set Timestep Range; only the piece inside it gets the tokens
            txt, keys = item
            if txt.shape[-1] != tokens.shape[-1]:
                raise Exception(f"[Inspire Pack] Regional Adapter (Redux): the style model is not a Redux model for this base model "
                                f"(its tokens are {tokens.shape[-1]} wide, those of the prompt {txt.shape[-1]}).")
            start, end = keys.get("start_percent", 0.0), keys.get("end_percent", 1.0)
            low, high = max(start, start_at), min(end, end_at)
            if low >= high:
                return [item]
            added = append_tokens(txt, keys, tokens, mask)
            if (low, high) == (start, end):
                return [added]
            added[1].update(start_percent=low, end_percent=high)
            before = [[txt, keys | {"start_percent": start, "end_percent": low}]] if low > start else []
            after = [[txt, keys | {"start_percent": high, "end_percent": end}]] if high < end else []
            return before + [added] + after

        def apply_conditioning(positive):
            return [piece for item in positive for piece in pieces(item)]

        return RegionalAdapter(mask, apply_conditioning=apply_conditioning)


STATE = "inspire_adapter"


def adapter_state(executor, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
    """APPLY_MODEL wrapper (the SD3 model runs no DIFFUSION_MODEL wrapper): gives the block patches the latent size, the patch
    size, the sigma and timestep of this model call and the diffusion model, and keeps what they make in it: the token
    masks, and per application its IP-Adapter values."""
    base_model = executor.class_obj
    state = {"latent": tuple(x.shape[-2:]), "patch_size": base_model.diffusion_model.patch_size, "sigma": float(t.flatten()[0]),
             "timestep": base_model.model_sampling.timestep(t), "diffusion_model": base_model.diffusion_model, "masks": {}, "ip": {}}
    return executor(x, t, c_concat, c_crossattn, control, {**transformer_options, STATE: state}, **kwargs)


def add_adapter_state(model):
    if not model.get_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL, STATE):
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, STATE, adapter_state)


def token_mask(mask, transformer_options, x):
    """mask [M, H, W] -> [1 or batch, image tokens, 1] on the device and dtype of x, once per model call: the mask resized to
    the latent, padded to the patch size, and the first latent pixel of each patch."""
    state = transformer_options[STATE]
    m = state["masks"].get(id(mask))
    if m is None:
        p = state["patch_size"]
        m = comfy.utils.reshape_mask(mask, (mask.shape[0], 1) + state["latent"])
        m = comfy.ldm.common_dit.pad_to_patch_size(m, (p, p))[:, 0, ::p, ::p].flatten(1).unsqueeze(-1).to(x.device, x.dtype)
        state["masks"][id(mask)] = m
    if m.shape[0] > 1:
        conds = len(transformer_options["cond_or_uncond"])
        m = comfy.utils.repeat_to_batch_size(m, x.shape[0] // conds).repeat(conds, 1, 1)
    return m


def sigma_range(model, start_at, end_at):
    model_sampling = model.get_model_object("model_sampling")
    return model_sampling.percent_to_sigma(start_at), model_sampling.percent_to_sigma(end_at)


def in_range(sigma_range, transformer_options):
    return sigma_range[1] <= transformer_options[STATE]["sigma"] <= sigma_range[0]


def to_device(tensor, device_or_dtype):
    # the patches are also moved to the model's dtype, which these tensors keep
    return tensor.to(device_or_dtype) if tensor is not None and isinstance(device_or_dtype, torch.device) else tensor


def mask_batch(mask):
    return None if mask is None else mask.reshape(-1, *mask.shape[-2:])


def base_name(model):
    return type(model.model.model_config).__name__


def patcher(model):
    return comfy.model_patcher.ModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=comfy.model_management.unet_offload_device())


ops = comfy.ops.manual_cast


def feed_forward(dim, mult=4):
    return torch.nn.Sequential(ops.LayerNorm(dim), ops.Linear(dim, dim * mult, bias=False), torch.nn.GELU(), ops.Linear(dim * mult, dim, bias=False))


def mapping(in_dim, out_dim):
    return torch.nn.Sequential(ops.Linear(in_dim, 1024), ops.LayerNorm(1024), torch.nn.LeakyReLU(), ops.Linear(1024, 1024), ops.LayerNorm(1024),
                               torch.nn.LeakyReLU(), ops.Linear(1024, out_dim))


class PerceiverAttention(torch.nn.Module):
    """The latents attend to x, and with self_kv also to themselves: PerceiverAttention (self_kv) and PerceiverAttentionCA of PuLID."""
    def __init__(self, dim, dim_head, heads, kv_dim, self_kv):
        super().__init__()
        self.heads = heads
        self.self_kv = self_kv
        self.norm1 = ops.LayerNorm(kv_dim)
        self.norm2 = ops.LayerNorm(dim)
        self.to_q = ops.Linear(dim, dim_head * heads, bias=False)
        self.to_kv = ops.Linear(kv_dim, dim_head * heads * 2, bias=False)
        self.to_out = ops.Linear(dim_head * heads, dim, bias=False)

    def forward(self, x, latents):
        x = self.norm1(x)
        latents = self.norm2(latents)
        k, v = self.to_kv(torch.cat((x, latents), dim=-2) if self.self_kv else x).chunk(2, dim=-1)
        if k.shape[0] != latents.shape[0]:
            k, v = k.expand(latents.shape[0], -1, -1), v.expand(latents.shape[0], -1, -1)
        return self.to_out(optimized_attention(self.to_q(latents), k, v, self.heads))


class IDFormer(torch.nn.Module):
    def __init__(self, dim=1024, depth=10, dim_head=64, heads=16, num_id_token=5, num_queries=32, output_dim=2048, ff_mult=4):
        super().__init__()
        self.num_id_token = num_id_token
        self.dim = dim
        self.num_queries = num_queries
        self.depth = depth // 5
        self.latents = torch.nn.Parameter(torch.empty(1, num_queries, dim))
        self.proj_out = torch.nn.Parameter(torch.empty(dim, output_dim))
        self.layers = torch.nn.ModuleList([torch.nn.ModuleList([PerceiverAttention(dim, dim_head, heads, dim, True), feed_forward(dim, ff_mult)])
                                           for _ in range(depth)])
        for i in range(5):
            setattr(self, f"mapping_{i}", mapping(1024, dim))
        self.id_embedding_mapping = mapping(1280, dim * num_id_token)

    def forward(self, x, y):
        latents = comfy.ops.cast_to_input(self.latents, x).repeat(x.shape[0], 1, 1)
        x = self.id_embedding_mapping(x).reshape(-1, self.num_id_token, self.dim)
        latents = torch.cat((latents, x), dim=1)
        for i in range(5):
            context = torch.cat((x, getattr(self, f"mapping_{i}")(y[i])), dim=1)
            for attn, ff in self.layers[i * self.depth:(i + 1) * self.depth]:
                latents = attn(context, latents) + latents
                latents = ff(latents) + latents
        return latents[:, :self.num_queries] @ comfy.ops.cast_to_input(self.proj_out, x)


class PulidFlux(torch.nn.Module):
    def __init__(self, num_ca):
        super().__init__()
        self.pulid_encoder = IDFormer()
        self.pulid_ca = torch.nn.ModuleList([PerceiverAttention(3072, 128, 16, 2048, False) for _ in range(num_ca)])


def eva_rope(grid, pt_grid=16, dim=32, theta=10000):
    """The rotary angles of EVA-CLIP's patch tokens, [grid * grid, 2 * dim] each: VisionRotaryEmbeddingFast with intp_freq."""
    freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
    freqs = torch.outer(torch.arange(grid) / grid * pt_grid, freqs).repeat_interleave(2, dim=-1)
    freqs = torch.cat((freqs[:, None].expand(-1, grid, -1), freqs[None].expand(grid, -1, -1)), dim=-1).flatten(0, 1)
    return freqs.cos(), freqs.sin()


def rotate(t, cos, sin):
    return t * cos + torch.stack((-t[..., 1::2], t[..., ::2]), dim=-1).flatten(-2) * sin


class EvaAttention(torch.nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj = ops.Linear(dim, dim)
        self.k_proj = ops.Linear(dim, dim, bias=False)
        self.v_proj = ops.Linear(dim, dim)
        self.inner_attn_ln = ops.LayerNorm(dim, eps=1e-6)
        self.proj = ops.Linear(dim, dim)

    def forward(self, x, rope):
        q, k, v = (proj(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj))
        q, k = (torch.cat((t[:, :, :1], rotate(t[:, :, 1:], *rope)), dim=-2) for t in (q, k))
        return self.proj(self.inner_attn_ln(optimized_attention(q, k, v, self.heads, skip_reshape=True)))


class EvaBlock(torch.nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1 = ops.LayerNorm(dim, eps=1e-6)
        self.attn = EvaAttention(dim, heads)
        self.norm2 = ops.LayerNorm(dim, eps=1e-6)
        self.mlp = torch.nn.ModuleDict({"w1": ops.Linear(dim, hidden), "w2": ops.Linear(dim, hidden), "ffn_ln": ops.LayerNorm(hidden, eps=1e-6),
                                        "w3": ops.Linear(hidden, dim)})

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope)
        h = self.norm2(x)
        return x + self.mlp.w3(self.mlp.ffn_ln(torch.nn.functional.silu(self.mlp.w1(h)) * self.mlp.w2(h)))


class EvaVisionTower(torch.nn.Module):
    """The vision tower of EVA02-CLIP-L-14-336, with which PuLID reads a face: the projected class token, and the hidden states
    before blocks 4, 8, 12, 16 and 20. It computes in the dtype of its input."""
    image_size = 336
    image_mean = (0.48145466, 0.4578275, 0.40821073)
    image_std = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, dim=1024, depth=24, heads=16, patch_size=14, embed_dim=768):
        super().__init__()
        grid = self.image_size // patch_size
        self.patch_embed = torch.nn.ModuleDict({"proj": ops.Conv2d(3, dim, patch_size, stride=patch_size)})
        self.cls_token = torch.nn.Parameter(torch.empty(1, 1, dim))
        self.pos_embed = torch.nn.Parameter(torch.empty(1, grid * grid + 1, dim))
        cos, sin = eva_rope(grid)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = torch.nn.ModuleList([EvaBlock(dim, heads, int(dim * 2.6667)) for _ in range(depth)])
        self.norm = ops.LayerNorm(dim, eps=1e-6)
        self.head = ops.Linear(dim, embed_dim)

    def forward(self, x, **kwargs):
        # kwargs: Apply PuLID of PuLID_ComfyUI calls its EVA_CLIP with return_all_features=False, return_hidden=True, shuffle=False
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat((comfy.ops.cast_to_input(self.cls_token, x).expand(x.shape[0], -1, -1), x), dim=1) + comfy.ops.cast_to_input(self.pos_embed, x)
        rope = comfy.ops.cast_to_input(self.rope_cos, x), comfy.ops.cast_to_input(self.rope_sin, x)
        hidden = []
        for i, block in enumerate(self.blocks):
            if i in (4, 8, 12, 16, 20):
                hidden.append(x)
            x = block(x, rope)
        return self.head(self.norm(x[:, 0])), hidden


EVA_CLIP_FILE = "EVA02_CLIP_L_336_psz14_s6B.pt"


def eva_clip_model():
    """EVA02_CLIP_L_336_psz14_s6B.pt of QuanSun/EVA-CLIP from models/clip_vision, or from the Hugging Face cache, where PuLID_ComfyUI
    downloads it. Its vision tower only, in the dtype of the file."""
    path = folder_paths.get_full_path("clip_vision", EVA_CLIP_FILE) or huggingface_hub.try_to_load_from_cache("QuanSun/EVA-CLIP", EVA_CLIP_FILE)
    if not isinstance(path, str):
        raise Exception(f"[Inspire Pack] PuLID needs EVA-CLIP: put {EVA_CLIP_FILE} of https://huggingface.co/QuanSun/EVA-CLIP (856 MB) in models/clip_vision.")
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    model = EvaVisionTower()
    # the rotary angles of the file are not used: EVA-CLIP computes them in float32
    model.load_state_dict({key.removeprefix("visual.").replace("attn.q_bias", "attn.q_proj.bias").replace("attn.v_bias", "attn.v_proj.bias"): value
                           for key, value in sd.items() if key.startswith("visual.") and ".rope." not in key}, strict=True, assign=True)
    return model


class IDEncoder(torch.nn.Module):
    """The face embedding [N, 1280] and EVA-CLIP's hidden states -> [N, 10, 2048]: 5 tokens from the embedding, 1 from each hidden state."""
    def __init__(self):
        super().__init__()
        self.body = mapping(1280, 2048 * 5)
        for i in range(5):
            setattr(self, f"mapping_{i}", mapping(1024, 2048))
            setattr(self, f"mapping_patch_{i}", mapping(1024, 2048))

    def forward(self, x, y):
        tokens = [self.body(x).reshape(-1, 5, 2048)]
        tokens += [getattr(self, f"mapping_{i}")(h[:, :1]) + getattr(self, f"mapping_patch_{i}")(h[:, 1:]).mean(dim=1, keepdim=True) for i, h in enumerate(y)]
        return torch.cat(tokens, dim=1)


class PulidSDXL(torch.nn.Module):
    """ip-adapter_pulid_sdxl: IDEncoder, and the IP keys and values of each cross attention of SDXL. The names are those of PulidModel
    of PuLID_ComfyUI, whose nodes take this model too."""
    def __init__(self, ip_widths):
        super().__init__()
        self.image_proj_model = IDEncoder()
        self.ip_layers = torch.nn.Module()
        # in the dtype of the face tokens, so the patches call them without a cast
        self.ip_layers.to_kvs = torch.nn.ModuleDict({name: comfy.ops.disable_weight_init.Linear(2048, width, bias=False) for name, width in ip_widths.items()})

    def get_image_embeds(self, face_embed, clip_embeds):
        return self.image_proj_model(face_embed, clip_embeds)


def pulid_sdxl_model(pulid_file):
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("pulid", pulid_file), safe_load=True)
    if "image_proj" in sd:  # a .bin file
        sd = {f"{part}.{key}": value for part in ("image_proj", "ip_adapter") for key, value in sd[part].items()}
    sd = {"image_proj_model." + key.removeprefix("image_proj.") if key.startswith("image_proj.")
          else f"ip_layers.to_kvs.{key.removeprefix('ip_adapter.').removesuffix('.weight').replace('.', '_')}.weight": value for key, value in sd.items()}
    model = PulidSDXL({key.split(".")[2]: value.shape[0] for key, value in sd.items() if key.startswith("ip_layers.")})
    model.load_state_dict({key: value.to(pulid_dtype()) for key, value in sd.items()}, strict=True, assign=True)
    return model


def pulid_dtype():
    """The dtype in which Apply PuLID runs the PuLID model and EVA-CLIP for SDXL."""
    dtype = comfy.model_management.unet_dtype()
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        dtype = torch.float16 if comfy.model_management.should_use_fp16() else torch.float32
    return dtype


def pulid_embeds(models, image):
    """IMAGE [B, H, W, C] -> the cond and uncond tokens of Apply PuLID, [1, 10 + the zeros of the method, 2048] each, the mean over the
    pictures that show a face; None without one."""
    device, dtype = comfy.model_management.get_torch_device(), pulid_dtype()
    helper = FaceRestoreHelper(upscale_factor=1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", device=device)
    helper.face_parse = init_parsing_model(model_name="bisenet", device=device)
    comfy.model_management.load_models_gpu([models.eva_clip, models.pulid])
    eva, pulid = models.eva_clip.model, models.pulid.model
    cond, uncond = [], []
    for i, bgr in enumerate(image.mul(255).clamp(0, 255).byte().cpu()[..., [2, 1, 0]].numpy()):
        for size in range(640, 256, -64):
            models.face_analysis.det_model.input_size = (size, size)
            faces = models.face_analysis.get(bgr)
            if faces:
                break
        else:
            logging.warning(f"[Inspire Pack] Regional Adapter (PuLID): picture {i} of the reference image shows no face.")
            continue
        face = min(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))  # the smallest face, as Apply PuLID takes it
        helper.clean_all()
        helper.read_image(bgr)
        helper.get_face_landmarks_5(only_center_face=True)
        helper.align_warp_face()
        if not helper.cropped_faces:
            continue
        # the memory layout of Apply PuLID's: on CUDA, BiSeNet parses the same picture in another layout slightly differently
        align = torch.from_numpy(helper.cropped_faces[0]).float().div(255)[..., [2, 1, 0]].unsqueeze(0).permute(0, 3, 1, 2).to(device)
        parsing = helper.face_parse(TF.normalize(align, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))[0].argmax(dim=1, keepdim=True)
        background = sum(parsing == label for label in (0, 16, 18, 7, 8, 9, 14, 15)).bool()
        features = torch.where(background, torch.ones_like(align), to_gray(align))
        features = TF.resize(features, eva.image_size, TF.InterpolationMode.BICUBIC if "cuda" in device.type else TF.InterpolationMode.NEAREST).to(device, dtype)
        id_cond_vit, id_vit_hidden = eva(TF.normalize(features, eva.image_mean, eva.image_std))
        id_cond = torch.cat([torch.from_numpy(face.embedding).unsqueeze(0).to(device, dtype), id_cond_vit / torch.norm(id_cond_vit, 2, 1, True)], dim=-1)
        cond.append(pulid.get_image_embeds(id_cond, id_vit_hidden))
        uncond.append(pulid.get_image_embeds(torch.zeros_like(id_cond), [torch.zeros_like(h) for h in id_vit_hidden]))
    if not cond:
        return None
    cond, uncond = torch.cat(cond), torch.cat(uncond)
    if cond.shape[0] > 1:
        cond, uncond = cond.mean(dim=0, keepdim=True), uncond.mean(dim=0, keepdim=True)
    zeros = torch.zeros((1, PULID_METHODS[models.method][0], cond.shape[-1]), dtype=dtype, device=device)
    return tuple(torch.cat([e, zeros], dim=1).to(comfy.model_management.intermediate_device()) for e in (cond, uncond))


class PulidApplication:
    """One PuLID (SDXL) entry: its model, face tokens and mask, which its patches of all cross attentions share and move with the model."""
    def __init__(self, pulid, cond, uncond, mask):
        self.pulid = pulid
        self.cond = cond
        self.uncond = uncond
        self.mask = mask

    def to(self, device_or_dtype):
        self.cond, self.uncond, self.mask = (to_device(t, device_or_dtype) for t in (self.cond, self.uncond, self.mask))
        return self


def pulid_attention(out, q, k, v, extra_options, module_key, application, weight, ortho, ortho_v2, **kwargs):
    """The IP attention of one PuLID (SDXL) application on one cross attention."""
    dtype = q.dtype
    seq_len = q.shape[1]
    cond_or_uncond = extra_options["cond_or_uncond"]
    batch_prompt = q.shape[0] // len(cond_or_uncond)
    _, _, oh, ow = extra_options["original_shape"]
    pulid, mask = application.pulid.model, application.mask
    embeds = [comfy.model_management.cast_to(e, device=q.device) for e in (application.cond, application.uncond)]
    ip_k = torch.cat([pulid.ip_layers.to_kvs[module_key + "_to_k_ip"](embeds[i]).repeat(batch_prompt, 1, 1) for i in cond_or_uncond], dim=0)
    ip_v = torch.cat([pulid.ip_layers.to_kvs[module_key + "_to_v_ip"](embeds[i]).repeat(batch_prompt, 1, 1) for i in cond_or_uncond], dim=0)
    out_ip = optimized_attention(q, ip_k, ip_v, extra_options["n_heads"])
    if ortho or ortho_v2:
        out, out_ip = out.to(dtype=torch.float32), out_ip.to(dtype=torch.float32)
        projection = torch.sum(out * out_ip, dim=-2, keepdim=True) / torch.sum(out * out, dim=-2, keepdim=True) * out
        if ortho_v2:
            attn_mean = (q @ ip_k.transpose(-2, -1)).softmax(dim=-1).mean(dim=1, keepdim=True)[:, :, :5].sum(dim=-1, keepdim=True)
            out_ip = weight * (out_ip + (attn_mean - 1) * projection)
        else:
            out_ip = weight * (out_ip - projection)
    else:
        out_ip = out_ip * weight
    if mask is not None:
        mask_h = oh / math.sqrt(oh * ow / seq_len)
        mask_h = int(mask_h) + int((seq_len % int(mask_h)) != 0)
        m = torch.nn.functional.interpolate(comfy.model_management.cast_to(mask, device=q.device).unsqueeze(1), size=(mask_h, seq_len // mask_h), mode="bilinear").squeeze(1)
        m = m[:batch_prompt] if m.shape[0] >= batch_prompt else torch.cat((m, m[-1:].repeat(batch_prompt - m.shape[0], 1, 1)))
        m = m.repeat(len(cond_or_uncond), 1, 1).flatten(1).unsqueeze(-1)
        # extreme aspect ratios can give the mask another length than the tokens
        if m.shape[1] < seq_len:
            pad = seq_len - m.shape[1]
            m = torch.nn.functional.pad(m, (0, 0, pad // 2, pad - pad // 2))
        elif m.shape[1] > seq_len:
            start = (m.shape[1] - seq_len) // 2
            m = m[:, start:start + seq_len]
        out_ip = out_ip * m
    return out_ip.to(dtype=dtype)


class PulidAttention:
    """patches_replace["attn2"][key] of PuLID (SDXL): the cross attention, or the patch it replaced, then each callback in its sigma
    range. Attn2Replace of PuLID_ComfyUI, except that it keeps the patch it replaced instead of adding to it; IPAdapter Plus,
    InstantID and Apply PuLID add their callbacks with add() to a patch they find."""
    def __init__(self, previous, callback, kwargs, applications):
        self.previous = previous
        self.callback = callback
        self.kwargs = kwargs
        self.applications = applications

    def add(self, callback, **kwargs):
        self.callback.append(callback)
        self.kwargs.append(kwargs)

    def __call__(self, q, k, v, extra_options):
        dtype = q.dtype
        out = optimized_attention(q, k, v, extra_options["n_heads"]) if self.previous is None else self.previous(q, k, v, extra_options)
        sigma = extra_options["sigmas"].detach().cpu()[0].item() if "sigmas" in extra_options else 999999999.9
        for callback, kwargs in zip(self.callback, self.kwargs):
            if kwargs["sigma_end"] <= sigma <= kwargs["sigma_start"]:
                out = out + callback(out, q, k, v, extra_options, **kwargs)
        return out.to(dtype=dtype)

    def to(self, device_or_dtype):
        for application in self.applications:
            application.to(device_or_dtype)
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def models(self):
        return [a.pulid for a in self.applications] + (self.previous.models() if hasattr(self.previous, "models") else [])


# the cross attentions that Apply PuLID patches, numbered in this order: input blocks 4 and 5 (2 layers each), 7 and 8 (10),
# output blocks 0 to 2 (10) and 3 to 5 (2). It also sets ("middle", 1, i), a key that ComfyUI's SDXL never looks up.
PULID_SDXL_LAYERS = ([("input", block, i) for block, depth in ((4, 2), (5, 2), (7, 10), (8, 10)) for i in range(depth)]
                     + [("output", block, i) for block, depth in ((0, 10), (1, 10), (2, 10), (3, 2), (4, 2), (5, 2)) for i in range(depth)])


def apply_pulid_sdxl(model, pulid, cond, uncond, weight, start_at, end_at, method, mask):
    model = model.clone()
    _, ortho, ortho_v2 = PULID_METHODS[method]
    sigma_start, sigma_end = sigma_range(model, start_at, end_at)
    application = PulidApplication(pulid, cond, uncond, None if mask is None else mask.to(cond.dtype))
    attn2 = model.model_options["transformer_options"].get("patches_replace", {}).get("attn2", {})
    for number, key in enumerate(PULID_SDXL_LAYERS):
        kwargs = {"module_key": str(number * 2 + 1), "application": application, "weight": weight, "ortho": ortho, "ortho_v2": ortho_v2,
                  "sigma_start": sigma_start, "sigma_end": sigma_end}
        previous = attn2.get(key)
        if isinstance(previous, PulidAttention):
            patch = PulidAttention(previous.previous, previous.callback + [pulid_attention], previous.kwargs + [kwargs], previous.applications + [application])
        else:
            patch = PulidAttention(previous, [pulid_attention], [kwargs], [application])
        model.set_model_attn2_replace(patch, *key)
    return model


class PulidFluxModels:
    """The PULID_PIPE of a FLUX.1 file."""
    def __init__(self, pulid, eva_clip, face_analysis, file):
        self.pulid = pulid
        self.eva_clip = eva_clip
        self.face_analysis = face_analysis
        self.file = file

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("PuLID FLUX", image)
        require_face("PuLID FLUX", self.face_analysis, image, 256)
        embedding = id_embedding(self, image)

        def apply_model(model, mask):
            return apply_pulid_flux(model, self, embedding, weight, start_at, end_at, mask)

        return RegionalAdapter(mask, apply_model=apply_model)


def to_gray(image):
    return (0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]).repeat(1, 3, 1, 1)


def id_embedding(models, image):
    """IMAGE [B, H, W, C] -> the IDFormer output [1, 32, 2048], the mean over the pictures that show a face."""
    device = comfy.model_management.get_torch_device()
    helper = FaceRestoreHelper(upscale_factor=1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", device="cpu")
    helper.face_parse = init_parsing_model(model_name="bisenet", device="cpu")
    comfy.model_management.load_models_gpu([models.eva_clip, models.pulid])
    eva = models.eva_clip.model
    eva_dtype = torch.float32  # as the EVA-CLIP loader of PuLID_ComfyUI made it
    embeddings = []
    for i, picture in enumerate(image):
        bgr = np.ascontiguousarray(picture[..., [2, 1, 0]].mul(255).clamp(0, 255).byte().cpu().numpy())
        for size in range(640, 256, -64):
            models.face_analysis.det_model.input_size = (size, size)
            faces = models.face_analysis.get(bgr)
            if faces:
                break
        else:
            logging.warning(f"[Inspire Pack] Regional Adapter (PuLID FLUX): picture {i} of the reference image shows no face.")
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        helper.clean_all()
        helper.read_image(bgr)
        helper.get_face_landmarks_5(only_center_face=True)
        helper.align_warp_face()
        if not helper.cropped_faces:
            logging.warning(f"[Inspire Pack] Regional Adapter (PuLID FLUX): facexlib found no face to align in picture {i} of the reference image.")
            continue
        align = torch.from_numpy(helper.cropped_faces[0][..., [2, 1, 0]].copy()).float().div(255).permute(2, 0, 1).unsqueeze(0)
        parsing = helper.face_parse(TF.normalize(align, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))[0].argmax(dim=1, keepdim=True)
        background = sum(parsing == label for label in (0, 16, 18, 7, 8, 9, 14, 15)).bool()
        features = torch.where(background, torch.ones_like(align), to_gray(align))
        features = TF.normalize(TF.resize(features, eva.image_size, TF.InterpolationMode.BICUBIC), eva.image_mean, eva.image_std)
        id_cond_vit, id_vit_hidden = eva(features.to(device, eva_dtype), return_all_features=False, return_hidden=True, shuffle=False)
        id_cond_vit = id_cond_vit / torch.norm(id_cond_vit, 2, 1, True)
        id_cond = torch.cat([torch.from_numpy(face.embedding).unsqueeze(0).to(id_cond_vit), id_cond_vit], dim=-1)
        embeddings.append(models.pulid.model.pulid_encoder(id_cond, id_vit_hidden))
    if not embeddings:
        raise Exception("[Inspire Pack] Regional Adapter (PuLID FLUX): facexlib found no face to align in the reference image.")
    return torch.cat(embeddings).mean(dim=0, keepdim=True).to(comfy.model_management.intermediate_device())


class PulidFluxApplication:
    def __init__(self, pulid, embedding, weight, sigma_range, mask):
        self.pulid = pulid
        self.embedding = embedding
        self.weight = weight
        self.sigma_range = sigma_range
        self.mask = mask

    def residual(self, ca_index, img, transformer_options):
        out = self.pulid.model.pulid_ca[ca_index](comfy.model_management.cast_to(self.embedding, img.dtype, img.device), img) * self.weight
        if self.mask is not None:
            out = out * token_mask(self.mask, transformer_options, img)
        return out

    def to(self, device_or_dtype):
        self.embedding = to_device(self.embedding, device_or_dtype)
        self.mask = to_device(self.mask, device_or_dtype)
        return self


class PulidFluxBlock:
    """patches_replace["dit"][(block, i)]: the block, or the patch it replaced, then the residuals of every PuLID FLUX
    application of this block, each from the same block output, added to the image tokens."""
    def __init__(self, ca_index, single, applications, previous):
        self.ca_index = ca_index
        self.single = single
        self.applications = applications
        self.previous = previous

    def __call__(self, args, extra_args):
        out = extra_args["original_block"](args) if self.previous is None else self.previous(args, extra_args)
        transformer_options = args["transformer_options"]
        active = [a for a in self.applications if in_range(a.sigma_range, transformer_options)]
        if active:
            img = out["img"][:, transformer_options["img_slice"][0]:] if self.single else out["img"]
            img += sum(a.residual(self.ca_index, img, transformer_options) for a in active)
        return out

    def to(self, device_or_dtype):
        for a in self.applications:
            a.to(device_or_dtype)
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def models(self):
        return [a.pulid for a in self.applications] + (self.previous.models() if hasattr(self.previous, "models") else [])


def pulid_targets(diffusion_model):
    """The blocks after which PuLID FLUX adds its residual: every 2nd double block and every 4th single block of FLUX.1."""
    if not isinstance(diffusion_model, comfy.ldm.flux.model.Flux) or diffusion_model.hidden_size != 3072:
        return []
    return [("double_block", i) for i in range(0, len(diffusion_model.double_blocks), 2)] + [("single_block", i) for i in range(0, len(diffusion_model.single_blocks), 4)]


def apply_pulid_flux(model, models, embedding, weight, start_at, end_at, mask):
    targets = pulid_targets(model.get_model_object("diffusion_model"))
    if len(targets) != len(models.pulid.model.pulid_ca):
        raise Exception(f"[Inspire Pack] {models.file} is not a PuLID FLUX model for {base_name(model)}")

    model = model.clone()
    application = PulidFluxApplication(models.pulid, embedding, weight, sigma_range(model, start_at, end_at), mask_batch(mask))
    dit = model.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
    for ca_index, (kind, i) in enumerate(targets):
        previous = dit.get((kind, i))
        if isinstance(previous, PulidFluxBlock):
            patch = PulidFluxBlock(ca_index, kind == "single_block", previous.applications + [application], previous.previous)
        else:
            patch = PulidFluxBlock(ca_index, kind == "single_block", [application], previous)
        model.set_model_patch_replace(patch, "dit", kind, i)
    add_adapter_state(model)
    return model


def load_pulid_flux(pulid_file, provider, cache_mode):
    eva_clip, face_analysis = load_adapter_models("PuLID FLUX", cache_mode, pulid_file=pulid_file, provider=provider)
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("pulid", pulid_file), safe_load=True)
    model = PulidFlux(len({key.split(".")[1] for key in sd if key.startswith("pulid_ca.")}))
    model.load_state_dict(sd, strict=True, assign=True)
    return PulidFluxModels(patcher(model), eva_clip, face_analysis, pulid_file)


# the first part of a key of each kind of PuLID file
PULID_KINDS = {"image_proj.mapping_": "PuLID", "pulid_encoder.": "PuLID FLUX"}


def pulid_kind(pulid_file):
    """PuLID (SDXL) or PuLID FLUX, by the keys of the file. A file of another format than .safetensors is taken for SDXL."""
    path = folder_paths.get_full_path_or_raise("pulid", pulid_file)
    if not path.endswith(".safetensors"):
        return "PuLID"
    with safetensors.safe_open(path, framework="pt") as f:
        kinds = {kind for key in f.keys() for prefix, kind in PULID_KINDS.items() if key.startswith(prefix)}
    if len(kinds) != 1:
        raise Exception(f"[Inspire Pack] {pulid_file} is not a PuLID model for SDXL or FLUX.1")
    return kinds.pop()


def load_pulid(pulid_file, provider, cache_mode):
    """The kind of a PuLID file and its pipe."""
    if FaceAnalysis is None:
        raise Exception("[Inspire Pack] PuLID needs the Python packages insightface and facexlib (pip install -r additional_requirements.txt in the folder "
                        "of the Inspire Pack) and one of onnxruntime or onnxruntime-gpu.")
    kind = pulid_kind(pulid_file)
    if kind == "PuLID FLUX":
        return kind, load_pulid_flux(pulid_file, provider, cache_mode)
    return kind, PulidModels(*load_adapter_models("PuLID", cache_mode, pulid_file=pulid_file, provider=provider))


class PulidPipeOptions:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "pulid_pipe": (adapter_pipes["PuLID"],),
                "method": (["fidelity", "style", "neutral"], {"tooltip": "The method of Apply PuLID. PuLID FLUX has none."}),
            },
        }

    RETURN_TYPES = (adapter_pipes["PuLID"],)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(pulid_pipe, method):
        if isinstance(pulid_pipe, PulidFluxModels):
            logging.warning("[Inspire Pack] PuLID Pipe Options: PuLID FLUX has no `method`; it is not used.")
            return (pulid_pipe, )
        return (PulidModels(pulid_pipe.pulid, pulid_pipe.eva_clip, pulid_pipe.face_analysis, method), )


def linear_pair(in_dim, out_dim, bias):
    pair = torch.nn.Module()
    pair.k = ops.Linear(in_dim, out_dim, bias=bias)
    pair.v = ops.Linear(in_dim, out_dim, bias=bias)
    return pair


class SiglipPoolingHead(torch.nn.Module):
    """The attention pooling head of SigLIP, whose weights the CLIP vision file holds and ComfyUI does not load."""
    def __init__(self, dim=1152, heads=16, mlp_dim=4304):
        super().__init__()
        self.heads = heads
        self.probe = torch.nn.Parameter(torch.empty(1, 1, dim))
        self.attention = torch.nn.Module()
        self.attention.in_proj_weight = torch.nn.Parameter(torch.empty(3 * dim, dim))
        self.attention.in_proj_bias = torch.nn.Parameter(torch.empty(3 * dim))
        self.attention.out_proj = ops.Linear(dim, dim)
        self.layernorm = ops.LayerNorm(dim, eps=1e-6)
        self.mlp = torch.nn.Module()
        self.mlp.fc1 = ops.Linear(dim, mlp_dim)
        self.mlp.fc2 = ops.Linear(mlp_dim, dim)

    def forward(self, x):
        w = comfy.ops.cast_to_input(self.attention.in_proj_weight, x).chunk(3)
        b = comfy.ops.cast_to_input(self.attention.in_proj_bias, x).chunk(3)
        probe = comfy.ops.cast_to_input(self.probe, x).expand(x.shape[0], -1, -1)
        q = torch.nn.functional.linear(probe, w[0], b[0])
        k = torch.nn.functional.linear(x, w[1], b[1])
        v = torch.nn.functional.linear(x, w[2], b[2])
        h = self.attention.out_proj(optimized_attention(q, k, v, self.heads))
        h = h + self.mlp.fc2(torch.nn.functional.gelu(self.mlp.fc1(self.layernorm(h)), approximate="tanh"))
        return h[:, 0]


def siglip_input(image):
    """The first picture resized as SiglipImageProcessor does it: PIL bicubic of the 8-bit picture to 384 x 384."""
    picture = Image.fromarray(image[0, ..., :3].mul(255).round().clamp(0, 255).byte().cpu().numpy()).resize((384, 384), Image.BICUBIC)
    return torch.from_numpy(np.asarray(picture).astype(np.float32) / 255.0)[None]


class InstantXIPAdapter(torch.nn.Module):
    """SigLIP's pooled vector -> 128 tokens -> keys and values for every double and single block, RMS-normed per head;
    the IP attention is added to the attention output."""
    name = "InstantX"
    encoder = "SigLIP so400m-patch14-384"
    adds_after_block = False

    def __init__(self, sd, clip_vision_path, num_tokens=128, context_dim=4096, hidden_size=3072, embed_dim=1152):
        super().__init__()
        self.num_tokens = num_tokens
        self.context_dim = context_dim
        self.siglip_head = SiglipPoolingHead(embed_dim)
        self.image_proj = torch.nn.Module()
        self.image_proj.proj = torch.nn.Sequential(ops.Linear(embed_dim, embed_dim * 2), torch.nn.GELU(), ops.Linear(embed_dim * 2, context_dim * num_tokens))
        self.image_proj.norm = ops.LayerNorm(context_dim)
        self.ip_adapter = torch.nn.ModuleList([linear_pair(context_dim, hidden_size, False) for _ in range(len(sd["ip_adapter"]) // 2)])
        flat = {f"image_proj.{k}": v for k, v in sd["image_proj"].items()}
        flat.update({f"ip_adapter.{k.replace('to_k_ip', 'k').replace('to_v_ip', 'v')}": v for k, v in sd["ip_adapter"].items()})
        with safetensors.safe_open(clip_vision_path, framework="pt") as f:
            flat.update({"siglip_head." + k[len("vision_model.head."):]: f.get_tensor(k) for k in f.keys() if k.startswith("vision_model.head.")})
        self.load_state_dict(flat, strict=True, assign=True)

    @staticmethod
    def fits(clip_vision):
        return clip_vision.model_type == "siglip_vision_model" and clip_vision.config["hidden_size"] == 1152

    @staticmethod
    def layers(diffusion_model):
        return len(diffusion_model.double_blocks) + len(diffusion_model.single_blocks)

    @staticmethod
    def encode(clip_vision, image):
        return clip_vision.encode_image(siglip_input(image), crop=False)["last_hidden_state"]

    @staticmethod
    def encode_uncond(clip_vision):
        return None

    def tokens(self, encoded):
        return self.image_proj.norm(self.image_proj.proj(self.siglip_head(encoded)).reshape(-1, self.num_tokens, self.context_dim))

    def key_values(self, tokens, heads):
        kv = torch.stack([torch.stack([pair.k(tokens), pair.v(tokens)])[:, 0] for pair in self.ip_adapter])
        kv = kv.unflatten(-1, (heads, -1)).transpose(2, 3)
        return torch.nn.functional.rms_norm(kv.float(), (kv.shape[-1],), eps=1e-5)


class XLabsIPAdapter(torch.nn.Module):
    """CLIP ViT-L/14's image embeds -> 4 or 16 tokens -> keys and values with bias for every double block; the IP attention
    is added to the image output of the block."""
    name = "XLabs"
    encoder = "CLIP ViT-L/14 with projection"
    adds_after_block = True

    def __init__(self, sd, clip_vision_path, context_dim=4096, hidden_size=3072, embed_dim=768):
        super().__init__()
        self.context_dim = context_dim
        self.num_tokens = sd["ip_adapter_proj_model.proj.weight"].shape[0] // context_dim
        self.image_proj = torch.nn.Module()
        self.image_proj.proj = ops.Linear(embed_dim, context_dim * self.num_tokens)
        self.image_proj.norm = ops.LayerNorm(context_dim)
        layers = len({k.split(".")[1] for k in sd if k.startswith("double_blocks.")})
        self.ip_adapter = torch.nn.ModuleList([linear_pair(context_dim, hidden_size, True) for _ in range(layers)])
        flat = {}
        for k, v in sd.items():
            if k.startswith("ip_adapter_proj_model."):
                flat["image_proj." + k[len("ip_adapter_proj_model."):]] = v
            else:
                _, i, _, name, part = k.split(".")
                flat[f"ip_adapter.{i}.{name.split('_')[-2]}.{part}"] = v
        self.load_state_dict(flat, strict=True, assign=True)

    @staticmethod
    def fits(clip_vision):
        return clip_vision.model_type == "clip_vision_model" and clip_vision.config.get("projection_dim") == 768

    @staticmethod
    def layers(diffusion_model):
        return len(diffusion_model.double_blocks)

    @staticmethod
    def encode(clip_vision, image):
        # the encoder path that x-flux-comfyui takes on this ComfyUI ("Using old vit clip"): clip_preprocess with a centre crop
        return clip_vision.encode_image(image[:1], crop=True)["image_embeds"]

    @staticmethod
    def encode_uncond(clip_vision):
        # the uncond rows get the IP tokens of all-zero pixel values, as x-flux's negative pass
        comfy.model_management.load_model_gpu(clip_vision.patcher)
        size = clip_vision.image_size
        return clip_vision.model(pixel_values=torch.zeros(1, 3, size, size, device=clip_vision.load_device))[2]

    def tokens(self, encoded):
        return self.image_proj.norm(self.image_proj.proj(encoded).reshape(-1, self.num_tokens, self.context_dim))

    def key_values(self, tokens, heads):
        kv = torch.stack([torch.stack([pair.k(tokens), pair.v(tokens)])[:, 0] for pair in self.ip_adapter])
        return kv.unflatten(-1, (heads, -1)).transpose(2, 3).float()


class IPAdapterFluxModels:
    """The pipe of an IP-Adapter for FLUX.1, the InstantX or the XLabs file, which a NativeIPAdapterPipe carries."""
    def __init__(self, adapter, clip_vision, file):
        self.adapter = adapter
        self.clip_vision = clip_vision
        self.file = file
        self.patcher = patcher(adapter)

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("IPAdapter FLUX", image)
        first_picture("IPAdapter FLUX", image)
        kv, kv_uncond = ip_key_values(self, image, FLUX1_HEADS)

        def apply_model(model, mask):
            return apply_ipadapter_flux(model, self, kv, kv_uncond, weight, start_at, end_at, mask)

        return RegionalAdapter(mask, apply_model=apply_model)


def ip_key_values(models, image, heads):
    """The first picture of image -> [layers, 2, heads, tokens, head_dim] for the cond rows and, for XLabs, the same for the
    uncond rows; fp16 on the intermediate device. Computed in the file's dtype: a float32 copy of InstantX's projection
    (1.2B parameters) does not fit next to the model."""
    adapter = models.adapter
    encoded = [adapter.encode(models.clip_vision, image), adapter.encode_uncond(models.clip_vision)]
    comfy.model_management.load_models_gpu([models.patcher])
    device, dtype = comfy.model_management.get_torch_device(), adapter.image_proj.norm.weight.dtype
    return [None if e is None else adapter.key_values(adapter.tokens(e.to(device, dtype)), heads).to(comfy.model_management.intermediate_device(), torch.float16)
            for e in encoded]


class IPAdapterFluxApplication:
    def __init__(self, kv, kv_uncond, weight, sigma_range, mask, double_blocks):
        self.kv = kv
        self.kv_uncond = kv_uncond
        self.weight = weight
        self.sigma_range = sigma_range
        self.mask = mask
        self.double_blocks = double_blocks

    def layer(self, extra_options):
        if extra_options["block_type"] == "double":
            return extra_options["block_index"]
        layer = self.double_blocks + extra_options["block_index"]
        return layer if layer < self.kv.shape[0] else None

    def to(self, device_or_dtype):
        self.kv = to_device(self.kv, device_or_dtype)
        self.kv_uncond = to_device(self.kv_uncond, device_or_dtype)
        self.mask = to_device(self.mask, device_or_dtype)
        return self


class IPAdapterFluxQuery:
    """attn1_patch: the image queries of a double block, or every query of a single block, after the QK norm and before RoPE,
    attend to the IP tokens of this application. The result waits in the model call's state for the patch that adds it."""
    def __init__(self, application):
        self.application = application

    def __call__(self, q, k, v, pe=None, attn_mask=None, extra_options=None):
        a = self.application
        layer = a.layer(extra_options)
        if layer is None or not in_range(a.sigma_range, extra_options):
            return {}
        double = extra_options["block_type"] == "double"
        start = extra_options["img_slice"][0] if double else 0
        conds = extra_options["cond_or_uncond"]
        rows = q.shape[0] // len(conds)
        kv = [comfy.model_management.cast_to((a.kv if c == 0 or a.kv_uncond is None else a.kv_uncond)[layer], q.dtype, q.device) for c in conds]
        ip_k, ip_v = torch.cat([t.unsqueeze(1).repeat(1, rows, 1, 1, 1) for t in kv], dim=1)
        ip = optimized_attention(q[:, :, start:], ip_k, ip_v, q.shape[1], skip_reshape=True) * a.weight
        if a.mask is not None:
            m = token_mask(a.mask, extra_options, ip)
            if not double:
                m = torch.nn.functional.pad(m, (0, 0, extra_options["img_slice"][0], 0))
            ip = ip * m
        extra_options[STATE]["ip"][id(a)] = (start, ip)
        return {}

    def to(self, device_or_dtype):
        self.application.to(device_or_dtype)
        return self


class IPAdapterFluxAttentionOutput:
    """attn1_output_patch (InstantX): adds the IP attention to the attention output, before the projection."""
    def __init__(self, application):
        self.application = application

    def __call__(self, attn, extra_options):
        found = extra_options[STATE]["ip"].pop(id(self.application), None)
        if found is not None:
            attn[:, found[0]:] += found[1]
        return attn


class IPAdapterFluxBlockOutput:
    """patches_replace["dit"][("double_block", i)] (XLabs): adds the IP attention to the image output of the block, after its MLP."""
    def __init__(self, applications, previous):
        self.applications = applications
        self.previous = previous

    def __call__(self, args, extra_args):
        out = extra_args["original_block"](args) if self.previous is None else self.previous(args, extra_args)
        pending = args["transformer_options"][STATE]["ip"]
        for a in self.applications:
            found = pending.pop(id(a), None)
            if found is not None:
                out["img"] += found[1]
        return out

    def to(self, device_or_dtype):
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def models(self):
        return self.previous.models() if hasattr(self.previous, "models") else []


def apply_ipadapter_flux(model, models, kv, kv_uncond, weight, start_at, end_at, mask):
    diffusion_model = model.get_model_object("diffusion_model")
    if (not isinstance(diffusion_model, comfy.ldm.flux.model.Flux) or kv.shape[0] != models.adapter.layers(diffusion_model)
            or kv.shape[2] != diffusion_model.num_heads or kv.shape[2] * kv.shape[4] != diffusion_model.hidden_size):
        raise Exception(f"[Inspire Pack] {models.file} is not an IPAdapter FLUX model for {base_name(model)}")

    model = model.clone()
    double_blocks = len(diffusion_model.double_blocks)
    application = IPAdapterFluxApplication(kv, kv_uncond, weight, sigma_range(model, start_at, end_at), mask_batch(mask), double_blocks)
    model.set_model_attn1_patch(IPAdapterFluxQuery(application))
    if models.adapter.adds_after_block:
        dit = model.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
        for i in range(double_blocks):
            previous = dit.get(("double_block", i))
            if isinstance(previous, IPAdapterFluxBlockOutput):
                patch = IPAdapterFluxBlockOutput(previous.applications + [application], previous.previous)
            else:
                patch = IPAdapterFluxBlockOutput([application], previous)
            model.set_model_patch_replace(patch, "dit", "double_block", i)
    else:
        model.set_model_attn1_output_patch(IPAdapterFluxAttentionOutput(application))
    add_adapter_state(model)
    return model


def load_ipadapter_flux(ipadapter_file, clip_vision_file, cache_mode):
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("ipadapter-flux", ipadapter_file), safe_load=True)
    if "ip_adapter" in sd and "image_proj" in sd:
        kind = InstantXIPAdapter
    elif "ip_adapter_proj_model.proj.weight" in sd:
        kind = XLabsIPAdapter
    else:
        raise Exception(f"[Inspire Pack] {ipadapter_file} is not an IPAdapter FLUX model for FLUX.1")
    (clip_vision,) = load_adapter_models("IPAdapter FLUX", cache_mode, clip_name=clip_vision_file)
    if not kind.fits(clip_vision):
        raise Exception(f"[Inspire Pack] {clip_vision_file} is not the CLIP vision model of {ipadapter_file}: the {kind.name} file needs {kind.encoder}.")
    adapter = kind(sd, folder_paths.get_full_path_or_raise("clip_vision", clip_vision_file))
    return IPAdapterFluxModels(adapter, clip_vision, ipadapter_file)


FLUX1_HEADS = 24


class TimePerceiverAttention(torch.nn.Module):
    def __init__(self, dim, dim_head, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = ops.LayerNorm(dim)
        self.norm2 = ops.LayerNorm(dim)
        self.to_q = ops.Linear(dim, dim_head * heads, bias=False)
        self.to_kv = ops.Linear(dim, dim_head * heads * 2, bias=False)
        self.to_out = ops.Linear(dim_head * heads, dim, bias=False)

    def forward(self, x, latents, shift, scale):
        x = self.norm1(x)
        latents = torch.addcmul(shift.unsqueeze(1), self.norm2(latents), 1 + scale.unsqueeze(1))
        k, v = self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1)
        return self.to_out(optimized_attention(self.to_q(latents), k, v, self.heads))


class TimeResampler(torch.nn.Module):
    def __init__(self, dim=1280, depth=4, dim_head=64, heads=20, num_queries=64, embedding_dim=1152, output_dim=2432, ff_mult=4, timestep_in_dim=320):
        super().__init__()
        self.timestep_in_dim = timestep_in_dim
        self.latents = torch.nn.Parameter(torch.empty(1, num_queries, dim))
        self.proj_in = ops.Linear(embedding_dim, dim)
        self.proj_out = ops.Linear(dim, output_dim)
        self.norm_out = ops.LayerNorm(output_dim)
        self.layers = torch.nn.ModuleList([torch.nn.ModuleList([TimePerceiverAttention(dim, dim_head, heads), feed_forward(dim, ff_mult),
                                                                torch.nn.Sequential(torch.nn.SiLU(), ops.Linear(dim, 4 * dim))])
                                           for _ in range(depth)])
        self.time_embedding = torch.nn.Module()
        self.time_embedding.linear_1 = ops.Linear(timestep_in_dim, dim)
        self.time_embedding.linear_2 = ops.Linear(dim, dim)

    def forward(self, x, timestep):
        """x [B, 729, 1152], timestep [B] (0..1000) -> the image tokens [B, 64, 2432] and the timestep embedding [B, 1280]."""
        t = timestep_embedding(timestep, self.timestep_in_dim).to(x.dtype)
        t_emb = self.time_embedding.linear_2(torch.nn.functional.silu(self.time_embedding.linear_1(t)))
        latents = comfy.ops.cast_to_input(self.latents, x).repeat(x.shape[0], 1, 1)
        x = self.proj_in(x) + t_emb[:, None]
        for attn, ff, ada in self.layers:
            shift_msa, scale_msa, shift_mlp, scale_mlp = ada(t_emb).chunk(4, dim=1)
            latents = attn(x, latents, shift_msa, scale_msa) + latents
            h = torch.addcmul(shift_mlp.unsqueeze(1), ff[0](latents), 1 + scale_mlp.unsqueeze(1))
            latents = ff[3](ff[2](ff[1](h))) + latents
        return self.norm_out(self.proj_out(latents)), t_emb


class IPAttnProcessor(torch.nn.Module):
    def __init__(self, hidden_size=2432, ip_dim=2432, head_dim=64, t_emb_dim=1280):
        super().__init__()
        self.norm_ip = torch.nn.Module()
        self.norm_ip.linear = ops.Linear(t_emb_dim, 2 * ip_dim)
        self.to_k_ip = ops.Linear(ip_dim, hidden_size, bias=False)
        self.to_v_ip = ops.Linear(ip_dim, hidden_size, bias=False)
        # the reference passes 1e-6 as RMSNorm's elementwise_affine: the files hold the three weights
        self.norm_q = RMSNorm(head_dim, elementwise_affine=True, eps=1e-6)
        self.norm_k = RMSNorm(head_dim, elementwise_affine=True, eps=1e-6)
        self.norm_ip_k = RMSNorm(head_dim, elementwise_affine=True, eps=1e-6)

    def forward(self, image_tokens, t_emb, q, k, v, heads):
        """q and k [B, L, H*D] and v [B, L, H, D] of the image tokens -> the image queries attending to the image keys and
        the IP keys, [B, L, H*D]."""
        shift, scale = self.norm_ip.linear(torch.nn.functional.silu(t_emb)).chunk(2, dim=1)
        ip = torch.nn.functional.layer_norm(image_tokens, (image_tokens.shape[-1],), eps=1e-6)
        ip = torch.addcmul(shift[:, None], ip, 1 + scale[:, None])
        b = q.shape[0]
        ip_k = self.norm_ip_k(self.to_k_ip(ip).view(b, -1, heads, q.shape[-1] // heads).transpose(1, 2))
        ip_v = self.to_v_ip(ip).view(b, -1, heads, q.shape[-1] // heads).transpose(1, 2)
        q = self.norm_q(q.view(b, -1, heads, q.shape[-1] // heads).transpose(1, 2))
        k = self.norm_k(k.view(b, -1, heads, k.shape[-1] // heads).transpose(1, 2))
        return optimized_attention(q, torch.cat((k, ip_k), dim=2), torch.cat((v.transpose(1, 2), ip_v), dim=2), heads, skip_reshape=True)


class IPAdapterSD3(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.image_proj = TimeResampler()
        self.ip_adapter = torch.nn.ModuleList([IPAttnProcessor() for _ in range(layers)])


class IPAdapterSD3Models:
    """The pipe of the InstantX IP-Adapter for SD3.5 Large, which a NativeIPAdapterPipe carries."""
    def __init__(self, patcher, clip_vision, file):
        self.patcher = patcher
        self.clip_vision = clip_vision
        self.file = file

    def entry(self, image, mask, weight, start_at, end_at):
        require_image("IPAdapter SD3.5", image)
        first_picture("IPAdapter SD3.5", image)
        features = self.clip_vision.encode_image(image[:1], crop=True)["penultimate_hidden_states"]

        def apply_model(model, mask):
            return apply_ipadapter_sd3(model, self, features, weight, start_at, end_at, mask)

        return RegionalAdapter(mask, apply_model=apply_model)


class IPSD3Application:
    def __init__(self, patcher, features, weight, sigma_range, mask):
        self.patcher = patcher
        self.features = features
        self.weight = weight
        self.sigma_range = sigma_range
        self.mask = mask

    def tokens(self, transformer_options, x):
        """The resampler's image tokens and timestep embedding for this model call, once: the reference's features for the
        cond rows, zeros for the uncond rows, as the reference pack does."""
        state = transformer_options[STATE]
        found = state["ip"].get(id(self))
        if found is None:
            features = comfy.model_management.cast_to(self.features, x.dtype, x.device)
            rows = x.shape[0] // len(transformer_options["cond_or_uncond"])
            features = torch.cat([features if c == 0 else torch.zeros_like(features) for c in transformer_options["cond_or_uncond"]]).repeat_interleave(rows, dim=0)
            found = self.patcher.model.image_proj(features, state["timestep"].to(x.device))
            state["ip"][id(self)] = found
        return found


class IPSD3Block:
    """patches_replace["dit"][("double_block", i)]: the steps of _block_mixing of joint block i, with the IP attention of
    every active application added to the attention output of the image tokens, each scaled by its weight and its token mask."""
    def __init__(self, index, applications):
        self.index = index
        self.applications = applications

    def __call__(self, args, extra_args):
        transformer_options = args["transformer_options"]
        active = [a for a in self.applications if in_range(a.sigma_range, transformer_options)]
        if not active:
            return extra_args["original_block"](args)
        block = transformer_options[STATE]["diffusion_model"].joint_blocks[self.index]
        context_block, x_block = block.context_block, block.x_block
        context, x, c = args["txt"], args["img"], args["vec"]

        context_qkv, context_intermediates = context_block.pre_attention(context, c)
        if x_block.x_block_self_attn:
            x_qkv, x_qkv2, x_intermediates = x_block.pre_attention_x(x, c)
        else:
            x_qkv, x_intermediates = x_block.pre_attention(x, c)
        context_len = context_qkv[0].shape[1]
        qkv = tuple(AttentionTensorContainer(torch.cat((context_qkv[t], x_qkv[t]), dim=1)) for t in range(3))
        del context_qkv
        attn = optimized_attention(qkv[0], qkv[1], qkv[2], heads=x_block.attn.num_heads, preferred_attention=x_block.attn.comfy_attention, transformer_options=transformer_options)
        context_attn, x_attn = attn[:, :context_len], attn[:, context_len:]

        for a in active:
            image_tokens, t_emb = a.tokens(transformer_options, x)
            ip = a.patcher.model.ip_adapter[self.index](image_tokens, t_emb, *x_qkv, x_block.attn.num_heads) * a.weight
            if a.mask is not None:
                ip = ip * token_mask(a.mask, transformer_options, ip)
            x_attn = x_attn + ip
        del x_qkv

        context = context_block.post_attention(context_attn, *context_intermediates) if not context_block.pre_only else None
        if x_block.x_block_self_attn:
            x_qkv2 = tuple(AttentionTensorContainer(t) for t in x_qkv2)
            attn2 = optimized_attention(x_qkv2[0], x_qkv2[1], x_qkv2[2], heads=x_block.attn2.num_heads, preferred_attention=x_block.attn2.comfy_attention, transformer_options=transformer_options)
            x = x_block.post_attention_x(x_attn, attn2, *x_intermediates)
        else:
            x = x_block.post_attention(x_attn, *x_intermediates)
        return {"txt": context, "img": x}

    def models(self):
        return [a.patcher for a in self.applications]


def apply_ipadapter_sd3(model, models, features, weight, start_at, end_at, mask):
    diffusion_model = model.get_model_object("diffusion_model")
    processors = models.patcher.model.ip_adapter
    if (not isinstance(diffusion_model, MMDiT) or len(diffusion_model.joint_blocks) != len(processors)
            or diffusion_model.hidden_size != processors[0].to_k_ip.out_features):
        raise Exception(f"[Inspire Pack] {models.file} is not an IPAdapter SD3.5 model for {base_name(model)}")

    model = model.clone()
    application = IPSD3Application(models.patcher, features, weight, sigma_range(model, start_at, end_at), mask_batch(mask))
    dit = model.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
    for i in range(len(processors)):
        previous = dit.get(("double_block", i))
        if previous is not None and not isinstance(previous, IPSD3Block):
            raise Exception(f"[Inspire Pack] Regional Adapter (IPAdapter SD3.5): joint block {i} is already replaced by another patch ({type(previous).__name__}), "
                            "which cannot be combined with it.")
        model.set_model_patch_replace(IPSD3Block(i, (previous.applications if previous else []) + [application]), "dit", "double_block", i)
    add_adapter_state(model)
    return model


def is_ipadapter_sd3(sd):
    return "time_embedding.linear_1.weight" in sd.get("image_proj", {}) and "0.norm_ip.linear.weight" in sd.get("ip_adapter", {})


def is_ipadapter_sd3_file(ipadapter_file):
    """Whether a file of models/ipadapter is the InstantX file for SD3.5 Large, by its keys. That file is a pickle: torch.load maps its
    tensors instead of reading them. load_ipadapter_sd3 reads no .safetensors file, so none is one."""
    if ipadapter_file.lower().endswith((".safetensors", ".sft")):
        return False
    return is_ipadapter_sd3(torch.load(folder_paths.get_full_path_or_raise("ipadapter", ipadapter_file), map_location="cpu", weights_only=True, mmap=True))


def load_ipadapter_sd3(ipadapter_file, clip_vision_file, cache_mode):
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("ipadapter", ipadapter_file), safe_load=True)
    if not is_ipadapter_sd3(sd):
        raise Exception(f"[Inspire Pack] {ipadapter_file} is not an IPAdapter SD3.5 model for SD3.5 Large")
    (clip_vision,) = load_adapter_models("IPAdapter SD3.5", cache_mode, clip_name=clip_vision_file)
    if clip_vision.model_type != "siglip_vision_model" or clip_vision.image_size != 384:
        raise Exception(f"[Inspire Pack] {clip_vision_file} is not the CLIP vision model of {ipadapter_file}: the InstantX SD3.5 file needs SigLIP so400m-patch14-384.")
    model = IPAdapterSD3(len({key.split(".")[0] for key in sd["ip_adapter"]}))
    model.load_state_dict({f"{part}.{key}": value for part in ("image_proj", "ip_adapter") for key, value in sd[part].items()}, strict=True, assign=True)
    return IPAdapterSD3Models(patcher(model), clip_vision, ipadapter_file)


def load_native_ipadapter(family, ipadapter_file, clip_vision_file, cache_mode):
    """The pipe of a FLUX.1 or SD3.5 preset of IPAdapter Model Helper."""
    load = {"IPAdapter FLUX": load_ipadapter_flux, "IPAdapter SD3.5": load_ipadapter_sd3}[family]
    return load(ipadapter_file, clip_vision_file, cache_mode)


NODE_CLASS_MAPPINGS = {
    "PulidPipeOptions //Inspire": PulidPipeOptions,
    "InstantIDPipeOptions //Inspire": InstantIDPipeOptions,
    "ReduxModelHelper //Inspire": ReduxModelHelper,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PulidPipeOptions //Inspire": "PuLID Pipe Options (Inspire)",
    "InstantIDPipeOptions //Inspire": "InstantID Pipe Options (Inspire)",
    "ReduxModelHelper //Inspire": "Redux Model Helper (Inspire)",
}
