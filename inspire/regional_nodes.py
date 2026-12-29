import copy
import math
import traceback

import comfy
import comfy.hooks
import comfy.utils
import nodes
import torch
import re
import webcolors
from server import PromptServer

from . import prompt_support
from .libs import utils, common
from .lora_block_weight import CreateHookLBW, with_lbw

import logging

class RegionalPromptSimple:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "basic_pipe": ("BASIC_PIPE",),
                "mask": ("MASK",),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (common.get_schedulers(),),
                "wildcard_prompt": ("STRING", {"multiline": True, "dynamicPrompts": False, "placeholder": "wildcard prompt"}),
                "controlnet_in_pipe": ("BOOLEAN", {"default": False, "label_on": "Keep", "label_off": "Override"}),
                "sigma_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "variation_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "variation_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "variation_method": (["linear", "slerp"],),
                "scheduler_func_opt": ("SCHEDULER_FUNC",),
            }
        }

    RETURN_TYPES = ("REGIONAL_PROMPTS", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(basic_pipe, mask, cfg, sampler_name, scheduler, wildcard_prompt,
             controlnet_in_pipe=False, sigma_factor=1.0, variation_seed=0, variation_strength=0.0, variation_method='linear', scheduler_func_opt=None):
        if 'RegionalPrompt' not in nodes.NODE_CLASS_MAPPINGS:
            utils.try_install_custom_node('https://github.com/ltdrdata/ComfyUI-Impact-Pack',
                                          "To use 'RegionalPromptSimple' node, 'Impact Pack' extension is required.")
            raise Exception("[ERROR] To use RegionalPromptSimple, you need to install 'ComfyUI-Impact-Pack'")

        model, clip, vae, positive, negative = basic_pipe

        iwe = nodes.NODE_CLASS_MAPPINGS['ImpactWildcardEncode']()
        kap = nodes.NODE_CLASS_MAPPINGS['KSamplerAdvancedProvider']()
        rp = nodes.NODE_CLASS_MAPPINGS['RegionalPrompt']()

        if wildcard_prompt != "":
            model, clip, new_positive, _ = iwe.doit(model=model, clip=clip, populated_text=wildcard_prompt, seed=None)

            if controlnet_in_pipe:
                prev_cnet = None
                for t in positive:
                    if 'control' in t[1] and 'control_apply_to_uncond' in t[1]:
                        prev_cnet = t[1]['control'], t[1]['control_apply_to_uncond']
                        break

                if prev_cnet is not None:
                    for t in new_positive:
                        t[1]['control'] = prev_cnet[0]
                        t[1]['control_apply_to_uncond'] = prev_cnet[1]

        else:
            new_positive = positive

        basic_pipe = model, clip, vae, new_positive, negative

        sampler = kap.doit(cfg, sampler_name, scheduler, basic_pipe, sigma_factor=sigma_factor, scheduler_func_opt=scheduler_func_opt)[0]
        try:
            regional_prompts = rp.doit(mask, sampler, variation_seed=variation_seed, variation_strength=variation_strength, variation_method=variation_method)[0]
        except:
            raise Exception("[Inspire-Pack] ERROR: Impact Pack is outdated. Update Impact Pack to latest version to use this.")

        return (regional_prompts, )


def color_to_mask(color_mask, mask_color):
    try:
        if mask_color.startswith("#") or mask_color.isalpha():
            hex = mask_color[1:] if mask_color.startswith("#") else webcolors.name_to_hex(mask_color)[1:]
            selected = int(hex, 16)
        else:
            selected = int(mask_color, 10)
    except Exception:
        raise Exception("[ERROR] Invalid mask_color value. mask_color should be a color value for RGB")

    temp = (torch.clamp(color_mask, 0, 1.0) * 255.0).round().to(torch.int)
    temp = torch.bitwise_left_shift(temp[:, :, :, 0], 16) + torch.bitwise_left_shift(temp[:, :, :, 1], 8) + temp[:, :, :, 2]
    mask = torch.where(temp == selected, 1.0, 0.0)
    return mask


class RegionalPromptColorMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "basic_pipe": ("BASIC_PIPE",),
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (common.get_schedulers(),),
                "wildcard_prompt": ("STRING", {"multiline": True, "dynamicPrompts": False, "placeholder": "wildcard prompt"}),
                "controlnet_in_pipe": ("BOOLEAN", {"default": False, "label_on": "Keep", "label_off": "Override"}),
                "sigma_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "variation_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "variation_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "variation_method": (["linear", "slerp"],),
                "scheduler_func_opt": ("SCHEDULER_FUNC",),
            }
        }

    RETURN_TYPES = ("REGIONAL_PROMPTS", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(basic_pipe, color_mask, mask_color, cfg, sampler_name, scheduler, wildcard_prompt,
             controlnet_in_pipe=False, sigma_factor=1.0, variation_seed=0, variation_strength=0.0, variation_method="linear", scheduler_func_opt=None):
        mask = color_to_mask(color_mask, mask_color)
        rp = RegionalPromptSimple().doit(basic_pipe, mask, cfg, sampler_name, scheduler, wildcard_prompt, controlnet_in_pipe,
                                         sigma_factor=sigma_factor, variation_seed=variation_seed, variation_strength=variation_strength, variation_method=variation_method, scheduler_func_opt=scheduler_func_opt)[0]
        return rp, mask


class RegionalConditioningSimple:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP", ),
                "mask": ("MASK",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "set_cond_area": (["default", "mask bounds"],),
                "prompt": ("STRING", {"multiline": True, "placeholder": "prompt"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(clip, mask, strength, set_cond_area, prompt):
        conditioning = nodes.CLIPTextEncode().encode(clip, prompt)[0]
        conditioning = nodes.ConditioningSetMask().append(conditioning, mask, set_cond_area, strength)[0]
        return (conditioning, )


class RegionalConditioningColorMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP", ),
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "set_cond_area": (["default", "mask bounds"],),
                "prompt": ("STRING", {"multiline": True, "placeholder": "prompt"}),
            },
            "optional": {
                "dilation": ("INT", {"default": 0, "min": -512, "max": 512, "step": 1}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(clip, color_mask, mask_color, strength, set_cond_area, prompt, dilation=0):
        mask = color_to_mask(color_mask, mask_color)

        if dilation != 0:
            mask = utils.dilate_mask(mask, dilation)

        conditioning = nodes.CLIPTextEncode().encode(clip, prompt)[0]
        conditioning = nodes.ConditioningSetMask().append(conditioning, mask, set_cond_area, strength)[0]
        return conditioning, mask


class ToIPAdapterPipe:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ipadapter": ("IPADAPTER", ),
                "model": ("MODEL",),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION",),
                "insightface": ("INSIGHTFACE",),
            }
        }

    RETURN_TYPES = ("IPADAPTER_PIPE",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Util"

    @staticmethod
    def doit(ipadapter, model, clip_vision=None, insightface=None):
        pipe = ipadapter, model, clip_vision, insightface, lambda x: x

        return (pipe,)


class FromIPAdapterPipe:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ipadapter_pipe": ("IPADAPTER_PIPE", ),
            }
        }

    RETURN_TYPES = ("IPADAPTER", "MODEL", "CLIP_VISION", "INSIGHTFACE")
    RETURN_NAMES = ("ipadapter", "model", "clip_vision", "insight_face")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Util"

    def doit(self, ipadapter_pipe):
        ipadapter, model, clip_vision, insightface, _ = ipadapter_pipe
        return ipadapter, model, clip_vision, insightface


def own_replace_patches(model):
    """A clone of `model` to hand to an apply function of IPAdapter Plus or ComfyUI InstantID, with its own copy of each
    replace patch that keeps its entries in lists. Those functions add() to the patch they find on the model they are given, and since
    ComfyUI 0.14.0 a clone shares that object with the model it came from, which can be the cached output of a node."""
    model = model.clone()
    for patches in model.model_options["transformer_options"].get("patches_replace", {}).values():
        for key, patch in patches.items():
            state = getattr(patch, "__dict__", None)
            if state and any(isinstance(value, (list, dict)) for value in state.values()):
                patches[key] = copy.copy(patch)
                patches[key].__dict__.update(comfy.utils.deepcopy_list_dict(state))
    return model


class IPAdapterConditioning:
    def __init__(self, mask, weight, weight_type, noise=None, image=None, neg_image=None, embeds=None, start_at=0.0, end_at=1.0, combine_embeds='concat', unfold_batch=False, weight_v2=False, neg_embeds=None):
        self.mask = mask
        self.image = image
        self.neg_image = neg_image
        self.embeds = embeds
        self.neg_embeds = neg_embeds
        self.weight = weight
        self.noise = noise
        self.weight_type = weight_type
        self.start_at = start_at
        self.end_at = end_at
        self.unfold_batch = unfold_batch
        self.weight_v2 = weight_v2
        self.combine_embeds = combine_embeds

    def doit(self, ipadapter_pipe):
        ipadapter, model, clip_vision, insightface, _ = ipadapter_pipe

        if 'IPAdapterAdvanced' not in nodes.NODE_CLASS_MAPPINGS:
            utils.try_install_custom_node('https://github.com/cubiq/ComfyUI_IPAdapter_plus',
                                          "To use 'Regional IPAdapter' node, 'ComfyUI IPAdapter Plus' extension is required.")
            raise Exception("[ERROR] To use IPAdapterModelHelper, you need to install 'ComfyUI IPAdapter Plus'")

        model = own_replace_patches(model)
        if self.embeds is None:
            obj = nodes.NODE_CLASS_MAPPINGS['IPAdapterAdvanced']
            model = obj().apply_ipadapter(model=model, ipadapter=ipadapter, weight=self.weight, weight_type=self.weight_type,
                                          start_at=self.start_at, end_at=self.end_at, combine_embeds=self.combine_embeds,
                                          clip_vision=clip_vision, image=self.image, image_negative=self.neg_image, attn_mask=self.mask,
                                          insightface=insightface, weight_faceidv2=self.weight_v2)[0]
        else:
            obj = nodes.NODE_CLASS_MAPPINGS['IPAdapterEmbeds']
            model = obj().apply_ipadapter(model=model, ipadapter=ipadapter, pos_embed=self.embeds, weight=self.weight, weight_type=self.weight_type,
                                          start_at=self.start_at, end_at=self.end_at, neg_embed=self.neg_embeds,
                                          attn_mask=self.mask, clip_vision=clip_vision)[0]

        return model


def IPADAPTER_WEIGHT_TYPES():
    if 'IPAdapterAdvanced' not in nodes.NODE_CLASS_MAPPINGS:
        return ["IPAdapterPlus is not installed"]
    return nodes.NODE_CLASS_MAPPINGS['IPAdapterAdvanced']().INPUT_TYPES()['required']['weight_type'][0]


class RegionalIPAdapterMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),

                "image": ("IMAGE",),
                "weight": ("FLOAT", {"default": 0.7, "min": -1, "max": 3, "step": 0.05}),
                "noise": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "weight_type": (IPADAPTER_WEIGHT_TYPES(), ),
                "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_at": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "unfold_batch": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "faceid_v2": ("BOOLEAN", {"default": False}),
                "weight_v2": ("FLOAT", {"default": 1.0, "min": -1, "max": 3, "step": 0.05}),
                "combine_embeds": (["concat", "add", "subtract", "average", "norm average"],),
                "neg_image": ("IMAGE",),
            }
        }

    DEPRECATED = True
    RETURN_TYPES = ("REGIONAL_IPADAPTER", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(mask, image, weight, noise, weight_type, start_at=0.0, end_at=1.0, unfold_batch=False, faceid_v2=False, weight_v2=False, combine_embeds="concat", neg_image=None):
        cond = IPAdapterConditioning(mask, weight, weight_type, noise=noise, image=image, neg_image=neg_image, start_at=start_at, end_at=end_at, unfold_batch=unfold_batch, weight_v2=weight_v2, combine_embeds=combine_embeds)
        return (cond, )


class RegionalIPAdapterColorMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "image": ("IMAGE",),
                "weight": ("FLOAT", {"default": 0.7, "min": -1, "max": 3, "step": 0.05}),
                "noise": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "weight_type": (IPADAPTER_WEIGHT_TYPES(), ),
                "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_at": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "unfold_batch": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "faceid_v2": ("BOOLEAN", {"default": False }),
                "weight_v2": ("FLOAT", {"default": 1.0, "min": -1, "max": 3, "step": 0.05}),
                "combine_embeds": (["concat", "add", "subtract", "average", "norm average"],),
                "neg_image": ("IMAGE",),
            }
        }

    DEPRECATED = True
    RETURN_TYPES = ("REGIONAL_IPADAPTER", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(color_mask, mask_color, image, weight, noise, weight_type, start_at=0.0, end_at=1.0, unfold_batch=False, faceid_v2=False, weight_v2=False, combine_embeds="concat", neg_image=None):
        mask = color_to_mask(color_mask, mask_color)
        cond = IPAdapterConditioning(mask, weight, weight_type, noise=noise, image=image, neg_image=neg_image, start_at=start_at, end_at=end_at, unfold_batch=unfold_batch, weight_v2=weight_v2, combine_embeds=combine_embeds)
        return (cond, mask)


class RegionalIPAdapterEncodedMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),

                "embeds": ("EMBEDS",),
                "weight": ("FLOAT", {"default": 0.7, "min": -1, "max": 3, "step": 0.05}),
                "weight_type": (IPADAPTER_WEIGHT_TYPES(), ),
                "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_at": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "unfold_batch": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "neg_embeds": ("EMBEDS",),
            }
        }

    DEPRECATED = True
    RETURN_TYPES = ("REGIONAL_IPADAPTER", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(mask, embeds, weight, weight_type, start_at=0.0, end_at=1.0, unfold_batch=False, neg_embeds=None):
        cond = IPAdapterConditioning(mask, weight, weight_type, embeds=embeds, start_at=start_at, end_at=end_at, unfold_batch=unfold_batch, neg_embeds=neg_embeds)
        return (cond, )


class RegionalIPAdapterEncodedColorMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),

                "embeds": ("EMBEDS",),
                "weight": ("FLOAT", {"default": 0.7, "min": -1, "max": 3, "step": 0.05}),
                "weight_type": (IPADAPTER_WEIGHT_TYPES(), ),
                "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_at": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "unfold_batch": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "neg_embeds": ("EMBEDS",),
            }
        }

    DEPRECATED = True
    RETURN_TYPES = ("REGIONAL_IPADAPTER", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(color_mask, mask_color, embeds, weight, weight_type, start_at=0.0, end_at=1.0, unfold_batch=False, neg_embeds=None):
        mask = color_to_mask(color_mask, mask_color)
        cond = IPAdapterConditioning(mask, weight, weight_type, embeds=embeds, start_at=start_at, end_at=end_at, unfold_batch=unfold_batch, neg_embeds=neg_embeds)
        return (cond, mask)


class ApplyRegionalIPAdapters:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "ipadapter_pipe": ("IPADAPTER_PIPE",),
                    "regional_ipadapter1": ("REGIONAL_IPADAPTER", ),
                    },
                }

    DEPRECATED = True
    RETURN_TYPES = ("MODEL", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(**kwargs):
        ipadapter_pipe = kwargs['ipadapter_pipe']
        if isinstance(ipadapter_pipe, NativeIPAdapterPipe):
            raise Exception("[Inspire Pack] Apply Regional IPAdapters: a FLUX.1 or SD3.5 preset of IPAdapter Model Helper is applied by "
                            "Regional Adapter and Apply Regional Adapters.")
        ipadapter, model, clip_vision, insightface, lora_loader = ipadapter_pipe

        del kwargs['ipadapter_pipe']

        for k, v in kwargs.items():
            ipadapter_pipe = ipadapter, model, clip_vision, insightface, lora_loader
            model = v.doit(ipadapter_pipe)

        return (model, )


class RegionalAdapter:
    """A REGIONAL_ADAPTER entry for the region of `mask`, or for the whole picture without one. Each part may be None.
    `apply_model(model, mask) -> model` applies the adapter in `mask`, or over the whole picture with None. For an entry with a mask, `adapter_scope` region uses only the `transformer_options` and wrappers that it adds.
    `apply_conditioning(prompt) -> prompt` adds to the prompt itself.
    `region_conditioning(positive, negative) -> (positive, negative)` gives the region its own copies of both.
    `region_hooks(model) -> HOOKS` changes `model` in the model calls of the region only.
    `region_prompt` is the CONDITIONING that the region has in place of `positive`."""
    def __init__(self, mask, apply_model=None, apply_conditioning=None, region_conditioning=None, region_hooks=None, region_prompt=None):
        self.mask = mask
        self.apply_model = apply_model
        self.apply_conditioning = apply_conditioning
        self.region_conditioning = region_conditioning
        self.region_hooks = region_hooks
        self.region_prompt = region_prompt


# The pipe type of each kind of adapter: IPAdapter Model Helper gives IPADAPTER_PIPE, the helper of each other kind the pipe of its
# kind. Regional Adapter takes any of them.
adapter_pipes = {"IPAdapter": "IPADAPTER_PIPE", "PuLID": "PULID_PIPE", "InstantID": "INSTANTID_PIPE", "Redux": "REDUX_PIPE"}


def require_image(family, image):
    if image is None:
        raise Exception(f"[Inspire Pack] Regional Adapter ({family}): link `image`, the reference picture.")


class IPAdapterPipe(tuple):
    """An IPADAPTER_PIPE of IPAdapter Plus with the settings of IPAdapter Pipe Options. It is still the tuple of the five values of
    the pipe for the nodes that unpack one."""
    def __new__(cls, pipe, weight_type, weight_v2=1.0, combine_embeds="concat", neg_image=None, embeds=None, neg_embeds=None):
        self = super().__new__(cls, pipe)
        self.weight_type = weight_type
        self.weight_v2 = weight_v2
        self.combine_embeds = combine_embeds
        self.neg_image = neg_image
        self.embeds = embeds
        self.neg_embeds = neg_embeds
        return self

    def entry(self, image, mask, weight, start_at, end_at):
        """IPAdapter Plus as Regional IPAdapter Mask or, with embeds, as Regional IPAdapter Encoded Mask applies it, on the model
        that Apply Regional Adapters hands it."""
        if self.embeds is None:
            require_image("IPAdapter Plus", image)
        ipadapter, _, clip_vision, insightface, lora_loader = self

        def apply_model(model, mask):
            cond = IPAdapterConditioning(mask, weight, self.weight_type, image=image, neg_image=self.neg_image, embeds=self.embeds, start_at=start_at, end_at=end_at,
                                         combine_embeds=self.combine_embeds, weight_v2=self.weight_v2, neg_embeds=self.neg_embeds)
            return cond.doit((ipadapter, model, clip_vision, insightface, lora_loader))

        return RegionalAdapter(mask, apply_model=apply_model)


class NativeIPAdapterPipe(tuple):
    """The IPADAPTER_PIPE of a FLUX.1 or SD3.5 preset of IPAdapter Model Helper, an IP-Adapter that Inspire implements itself: the
    five values of a pipe, with no IPAdapter Plus model and no InsightFace, for the nodes that unpack one, and the pipe of its kind,
    which makes the entries."""
    def __new__(cls, kind_pipe, model, clip_vision):
        self = super().__new__(cls, (None, model, clip_vision, None, lambda x: x))
        self.kind_pipe = kind_pipe
        return self

    def entry(self, image, mask, weight, start_at, end_at):
        return self.kind_pipe.entry(image, mask, weight, start_at, end_at)


class IPAdapterPipeOptions:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ipadapter_pipe": ("IPADAPTER_PIPE",),
                "weight_type": (IPADAPTER_WEIGHT_TYPES(), ),
                "weight_v2": ("FLOAT", {"default": 1.0, "min": -1, "max": 3, "step": 0.05}),
                "combine_embeds": (["concat", "add", "subtract", "average", "norm average"],),
            },
            "optional": {
                "neg_image": ("IMAGE",),
                "embeds": ("EMBEDS",),
                "neg_embeds": ("EMBEDS",),
            }
        }

    RETURN_TYPES = ("IPADAPTER_PIPE",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(ipadapter_pipe, weight_type, weight_v2, combine_embeds, neg_image=None, embeds=None, neg_embeds=None):
        if isinstance(ipadapter_pipe, NativeIPAdapterPipe):
            logging.warning("[Inspire Pack] IPAdapter Pipe Options: these are options of IPAdapter Plus; the FLUX.1 and SD3.5 presets do not use them.")
            return (ipadapter_pipe, )
        return (IPAdapterPipe(ipadapter_pipe, weight_type, weight_v2, combine_embeds, neg_image, embeds, neg_embeds), )


def adapter_entry(adapter_pipe, image, mask, weight, start_at, end_at):
    """The REGIONAL_ADAPTER entry of one reference from the pipe of any kind of adapter. A plain IPADAPTER_PIPE, which no
    IPAdapter Pipe Options has passed, has the settings of Regional IPAdapter Mask by default."""
    if type(adapter_pipe) is tuple:
        adapter_pipe = IPAdapterPipe(adapter_pipe, IPADAPTER_WEIGHT_TYPES()[0])
    return adapter_pipe.entry(image, mask, weight, start_at, end_at)


class RegionalAdapterNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "adapter_pipe": (",".join(adapter_pipes.values()),),
                "weight": ("FLOAT", {"default": 1.0, "min": -1.0, "max": 5.0, "step": 0.05,
                                     "tooltip": "1.0 fits most kinds. IPAdapter Plus: 0.7, as Regional IPAdapter Mask. InstantID: 0.8, as Apply InstantID. IPAdapter SD3.5: 0.5. "
                                                "IPAdapter FLUX with the InstantX file: 1.0 with end_at 0.7, a later end_at lays vertical stripes over the picture. "
                                                "IPAdapter FLUX with an XLabs file: 1.0 gives muddy pictures at cfg 1, use 0.6, or 0.92 with cfg 3.5 and an empty negative prompt."}),
                "start_at": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "end_at": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "The reference picture. An IPAdapter pipe with embeds does not read it."}),
                "mask": ("MASK", {"tooltip": "The region. Without it the entry covers the whole picture."}),
            }
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(adapter_pipe, weight, start_at, end_at, image=None, mask=None):
        return (adapter_entry(adapter_pipe, image, mask, weight, start_at, end_at), )


class RegionalAdapterColorMaskNode:
    @classmethod
    def INPUT_TYPES(s):
        inputs = RegionalAdapterNode.INPUT_TYPES()
        required = inputs["required"]
        return {
            "required": {
                "adapter_pipe": required["adapter_pipe"],
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "weight": required["weight"],
                "start_at": required["start_at"],
                "end_at": required["end_at"],
            },
            "optional": {
                "image": inputs["optional"]["image"],
            }
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(adapter_pipe, color_mask, mask_color, weight, start_at, end_at, image=None):
        mask = color_to_mask(color_mask, mask_color)
        return adapter_entry(adapter_pipe, image, mask, weight, start_at, end_at), mask


def patches_on_top(model_with_loras, model):
    return {key: patches[len(model.patches.get(key, [])):] for key, patches in model_with_loras.patches.items()}


def hooks_of_patches(patches):
    # a WeightHook has one strength and one patch for each key, so the patches of a key go into hooks one after the other
    weights = {}
    for key, key_patches in patches.items():
        for place, (strength, patch, _, offset, function) in enumerate(key_patches):
            if strength != 0:  # a hook costs the region a model call per step, also at strength 0
                target = key if offset is None and function is None else (key, offset, function)
                weights.setdefault((place, strength), {})[target] = patch

    hooks = comfy.hooks.HookGroup()
    for place, strength in sorted(weights):
        hook = comfy.hooks.WeightHook(strength_model=strength)
        hook.weights = weights[place, strength]
        hook.need_weight_init = False
        hooks.add(hook)
    return hooks


def with_hooks(prompts, hooks):
    # the sampler runs a conditioning with an empty HookGroup apart from those without one
    return comfy.hooks.set_conds_props(prompts, 1.0, "default", hooks=hooks or None)


def with_adapter(prompts, name, regional_adapter, model):
    whole, cut = ([[item for item in prompt if ("area" in item[1]) == has_area] for prompt in prompts] for has_area in (False, True))
    if any(whole):
        mask_without_its_values = (regional_adapter.mask > 0).to(regional_adapter.mask.dtype)
        whole = with_hooks(whole, hooks_of_adapter(name, regional_adapter, model, mask_without_its_values))
    if any(cut):
        # the sampler cuts the mask of a prompt to its area, while an adapter would stretch its own mask to that area
        cut = with_hooks(cut, hooks_of_adapter(name, regional_adapter, model, None))
    return [on_the_whole_picture + on_a_cut for on_the_whole_picture, on_a_cut in zip(whole, cut)]


def hooks_of_adapter(name, regional_adapter, model, mask):
    without_patches = model.clone()
    without_patches.model_options = {"transformer_options": {}}
    without_patches.wrappers = {}
    adapted = regional_adapter.apply_model(without_patches, mask)
    options = adapted.model_options["transformer_options"]

    replaced = model.model_options["transformer_options"].get("patches_replace", {})
    if any(blocks.keys() & replaced.get(kind, {}).keys() for kind, blocks in options.get("patches_replace", {}).items()):
        raise Exception(f"[Inspire Pack] Apply Regional Adapters: {name} cannot run in its region only, because the MODEL already replaces blocks that this adapter replaces, "
                        "by an adapter from a node before this one or by an entry without a mask, and ComfyUI would use that one alone. "
                        "Set `adapter_scope` to `model`, or link the other adapter to this node with a mask.")

    hooks = comfy.hooks.HookGroup()
    hooks.add(comfy.hooks.TransformerOptionsHook({**options, "wrappers": adapted.wrappers}, hook_scope=comfy.hooks.EnumHookScope.HookedOnly))
    hooks.add(comfy.hooks.AdditionalModelsHook(adapted.model_patches_models()))
    return hooks


class RegionalWildcardEncode:
    @classmethod
    def INPUT_TYPES(s):
        required = prompt_support.WildcardEncodeInspire.INPUT_TYPES()["required"]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The MODEL that is also linked to Apply Regional Adapters. The LoRAs of the tags are matched to its weights, and it stays without them."}),
                "clip": ("CLIP", {"tooltip": "Encodes the prompt of the region, with the LoRAs of the tags on a copy of it."}),
                "mask": ("MASK",),
                "wildcard_text": required["wildcard_text"],
                "populated_text": required["populated_text"],
                "mode": required["mode"],
                "Select to add LoRA": required["Select to add LoRA"],
                "Select to add Wildcard": required["Select to add Wildcard"],
                "seed": required["seed"],
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    DESCRIPTION = ("Wildcard Encode for the region of a mask: the region gets its own prompt and the LoRAs of its `<lora:name:strength>` tags. Apply Regional Adapters applies it. "
                   "The text is the whole prompt of the region. Without tags the region gets a prompt of its own only.")

    @staticmethod
    def doit(model, clip, mask, populated_text, mode, seed, unique_id, **kwargs):
        if 'ImpactWildcardEncode' not in nodes.NODE_CLASS_MAPPINGS:
            utils.try_install_custom_node('https://github.com/ltdrdata/ComfyUI-Impact-Pack',
                                          "To use 'Regional Wildcard Encode (Inspire)' node, 'Impact Pack' extension is required.")
            raise Exception("[ERROR] To use 'Regional Wildcard Encode (Inspire)', you need to install 'Impact Pack'")

        processed = []
        model_with_loras, _, conditioning = nodes.NODE_CLASS_MAPPINGS['ImpactWildcardEncode'].process_with_loras(wildcard_opt=populated_text, model=model, clip=clip, seed=seed, processed=processed)

        if mode == 'populate':
            PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": unique_id, "widget_name": "populated_text", "type": "text", "data": processed[0]})

        if not model_with_loras.is_clone(model):
            raise Exception("[Inspire Pack] Regional Wildcard Encode: a LoRA with `LOADER=` in its tag cannot be limited to a region, because that loader gives another model. "
                            "Remove the tag and load the LoRA on the MODEL for Apply Regional Adapters. It then covers the whole picture.")
        if model_with_loras.object_patches != model.object_patches:
            raise Exception("[Inspire Pack] Regional Wildcard Encode: a LoRA of the tags cannot be limited to a region, because its file replaces a part of the model. "
                            "Remove its tag and load the LoRA on the MODEL for Apply Regional Adapters. It then covers the whole picture.")

        hooks = hooks_of_patches(patches_on_top(model_with_loras, model))
        return (RegionalAdapter(mask, region_hooks=lambda model: hooks, region_prompt=conditioning), )


class RegionalWildcardEncodeColorMask:
    @classmethod
    def INPUT_TYPES(s):
        inputs = RegionalWildcardEncode.INPUT_TYPES()
        required = inputs["required"]
        return {
            "required": {
                "model": required["model"],
                "clip": required["clip"],
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "wildcard_text": required["wildcard_text"],
                "populated_text": required["populated_text"],
                "mode": required["mode"],
                "Select to add LoRA": required["Select to add LoRA"],
                "Select to add Wildcard": required["Select to add Wildcard"],
                "seed": required["seed"],
            },
            "hidden": inputs["hidden"],
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    DESCRIPTION = ("Wildcard Encode for the region of a color in color_mask: the region gets its own prompt and the LoRAs of its `<lora:name:strength>` tags. Apply Regional Adapters applies it. "
                   "The text is the whole prompt of the region. Without tags the region gets a prompt of its own only.")

    @staticmethod
    def doit(model, clip, color_mask, mask_color, populated_text, mode, seed, unique_id, **kwargs):
        mask = color_to_mask(color_mask, mask_color)
        return RegionalWildcardEncode.doit(model, clip, mask, populated_text, mode, seed, unique_id)[0], mask


class RegionalLBW:
    @classmethod
    def INPUT_TYPES(s):
        strengths = CreateHookLBW.INPUT_TYPES()["required"]
        return {
            "required": {
                "lbw_model": ("LBW_MODEL",),
                "clip": ("CLIP",),
                "mask": ("MASK",),
                "strength_model": strengths["strength_model"],
                "strength_clip": strengths["strength_clip"],
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip": "The prompt of the region, with the trigger words of its LoRAs."}),
            }
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    DESCRIPTION = ("Give the region of a mask its own prompt and the LoRAs of an LBW_MODEL with their block weights. Apply Regional Adapters applies it. "
                   "The LoRAs go on the diffusion model at strength_model and on the text encoder that encodes `text` at strength_clip.")

    @staticmethod
    def doit(lbw_model, clip, mask, strength_model, strength_clip, text):
        conditioning = nodes.CLIPTextEncode().encode(with_lbw(clip, lbw_model, 'strength_clip', strength_clip), text)[0]

        def region_hooks(model):
            return hooks_of_patches(patches_on_top(with_lbw(model, lbw_model, 'strength_model', strength_model), model))

        return (RegionalAdapter(mask, region_hooks=region_hooks, region_prompt=conditioning), )


class RegionalLBWColorMask:
    @classmethod
    def INPUT_TYPES(s):
        required = RegionalLBW.INPUT_TYPES()["required"]
        return {
            "required": {
                "lbw_model": required["lbw_model"],
                "clip": required["clip"],
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),
                "strength_model": required["strength_model"],
                "strength_clip": required["strength_clip"],
                "text": required["text"],
            }
        }

    RETURN_TYPES = ("REGIONAL_ADAPTER", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    DESCRIPTION = ("Give the region of a color in color_mask its own prompt and the LoRAs of an LBW_MODEL with their block weights. Apply Regional Adapters applies it. "
                   "The LoRAs go on the diffusion model at strength_model and on the text encoder that encodes `text` at strength_clip.")

    @staticmethod
    def doit(lbw_model, clip, color_mask, mask_color, strength_model, strength_clip, text):
        mask = color_to_mask(color_mask, mask_color)
        return RegionalLBW.doit(lbw_model, clip, mask, strength_model, strength_clip, text)[0], mask


def at_one_size(masks):
    # the sampler stretches every mask to the latent and repeats its frames over the batch
    size = max(mask.shape[-2] for mask in masks), max(mask.shape[-1] for mask in masks)
    masks = [torch.nn.functional.interpolate(mask.reshape(-1, 1, *mask.shape[-2:]), size=size, mode="bilinear").squeeze(1) for mask in masks]
    frames = math.lcm(*(mask.shape[0] for mask in masks))
    return [comfy.utils.repeat_to_batch_size(mask, frames) for mask in masks]


# blurred masks that cover the picture add up to 1 within about 0.00003 in float32, and one step of an 8 bit mask is 0.004
LEAST_UNCOVERED = 1e-4


def uncovered_area(masks):
    rest = 1.0
    for mask in at_one_size(masks):
        rest = rest - mask
    return torch.clamp(rest, 0.0, 1.0)


def limited_to(mask, prompt, above=0.0):
    limited = []
    for cond, values in prompt:
        own, new = at_one_size([values.get("mask", torch.ones(1, 1)).to(mask.device), mask])
        inside = own * new
        if inside.max() > above:
            # an adapter and a ControlNet stretch their mask and picture to what a model call sees, so the call is not cut to the bounds of the mask
            limited.append([cond, values | {"mask": inside, "set_area_to_bounds": False}])
    return limited


class ApplyRegionalAdapters:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "model": ("MODEL",),
                    },
                "optional": {
                    "positive": ("CONDITIONING",),
                    "negative": ("CONDITIONING",),
                    "regional_adapter1": ("REGIONAL_ADAPTER", ),
                    "adapter_scope": (["model", "region"], {"default": "model", "tooltip":
                                      "model: an adapter with a mask runs in the model calls of all regions, and its mask limits where it adds its reference. "
                                      "region: it adds its reference in the area of its mask too, but runs in the model calls of its own region only. "
                                      "This needs `positive` and `negative` linked, and each such region takes a model call of its own per step. "
                                      "An adapter that a node after this one puts on the same blocks of the MODEL takes its place, without an error. "
                                      "An adapter without a mask is on the MODEL with either value."}),
                    },
                }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("MODEL", "positive", "negative")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(model, positive=None, negative=None, adapter_scope="model", **kwargs):
        lora_regions = {name for name, x in kwargs.items() if x.region_hooks is not None}
        adapter_regions = {name for name, x in kwargs.items() if adapter_scope == "region" and x.apply_model is not None and x.mask is not None}
        hooked = lora_regions | adapter_regions

        copying = {name: x for name, x in kwargs.items() if x.region_conditioning is not None or name in hooked}
        for name, x in kwargs.items():
            if name in copying and (positive is None or negative is None):
                reason = "it changes the prompt" if x.region_conditioning is not None or x.region_hooks is not None else "with `adapter_scope` region the prompts carry its adapter"
                raise Exception(f"[Inspire Pack] Apply Regional Adapters: {name} needs `positive` and `negative` linked, because {reason}.")
            if x.apply_conditioning is not None and positive is None:
                raise Exception(f"[Inspire Pack] Apply Regional Adapters: {name} needs `positive` linked, because it changes the prompt.")

        def with_additions(prompt):
            for regional_adapter in kwargs.values():
                if regional_adapter.apply_conditioning is not None:
                    prompt = regional_adapter.apply_conditioning(prompt)
            return prompt

        for name, regional_adapter in kwargs.items():
            if regional_adapter.apply_model is not None and name not in adapter_regions:
                model = regional_adapter.apply_model(model, regional_adapter.mask)
        positive = with_additions(positive)

        if not copying:
            return model, positive, negative

        positives, negatives = [], []
        for name, regional_adapter in copying.items():
            region_positive = positive if regional_adapter.region_prompt is None else with_additions(regional_adapter.region_prompt)
            region_negative = negative
            if regional_adapter.region_conditioning is not None:
                region_positive, region_negative = regional_adapter.region_conditioning(region_positive, region_negative)
            if regional_adapter.mask is not None:
                region_positive = limited_to(regional_adapter.mask, region_positive)
                # the sampler averages the copies that lie on one place, so a negative copy without a mask would weaken the hooks of a region
                if hooked:
                    region_negative = limited_to(regional_adapter.mask, region_negative)
            if name in lora_regions:
                region_positive, region_negative = with_hooks([region_positive, region_negative], regional_adapter.region_hooks(model))
            if name in adapter_regions:
                region_positive, region_negative = with_adapter([region_positive, region_negative], name, regional_adapter, model)
            positives += region_positive
            negatives += region_negative

        # without the plain prompt on the area that no region covers, the whole picture turns grey;
        # a copy without a mask covers the whole picture
        masks = [x.mask for x in copying.values()]
        if all(mask is not None for mask in masks):
            rest = uncovered_area(masks)
            positives += limited_to(rest, positive, above=LEAST_UNCOVERED)
            if hooked:
                negatives += limited_to(rest, negative, above=LEAST_UNCOVERED)

        return model, positives, negatives


class RegionalSeedExplorerMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK",),

                "noise": ("NOISE_IMAGE",),
                "seed_prompt": ("STRING", {"multiline": True, "dynamicPrompts": False, "pysssss.autocomplete": False}),
                "enable_additional": ("BOOLEAN", {"default": True, "label_on": "true", "label_off": "false"}),
                "additional_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "additional_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "noise_mode": (["GPU(=A1111)", "CPU"],),
            },
            "optional":
                {"variation_method": (["linear", "slerp"],), }
        }

    RETURN_TYPES = ("NOISE_IMAGE",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(mask, noise, seed_prompt, enable_additional, additional_seed, additional_strength, noise_mode, variation_method='linear'):
        device = comfy.model_management.get_torch_device()
        noise_device = "cpu" if noise_mode == "CPU" else device

        noise = noise.to(device)
        mask = mask.to(device)

        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)

        mask = torch.nn.functional.interpolate(mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])), size=noise.shape[-2:], mode="bilinear").squeeze(0)

        try:
            seed_prompt = seed_prompt.replace("\n", "")
            items = seed_prompt.strip().split(",")

            if items == ['']:
                items = []

            if enable_additional:
                items.append((additional_seed, additional_strength))

            noise = prompt_support.SeedExplorer.apply_variation(noise, items, noise_device, mask, variation_method=variation_method)
        except Exception:
            logging.error("[Inspire Pack] IGNORED: RegionalSeedExplorerMask is failed.")
            traceback.print_exc()

        noise = noise.cpu()
        mask.cpu()
        return (noise,)


class RegionalSeedExplorerColorMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "color_mask": ("IMAGE",),
                "mask_color": ("STRING", {"multiline": False, "default": "#FFFFFF"}),

                "noise": ("NOISE_IMAGE",),
                "seed_prompt": ("STRING", {"multiline": True, "dynamicPrompts": False, "pysssss.autocomplete": False}),
                "enable_additional": ("BOOLEAN", {"default": True, "label_on": "true", "label_off": "false"}),
                "additional_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "additional_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "noise_mode": (["GPU(=A1111)", "CPU"],),
            },
            "optional":
                {"variation_method": (["linear", "slerp"],), }
        }

    RETURN_TYPES = ("NOISE_IMAGE", "MASK")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(color_mask, mask_color, noise, seed_prompt, enable_additional, additional_seed, additional_strength, noise_mode, variation_method='linear'):
        device = comfy.model_management.get_torch_device()
        noise_device = "cpu" if noise_mode == "CPU" else device

        color_mask = color_mask.to(device)
        noise = noise.to(device)

        mask = color_to_mask(color_mask, mask_color)
        original_mask = mask
        mask = torch.nn.functional.interpolate(mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])), size=noise.shape[-2:], mode="bilinear").squeeze(0)

        mask = mask.to(device)

        try:
            seed_prompt = seed_prompt.replace("\n", "")
            items = seed_prompt.strip().split(",")

            if items == ['']:
                items = []

            if enable_additional:
                items.append((additional_seed, additional_strength))

            noise = prompt_support.SeedExplorer.apply_variation(noise, items, noise_device, mask, variation_method=variation_method)
        except Exception:
            logging.error("[Inspire Pack] IGNORED: RegionalSeedExplorerColorMask is failed.")
            traceback.print_exc()

        color_mask.cpu()
        noise = noise.cpu()
        original_mask = original_mask.cpu()
        return (noise, original_mask)


class ColorMaskToDepthMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "color_mask": ("IMAGE",),
                "spec": ("STRING", {"multiline": True, "default": "#FF0000:1.0\n#000000:1.0"}),
                "base_value": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0}),
                "dilation": ("INT", {"default": 0, "min": -512, "max": 512, "step": 1}),
                "flatten_method": (["override", "sum", "max"],),
            },
        }

    RETURN_TYPES = ("MASK", )
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    def doit(self, color_mask, spec, base_value, dilation, flatten_method):
        specs = spec.split('\n')
        pat = re.compile("(?P<color_code>#[0-9A-Fa-f]+):(?P<cfg>[0-9]+(.[0-9]*)?)")

        masks = [torch.ones((1, color_mask.shape[1], color_mask.shape[2])) * base_value]
        for x in specs:
            match = pat.match(x.strip())
            if match:
                mask = color_to_mask(color_mask=color_mask, mask_color=match['color_code']) * float(match['cfg'])
                mask = utils.dilate_mask(mask, dilation)
                masks.append(mask)
            elif x.strip():
                logging.warning(f"[Inspire Pack] Color Mask To Depth Mask: skipped '{x.strip()}' of spec, which is not '#RRGGBB:value'.")

        if masks:
            masks = torch.cat(masks, dim=0)
            if flatten_method == 'override':
                masks = utils.flatten_non_zero_override(masks)
            elif flatten_method == 'max':
                masks = torch.max(masks, dim=0)[0]
            else:  # flatten_method == 'sum':
                masks = torch.sum(masks, dim=0)

            masks = torch.clamp(masks, min=0.0, max=1.0)
            masks = masks.unsqueeze(0)
        else:
            masks = torch.tensor([])

        return (masks, )


class RegionalCFG:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"model": ("MODEL",),
                             "mask": ("MASK",),
                             }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Regional"

    @staticmethod
    def doit(model, mask):
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif len(mask.shape) == 3:
            mask = mask.unsqueeze(0)

        size = None

        def regional_cfg(args):
            nonlocal mask
            nonlocal size

            x = args['input']

            if mask.device != x.device:
                mask = mask.to(x.device)

            if size != x.shape[-2:]:
                size = x.shape[-2:]
                mask = torch.nn.functional.interpolate(mask, size=size, mode='bilinear', align_corners=False)

            cond_pred = args["cond_denoised"]
            uncond_pred = args["uncond_denoised"]
            cond_scale = args["cond_scale"]

            cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale * mask

            return x - cfg_result

        m = model.clone()
        # at cfg 1.0 ComfyUI skips the negative prompt, which every part of the mask that is not 1 needs
        m.set_model_sampler_cfg_function(regional_cfg, disable_cfg1_optimization=bool((mask != 1).any()))
        return (m,)


NODE_CLASS_MAPPINGS = {
    "RegionalPromptSimple //Inspire": RegionalPromptSimple,
    "RegionalPromptColorMask //Inspire": RegionalPromptColorMask,
    "RegionalConditioningSimple //Inspire": RegionalConditioningSimple,
    "RegionalConditioningColorMask //Inspire": RegionalConditioningColorMask,
    "RegionalIPAdapterMask //Inspire": RegionalIPAdapterMask,
    "RegionalIPAdapterColorMask //Inspire": RegionalIPAdapterColorMask,
    "RegionalIPAdapterEncodedMask //Inspire": RegionalIPAdapterEncodedMask,
    "RegionalIPAdapterEncodedColorMask //Inspire": RegionalIPAdapterEncodedColorMask,
    "RegionalSeedExplorerMask //Inspire": RegionalSeedExplorerMask,
    "RegionalSeedExplorerColorMask //Inspire": RegionalSeedExplorerColorMask,
    "ToIPAdapterPipe //Inspire": ToIPAdapterPipe,
    "FromIPAdapterPipe //Inspire": FromIPAdapterPipe,
    "ApplyRegionalIPAdapters //Inspire": ApplyRegionalIPAdapters,
    "ApplyRegionalAdapters //Inspire": ApplyRegionalAdapters,
    "RegionalAdapter //Inspire": RegionalAdapterNode,
    "RegionalAdapterColorMask //Inspire": RegionalAdapterColorMaskNode,
    "RegionalWildcardEncode //Inspire": RegionalWildcardEncode,
    "RegionalWildcardEncodeColorMask //Inspire": RegionalWildcardEncodeColorMask,
    "RegionalLBW //Inspire": RegionalLBW,
    "RegionalLBWColorMask //Inspire": RegionalLBWColorMask,
    "IPAdapterPipeOptions //Inspire": IPAdapterPipeOptions,
    "RegionalCFG //Inspire": RegionalCFG,
    "ColorMaskToDepthMask //Inspire": ColorMaskToDepthMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RegionalPromptSimple //Inspire": "Regional Prompt Simple (Inspire)",
    "RegionalPromptColorMask //Inspire": "Regional Prompt By Color Mask (Inspire)",
    "RegionalConditioningSimple //Inspire": "Regional Conditioning Simple (Inspire)",
    "RegionalConditioningColorMask //Inspire": "Regional Conditioning By Color Mask (Inspire)",
    "RegionalIPAdapterMask //Inspire": "Regional IPAdapter Mask (Inspire)",
    "RegionalIPAdapterColorMask //Inspire": "Regional IPAdapter By Color Mask (Inspire)",
    "RegionalIPAdapterEncodedMask //Inspire": "Regional IPAdapter Encoded Mask (Inspire)",
    "RegionalIPAdapterEncodedColorMask //Inspire": "Regional IPAdapter Encoded By Color Mask (Inspire)",
    "RegionalSeedExplorerMask //Inspire": "Regional Seed Explorer By Mask (Inspire)",
    "RegionalSeedExplorerColorMask //Inspire": "Regional Seed Explorer By Color Mask (Inspire)",
    "ToIPAdapterPipe //Inspire": "ToIPAdapterPipe (Inspire)",
    "FromIPAdapterPipe //Inspire": "FromIPAdapterPipe (Inspire)",
    "ApplyRegionalIPAdapters //Inspire": "Apply Regional IPAdapters (Inspire)",
    "ApplyRegionalAdapters //Inspire": "Apply Regional Adapters (Inspire)",
    "RegionalAdapter //Inspire": "Regional Adapter (Inspire)",
    "RegionalAdapterColorMask //Inspire": "Regional Adapter By Color Mask (Inspire)",
    "RegionalWildcardEncode //Inspire": "Regional Wildcard Encode (Inspire)",
    "RegionalWildcardEncodeColorMask //Inspire": "Regional Wildcard Encode By Color Mask (Inspire)",
    "RegionalLBW //Inspire": "Regional LoRA Block Weight (Inspire)",
    "RegionalLBWColorMask //Inspire": "Regional LoRA Block Weight By Color Mask (Inspire)",
    "IPAdapterPipeOptions //Inspire": "IPAdapter Pipe Options (Inspire)",
    "RegionalCFG //Inspire": "Regional CFG (Inspire)",
    "ColorMaskToDepthMask //Inspire": "Color Mask To Depth Mask (Inspire)",
}
