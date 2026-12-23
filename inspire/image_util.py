import os

import torch
from PIL import ImageOps
try:
    import pillow_jxl      # noqa: F401
    jxl = True
except ImportError:
    jxl = False
import comfy
import folder_paths
from comfy_api.latest import InputImpl
import base64
from io import BytesIO
from .libs.utils import ByPassTypeTuple, empty_pil_tensor, empty_latent
from PIL import Image, ImageSequence
import numpy as np
import logging
import re
import json


def extract_first_number(s):
    match = re.search(r'\d+', s)
    return int(match.group()) if match else float('inf')


sort_methods = [
    "None",
    "Alphabetical (ASC)",
    "Alphabetical (DESC)",
    "Numerical (ASC)",
    "Numerical (DESC)",
    "Datetime (ASC)",
    "Datetime (DESC)"
]


def sort_by(items, base_path='.', method=None):
    def fullpath(x): return os.path.join(base_path, x)

    def get_timestamp(path):
        try:
            return os.path.getmtime(path)
        except FileNotFoundError:
            return float('-inf')

    if method == "Alphabetical (ASC)":
        return sorted(items)
    elif method == "Alphabetical (DESC)":
        return sorted(items, reverse=True)
    elif method == "Numerical (ASC)":
        return sorted(items, key=lambda x: extract_first_number(os.path.splitext(x)[0]))
    elif method == "Numerical (DESC)":
        return sorted(items, key=lambda x: extract_first_number(os.path.splitext(x)[0]), reverse=True)
    elif method == "Datetime (ASC)":
        return sorted(items, key=lambda x: get_timestamp(fullpath(x)))
    elif method == "Datetime (DESC)":
        return sorted(items, key=lambda x: get_timestamp(fullpath(x)), reverse=True)
    else:
        return items


def image_frames(image_path):
    with Image.open(image_path) as img:
        if img.format == 'PNG' and img.is_animated:
            # core Load Image reads an APNG with PyAV, and with Pillow only when PyAV gives no frame; Pillow does not blend the frames as the spec says
            components = InputImpl.VideoFromFile(image_path).get_components()
            if components.images.shape[0] > 0:
                if components.alpha is None:
                    return [(image[None,], None) for image in components.images]
                return [(image[None,], 1. - alpha[..., -1]) for image, alpha in zip(components.images, components.alpha)]

        frames = []
        size = None
        try:
            for i in [img] if img.format == 'MPO' else ImageSequence.Iterator(img):
                i = ImageOps.exif_transpose(i)
                size = size or i.size
                if i.size != size:
                    continue
                image = np.array(i.convert("RGB")).astype(np.float32) / 255.0
                image = torch.from_numpy(image)[None,]
                if 'A' in i.getbands():
                    mask = np.array(i.getchannel('A')).astype(np.float32) / 255.0
                    mask = 1. - torch.from_numpy(mask)
                else:
                    mask = None
                frames.append((image, mask))
        except (OSError, SyntaxError) as e:  # Pillow gives a SyntaxError for a broken chunk name of a PNG
            raise OSError(f"Cannot read '{image_path}': {e}") from e
        return frames


class LoadImagesFromDirBatch:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "directory": ("STRING", {"default": ""}),
            },
            "optional": {
                "image_load_cap": ("INT", {"default": 0, "min": 0, "step": 1}),
                "start_index": ("INT", {"default": 0, "min": -1, "max": 0xffffffffffffffff, "step": 1}),
                "load_always": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                "sort_method": (sort_methods,),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "STRING")
    RETURN_NAMES = ("images", "masks", "count", "image_paths_json")
    FUNCTION = "load_images"

    CATEGORY = "image"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if 'load_always' in kwargs and kwargs['load_always']:
            return float("NaN")
        else:
            return hash(frozenset(kwargs))

    def load_images(self, directory: str, image_load_cap: int = 0, start_index: int = 0, load_always=False, sort_method=None):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Directory '{directory}' cannot be found.")
        dir_files = os.listdir(directory)
        if len(dir_files) == 0:
            raise FileNotFoundError(f"No files in directory '{directory}'.")

        # Filter files by extension
        valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']
        if jxl:
            valid_extensions.append('.jxl')
        dir_files = [f for f in dir_files if any(f.lower().endswith(ext) for ext in valid_extensions)]

        dir_files = sort_by(dir_files, directory, sort_method)
        dir_files = [os.path.join(directory, x) for x in dir_files]

        # start at start_index
        dir_files = dir_files[start_index:]

        images = []
        masks = []
        image_paths = []

        limit_images = False
        if image_load_cap > 0:
            limit_images = True
        image_count = 0

        has_non_empty_mask = False

        for image_path in dir_files:
            if os.path.isdir(image_path):
                continue
            if limit_images and image_count >= image_load_cap:
                break
            for image, mask in image_frames(image_path):
                if mask is None:
                    mask = torch.zeros((64, 64), dtype=torch.float32, device="cpu")
                else:
                    has_non_empty_mask = True
                images.append(image)
                masks.append(mask)
            image_paths.append(image_path)
            image_count += 1

        if len(images) == 0:
            raise FileNotFoundError(f"No picture to load in directory '{directory}' from start_index {start_index}.")

        if len(images) == 1:
            return (images[0], masks[0], 1, json.dumps(image_paths), )

        else:
            image1 = images[0]
            batch_images = []
            batch_masks = []

            for image2 in images:
                if image1.shape[1:] != image2.shape[1:]:
                    image2 = comfy.utils.common_upscale(image2.movedim(-1, 1), image1.shape[2], image1.shape[1], "bilinear", "center").movedim(1, -1)
                batch_images.append(image2)

            for mask2 in masks:
                if has_non_empty_mask:
                    if image1.shape[1:3] != mask2.shape:
                        mask2 = comfy.utils.common_upscale(mask2.unsqueeze(0).unsqueeze(0), image1.shape[2], image1.shape[1], "bilinear", "center").squeeze(0)
                    else:
                        mask2 = mask2.unsqueeze(0)
                else:
                    mask2 = mask2.unsqueeze(0)

                batch_masks.append(mask2)

            return (torch.cat(batch_images), torch.cat(batch_masks), len(images), json.dumps(image_paths), )


def image_files(directory, image_load_cap=0, start_index=0, sort_method=None):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory '{directory}' cannot be found.")
    dir_files = os.listdir(directory)
    if len(dir_files) == 0:
        raise FileNotFoundError(f"No files in directory '{directory}'.")

    # Filter files by extension
    valid_extensions = ['.jpg', '.jpeg', '.png', '.webp']
    if jxl:
        valid_extensions.append('.jxl')
    dir_files = [f for f in dir_files if any(f.lower().endswith(ext) for ext in valid_extensions)]

    dir_files = sort_by(dir_files, directory, sort_method)
    dir_files = [os.path.join(directory, x) for x in dir_files]

    # start at start_index
    dir_files = [x for x in dir_files[start_index:] if not os.path.isdir(x)]

    return dir_files[:image_load_cap] if image_load_cap > 0 else dir_files


class LoadImagesFromDirList:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "directory": ("STRING", {"default": ""}),
            },
            "optional": {
                "image_load_cap": ("INT", {"default": 0, "min": 0, "step": 1}),
                "start_index": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "load_always": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                "sort_method": (sort_methods,),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("IMAGE", "MASK", "FILE PATH")
    OUTPUT_IS_LIST = (True, True, True)

    FUNCTION = "load_images"

    CATEGORY = "image"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if 'load_always' in kwargs and kwargs['load_always']:
            return float("NaN")
        else:
            return hash(frozenset(kwargs))

    def load_images(self, directory: str, image_load_cap: int = 0, start_index: int = 0, load_always=False, sort_method=None):
        images = []
        masks = []
        file_paths = []

        for image_path in image_files(directory, image_load_cap, start_index, sort_method):
            frames = image_frames(image_path)
            frame_masks = [torch.zeros((64, 64), dtype=torch.float32, device="cpu") if mask is None else mask for _, mask in frames]
            images.append(torch.cat([image for image, _ in frames]))
            masks.append(frame_masks[0] if len(frame_masks) == 1 else torch.stack(frame_masks))
            file_paths.append(str(image_path))

        return (images, masks, file_paths)


class LoadImageInspire:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        return {"required": {
                                "image": (sorted(files) + ["#DATA"], {"image_upload": True}),
                                "image_data": ("STRING", {"multiline": False}),
                            }
                }

    CATEGORY = "InspirePack/image"

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "load_image"

    def load_image(self, image, image_data):
        image_data = base64.b64decode(image_data.split(",")[1])
        i = Image.open(BytesIO(image_data))
        i = ImageOps.exif_transpose(i)
        image = i.convert("RGB")
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image)[None,]
        if 'A' in i.getbands():
            mask = np.array(i.getchannel('A')).astype(np.float32) / 255.0
            mask = 1. - torch.from_numpy(mask)
        else:
            mask = torch.zeros((64, 64), dtype=torch.float32, device="cpu")
        return (image, mask.unsqueeze(0))


class ChangeImageBatchSize:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                                "image": ("IMAGE",),
                                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "step": 1}),
                                "mode": (["simple"],)
                            }
                }

    CATEGORY = "InspirePack/Util"

    RETURN_TYPES = ("IMAGE", )
    FUNCTION = "doit"

    @staticmethod
    def resize_tensor(input_tensor, batch_size, mode):
        if mode == "simple":
            if len(input_tensor) < batch_size:
                last_frame = input_tensor[-1:].expand(batch_size - len(input_tensor), *input_tensor.shape[1:])
                output_tensor = torch.concat((input_tensor, last_frame), dim=0)
            else:
                output_tensor = input_tensor[:batch_size]
            return output_tensor
        else:
            logging.warning(f"[Inspire Pack] ChangeImage(Latent)BatchSize: Unknown mode `{mode}` - ignored")
            return input_tensor

    @staticmethod
    def doit(image, batch_size, mode):
        res = ChangeImageBatchSize.resize_tensor(image, batch_size, mode)
        return (res,)


class ChangeLatentBatchSize:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                                "latent": ("LATENT",),
                                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096, "step": 1}),
                                "mode": (["simple"],)
                            }
                }

    CATEGORY = "InspirePack/Util"

    RETURN_TYPES = ("LATENT", )
    FUNCTION = "doit"

    @staticmethod
    def doit(latent, batch_size, mode):
        res_latent = latent.copy()
        samples = res_latent['samples']
        samples = ChangeImageBatchSize.resize_tensor(samples, batch_size, mode)
        res_latent['samples'] = samples
        if 'noise_mask' in latent and len(latent['noise_mask']) > 1:
            noise_mask = comfy.utils.repeat_to_batch_size(latent['noise_mask'], len(latent['samples']))
            res_latent['noise_mask'] = ChangeImageBatchSize.resize_tensor(noise_mask, batch_size, mode)
        if 'batch_index' in latent:
            res_latent['batch_index'] = latent['batch_index'][:batch_size]
        return (res_latent,)


class ImageBatchSplitter:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "images": ("IMAGE",),
                    "split_count": ("INT", {"default": 4, "min": 0, "max": 50, "step": 1}),
                    },
                }

    RETURN_TYPES = ByPassTypeTuple(("IMAGE", ))
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Util"

    def doit(self, images, split_count):
        cnt = min(split_count, len(images))
        res = [image.unsqueeze(0) for image in images[:cnt]]

        if split_count >= len(images):
            lack_cnt = split_count - cnt + 1  # including remained
            empty_image = empty_pil_tensor()
            for x in range(0, lack_cnt):
                res.append(empty_image)
        elif cnt < len(images):
            remained_cnt = len(images) - cnt
            remained_image = images[-remained_cnt:]
            res.append(remained_image)

        return tuple(res)


class LatentBatchSplitter:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "latent": ("LATENT",),
                    "split_count": ("INT", {"default": 4, "min": 0, "max": 50, "step": 1}),
                    },
                }

    RETURN_TYPES = ByPassTypeTuple(("LATENT", ))
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Util"

    @staticmethod
    def latent_items(latent, start, end):
        items = latent.copy()
        items['samples'] = latent['samples'][start:end]
        if 'noise_mask' in latent and len(latent['noise_mask']) > 1:
            items['noise_mask'] = comfy.utils.repeat_to_batch_size(latent['noise_mask'], len(latent['samples']))[start:end]
        if 'batch_index' in latent:
            items['batch_index'] = latent['batch_index'][start:end]
        return items

    def doit(self, latent, split_count):
        samples = latent['samples']

        latent_base = latent.copy()
        del latent_base['samples']

        cnt = min(split_count, len(samples))
        res = [self.latent_items(latent, i, i + 1) for i in range(cnt)]

        if split_count >= len(samples):
            lack_cnt = split_count - cnt + 1  # including remained
            item = latent_base.copy()
            item['samples'] = empty_latent()

            for x in range(0, lack_cnt):
                res.append(item)

        elif cnt < len(samples):
            res.append(self.latent_items(latent, cnt, len(samples)))

        return tuple(res)


def top_k_colors(image_tensor, k, min_pixels):
    flattened_image = image_tensor.view(-1, image_tensor.size(-1))

    unique_colors, counts = torch.unique(flattened_image, dim=0, return_counts=True)

    sorted_counts, sorted_indices = torch.sort(counts, descending=True)
    sorted_colors = unique_colors[sorted_indices]

    filtered_colors = sorted_colors[sorted_counts >= min_pixels]

    return filtered_colors[:k]


def create_mask(image_tensor, color):
    mask_tensor = torch.zeros_like(image_tensor[:, :, :, 0])
    mask_tensor = torch.where(torch.all(image_tensor == color, dim=-1, keepdim=False), 1, mask_tensor)
    return mask_tensor


class ColorMapToMasks:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "color_map": ("IMAGE",),
                    "min_pixels": ("INT", {"default": 500, "min": 1, "max": 0xffffffffffffffff, "step": 1}),
                    "max_count": ("INT", {"default": 5, "min": 0, "max": 1000, "step": 1}),
                    },
                }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/Util"

    def doit(self, color_map, max_count, min_pixels):
        if len(color_map) > 1:
            logging.warning("[Inspire Pack] ColorMapToMasks - `color_map` can only be a single image. Only the first image will be processed. If you want to utilize the remaining images, convert the Image Batch to an Image List.")

        top_colors = top_k_colors(color_map[0], max_count, min_pixels)

        masks = None

        for color in top_colors:
            this_mask = create_mask(color_map[:1], color)
            if masks is None:
                masks = this_mask
            else:
                masks = torch.concat((masks, this_mask), dim=0)

        if masks is None:
            masks = torch.zeros_like(color_map[0, :, :, 0])
            masks = masks.unsqueeze(0)

        return (masks,)


class SelectNthMask:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "masks": ("MASK",),
                    "idx": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                    },
                }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "doit"
    CATEGORY = "InspirePack/Util"

    def doit(self, masks, idx):
        return (masks[idx].unsqueeze(0),)


NODE_CLASS_MAPPINGS = {
    "LoadImagesFromDir //Inspire": LoadImagesFromDirBatch,
    "LoadImageListFromDir //Inspire": LoadImagesFromDirList,
    "LoadImage //Inspire": LoadImageInspire,
    "ChangeImageBatchSize //Inspire": ChangeImageBatchSize,
    "ChangeLatentBatchSize //Inspire": ChangeLatentBatchSize,
    "ImageBatchSplitter //Inspire": ImageBatchSplitter,
    "LatentBatchSplitter //Inspire": LatentBatchSplitter,
    "ColorMapToMasks //Inspire": ColorMapToMasks,
    "SelectNthMask //Inspire": SelectNthMask
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImagesFromDir //Inspire": "Load Image Batch From Dir (Inspire)",
    "LoadImageListFromDir //Inspire": "Load Image List From Dir (Inspire)",
    "LoadImage //Inspire": "Load Image (Inspire)",
    "ChangeImageBatchSize //Inspire": "Change Image Batch Size (Inspire)",
    "ChangeLatentBatchSize //Inspire": "Change Latent Batch Size (Inspire)",
    "ImageBatchSplitter //Inspire": "Image Batch Splitter (Inspire)",
    "LatentBatchSplitter //Inspire": "Latent Batch Splitter (Inspire)",
    "ColorMapToMasks //Inspire": "Color Map To Masks (Inspire)",
    "SelectNthMask //Inspire": "Select Nth Mask (Inspire)"
}
