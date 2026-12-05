import folder_paths
import comfy.utils
import comfy.lora
import comfy.hooks
import comfy.weight_adapter
import os
import torch
import numpy as np
import nodes
import re
import json
import yaml
from comfy.cli_args import args
from safetensors.torch import safe_open
import ast
import logging

from comfy_execution.utils import get_executing_context
from server import PromptServer
from .libs import utils


model_path = folder_paths.models_dir
utils.add_folder_path_and_extensions("lbw_models", [os.path.join(model_path, "lbw_models")], {'.safetensors'})


def warn_on_node(notes, lora):
    logging.warning(f"[Inspire Pack] LoRA Block Weight: {'; '.join(short for short, _ in notes)}")
    context = get_executing_context()
    if context is not None:
        PromptServer.instance.send_sync("inspire-lbw-warning", {"node_id": context.node_id, "notes": [{"short": short, "why": why} for short, why in notes], "lora": lora},
                                        PromptServer.instance.client_id)


def is_numeric_string(input_str):
    return re.match(r'^-?\d+(\.\d+)?$', input_str) is not None


def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)


def load_lbw_preset(filename):
    path = os.path.join(os.path.dirname(__file__), "..", "resources", filename)
    path = os.path.abspath(path)
    preset_list = []

    if os.path.exists(path):
        with open(path, 'r') as file:
            for line in file:
                preset_list.append(line.strip())

        return preset_list
    else:
        return []


ROLES = ("in", "mid", "out", "double", "single")


def load_lbw_blocks(folder):
    def words(value):
        return isinstance(value, list) and all(isinstance(word, str) for word in value)

    word_rules = ("block", "outside", "double", "single")
    expected = {"well_known": ("{role: in, mid, out, double or single, label: ..., title: ...}",
                               lambda key, value: isinstance(value, dict) and value.get("role") in ROLES and all(isinstance(value.get(k), str) for k in ("label", "title"))),
                "stacks": ("in, mid, out, double, single or none", lambda key, value: value in ROLES + ("none",)),
                "rules": ("a list of words for block, outside, double or single, or a list of pairs of words for two_streams",
                          lambda key, value: key in word_rules and words(value)
                          or key == "two_streams" and isinstance(value, list) and all(words(pair) and len(pair) == 2 for pair in value)),
                "elements": ("a list of words", lambda key, value: words(value)),
                "roles": ("a sentence for in, mid, out, double or single", lambda key, value: key in ROLES and isinstance(value, str))}

    def read(path):
        try:
            with open(path, "rb") as file:
                data = yaml.safe_load(file) or {}
        except (OSError, yaml.YAMLError) as error:
            logging.warning(f"[Inspire Pack] LoRA Block Weight: {path} is not read: {' '.join(str(error).split())}")
            return {}
        if not isinstance(data, dict):
            logging.warning(f"[Inspire Pack] LoRA Block Weight: {path} is not read: it holds the mappings {', '.join(expected)}")
            return {}
        read_entries = {}
        for section, entries in data.items():
            if section not in expected or not isinstance(entries or {}, dict):
                logging.warning(f"[Inspire Pack] LoRA Block Weight: {path}: {section} is left out: the file holds the mappings {', '.join(expected)}")
                continue
            want, fits = expected[section]
            read_entries[section] = {}
            for key, value in (entries or {}).items():
                if fits(key, value):
                    read_entries[section][key] = value
                else:
                    logging.warning(f"[Inspire Pack] LoRA Block Weight: {path}: {section}: {key} is left out: {value!r} is not {want}")
        return read_entries

    merged = {section: {} for section in expected}
    merged["rules"] = {rule: [] for rule in word_rules + ("two_streams",)}
    custom = os.path.join(folder, "lbw-blocks.custom.yaml")
    for path in [os.path.join(folder, "lbw-blocks.yaml")] + [custom] * os.path.exists(custom):
        for section, entries in read(path).items():
            for key, value in entries.items():
                merged[section][key] = merged[section][key] + value if isinstance(value, list) and key in merged[section] else value
    return merged


LBW_BLOCKS = load_lbw_blocks(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources")))

TARGET = re.compile(r"(?P<name>[a-z]+|[A-Z]+)(?:(?P<first>\d+)(?:-(?P<last>\d+))?(?:of(?P<parts>[1-9]\d*))?)?(?:\.(?P<element>.+))?")
COMMA_OUTSIDE_BRACKETS = re.compile(r",(?![^\[]*\])")
NUMBER = re.compile(r"\d+\.?\d*|\.\d+")
FIRST_BLOCK_ENTRY = 2


def ceil_div(a, b):
    return -(-a // b)


def name_in_block(key, stack):
    return key.split(".", stack.count(".") + 3)[-1]


def block_of(key):
    pieces = (key[0] if isinstance(key, tuple) else key).split(".")
    if pieces[0] != "diffusion_model":
        return None
    for i in range(2, len(pieces) - 1):
        if pieces[i].isdigit():
            stack = ".".join(pieces[1:i])
            holds_modules = any(not piece.isdigit() for piece in pieces[i + 1:-1])
            if stack in LBW_BLOCKS["well_known"] or holds_modules:
                return stack, int(pieces[i])
            return None
    return None


def role_of(stack, children):
    last = stack.split(".")[-1]
    stacks, rules = LBW_BLOCKS["stacks"], LBW_BLOCKS["rules"]
    for name in (stack, last):
        if name in stacks:
            return None if stacks[name] == "none" else stacks[name]
    if not any(word in child for child in children for word in rules["block"]):
        return None
    if any(word in stack for word in rules["outside"]):
        return None
    if any(word in last for word in rules["double"]):
        return "double"
    if any(word in last for word in rules["single"]):
        return "single"
    if any(any(a in child for child in children) and any(b in child for child in children) for a, b in rules["two_streams"]):
        return "double"
    return "single"


def block_stacks(keys):
    counts, children = {}, {}
    for key in keys:
        block = block_of(key)
        if block is not None:
            stack, number = block
            counts[stack] = max(counts.get(stack, 0), number + 1)
            children.setdefault(stack, set()).add(name_in_block(key, stack).split(".")[0])
    well_known = [(stack, known["role"], counts[stack]) for stack, known in LBW_BLOCKS["well_known"].items() if stack in counts]
    if well_known:
        return well_known
    return [(stack, role, counts[stack]) for stack in counts if (role := role_of(stack, children[stack])) is not None]


def stack_starts(layout, roles):
    start, total = {}, 0
    for stack, role, count in layout:
        if role in roles:
            start[stack] = total
            total += count
    return start, total


def block_id(layout, stack, number):
    role = next(role for name, role, _ in layout if name == stack)
    label = LBW_BLOCKS["well_known"][stack]["label"] if stack in LBW_BLOCKS["well_known"] else role.upper()
    return f"{label}{stack_starts(layout, (role,))[0][stack] + number}"


def id_at(layout, roles, place):
    start, _ = stack_starts(layout, roles)
    stack = next(stack for stack, role, count in layout if role in roles and start[stack] <= place < start[stack] + count)
    return block_id(layout, stack, place - start[stack])


def shown(values):
    return str(values[0]) if len(set(values)) == 1 else ' '.join(map(str, values))


def counted(n, word):
    if n != 1:
        word = word[:-1] + "ies" if word.endswith("y") else word + "s"
    return f"{n} {word}"


def from_to(first, last):
    return f"{first}" if first == last else f"{first} to {last}"


def listed(words, last="and"):
    return f" {last} ".join([", ".join(words[:-1]), words[-1]] if len(words) > 1 else words)


def left_out(vector, entries, blocks):
    return (f"{vector} has {counted(entries, 'entry')}, the base and {counted(entries - 1, 'block')}, and this LoRA has {counted(blocks, 'block')}. "
            f"The node used the first {blocks + 1} and left out {from_to(blocks + 2, entries)}.")


def why_no_block(layout, target, name, roles, ids, nth_of_lora, lo, hi):
    if not layout:
        return "this model has no blocks in its body for a % line to pick"
    start, total = stack_starts(layout, roles)
    if not start:
        body = {}
        for _, role, count in layout:
            body[role] = body.get(role, 0) + count
        have = [role.upper() if name.isupper() else role for role in body]
        return (f"{name} stands for {LBW_BLOCKS['roles'].get(roles[0], f'the {roles[0]} blocks')}, and this model has none: its body is {listed([f'{count} {role}' for role, count in body.items()])} blocks. "
                f"Here use {listed(have, 'or')}, or all, which works on every model, also in parts such as all1of2")
    model = from_to(id_at(layout, roles, 0), id_at(layout, roles, total - 1))
    if not ids:
        return f"the model has {counted(total, f'{name} block')}, {model}, and this LoRA changes none of them"
    if nth_of_lora:
        return f"this LoRA changes {counted(len(ids), f'{name} block')}, {', '.join(ids)}, and {name} counts them from 1 to {len(ids)}"
    if lo >= total:
        return f"{target} is past the {name} blocks of the model, {model}"
    return f"of the {name} blocks this LoRA changes {', '.join(ids)}, and none in {from_to(id_at(layout, roles, lo), id_at(layout, roles, min(hi, total) - 1))}"


def why_no_weight(layout, blocks, names, element, target, picked):
    roles = {stack: role for stack, role, _ in layout}
    two_stream = element in ("text", "image")
    looked = [i for i in picked if roles[blocks[i][0][0]] == "double"] if two_stream else picked
    if not looked:
        kinds = listed(list(dict.fromkeys(roles[blocks[i][0][0]] for i in picked)))
        return f".{element} needs a two-stream block, with a text side and an image side, and the blocks {target} picks here are {kinds} blocks."
    if element == "image":
        how = f"picks the weights of a two-stream block whose names hold none of {', '.join(LBW_BLOCKS['elements'].get('text', ()))}"
    else:
        how = f"looks for {', '.join(LBW_BLOCKS['elements'].get(element, (element,)))} in the names of the weights"
    return f".{element} {how}. The weights of {block_id(layout, *blocks[looked[0]][0])}, the first block it looked in, are {', '.join(names[looked[0]])}."


def lora_structure(layout, blocks, applied_blocks, entries, base_weights, base_value):
    return {"stacks": [{"title": LBW_BLOCKS["well_known"][stack]["title"] if stack in LBW_BLOCKS["well_known"] else stack, "role": role, "model_blocks": count,
                        "blocks": [{"id": block_id(layout, stack, number), "entry": i + FIRST_BLOCK_ENTRY if i + FIRST_BLOCK_ENTRY <= entries else None, "weights": len(patches), "value": shown(applied_blocks[i])}
                                   for i, ((name, number), patches) in enumerate(blocks) if name == stack]}
                       for stack, role, count in layout],
            "base": {"weights": base_weights, "value": str(base_value)}}


def picks_weight(element, role, name):
    dotted = "." + name
    elements = LBW_BLOCKS["elements"]
    if element == "image":
        return role == "double" and not any(word in dotted for word in elements.get("text", ()))
    return (element != "text" or role == "double") and any(word in dotted for word in elements.get(element, (element,)))


def sort_blocks(model, loaded):
    keys = list(model.state_dict())
    layout = block_stacks(keys)
    stacks = [stack for stack, _, _ in layout]
    order = {key: i for i, key in enumerate(keys)}

    def place(patch):
        # the key of a patch for a part of a weight is (key, (dim, offset, size)) or (key, None, function)
        key = patch[0]
        if isinstance(key, tuple):
            return order[key[0]], key[1][1] if key[1] is not None else 0
        return order[key], 0

    blocks, others = {}, []
    for key, v in loaded.items():
        block = block_of(key)
        if block is not None and block[0] in stacks:
            blocks.setdefault(block, []).append((key, v))
        else:
            others.append((key, v))
    for patches in blocks.values():
        patches.sort(key=place)
    return layout, sorted(blocks.items(), key=lambda item: (stacks.index(item[0][0]), item[0][1])), others


def lbw_layers(lbw_model):
    if 'layers' in lbw_model:
        return lbw_model['layers']
    return [{**lbw_model, 'strength_model': 1.0, 'strength_clip': 1.0}]


class MakeLBW:
    @classmethod
    def INPUT_TYPES(s):
        preset = ["Preset"]  # 20
        preset += load_lbw_preset("lbw-preset.txt")
        preset += load_lbw_preset("lbw-preset.custom.txt")
        preset = [name for name in preset if not name.startswith('@')]

        lora_names = folder_paths.get_filename_list("loras")
        lora_dirs = [os.path.dirname(name) for name in lora_names]
        lora_dirs = ["All"] + list(set(lora_dirs))

        return {"required": {"model": ("MODEL",),
                             "clip": ("CLIP", ),
                             "category_filter": (lora_dirs,),
                             "lora_name": (lora_names, ),
                             "inverse": ("BOOLEAN", {"default": False, "label_on": "True", "label_off": "False", "tooltip": "Apply the following weights for each block:\nTrue: 1 - weight\nFalse: weight"}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": ""}),
                             "A": ("FLOAT", {"default": 4.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "B": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "preset": (preset,),
                             "block_vector": ("STRING", {"multiline": True, "placeholder": "block weight vectors", "default": "1,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1", "pysssss.autocomplete": False}),
                             "bypass": ("BOOLEAN", {"default": False, "label_on": "True", "label_off": "False"}),
                             },
                "optional": {"prev_lbw_model": ("LBW_MODEL",)},
                }

    RETURN_TYPES = ("LBW_MODEL", "STRING")
    RETURN_NAMES = ("lbw_model", "populated_vector")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Instead of directly applying the LoRA Block Weight to the MODEL, it is generated in a separate LBW_MODEL form. With prev_lbw_model, the LoRA goes on that LBW_MODEL and both are one LBW_MODEL."

    def __init__(self):
        self.loaded_lora = None

    def doit(self, model, clip, lora_name, inverse, seed, A, B, preset, block_vector, bypass=False, category_filter=None, prev_lbw_model=None):
        if bypass:
            if prev_lbw_model is not None:
                return prev_lbw_model, ""

            return {'blocks': {}, 'muted': []}, ""

        lora_path = folder_paths.get_full_path("loras", lora_name)
        lora = None
        if self.loaded_lora is not None:
            if self.loaded_lora[0] == lora_path:
                lora = self.loaded_lora[1]
            else:
                temp = self.loaded_lora
                self.loaded_lora = None
                del temp

        if lora is None:
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, lora)

        block_weights, muted_weights, populated_vector = LoraLoaderBlockWeight.load_lbw(model, clip, lora, inverse, seed, A, B, block_vector)
        lbw_model = {
                        'blocks': block_weights,
                        'muted': muted_weights
                    }
        if prev_lbw_model is not None:
            lbw_model = {'layers': lbw_layers(prev_lbw_model) + lbw_layers(lbw_model)}

        return lbw_model, populated_vector


class LoraLoaderBlockWeight:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(s):
        preset = ["Preset"]  # 20
        preset += load_lbw_preset("lbw-preset.txt")
        preset += load_lbw_preset("lbw-preset.custom.txt")
        preset = [name for name in preset if not name.startswith('@')]

        lora_names = folder_paths.get_filename_list("loras")
        lora_dirs = [os.path.dirname(name) for name in lora_names]
        lora_dirs = ["All"] + list(set(lora_dirs))

        return {"required": {"model": ("MODEL",),
                             "clip": ("CLIP", ),
                             "category_filter": (lora_dirs,),
                             "lora_name": (lora_names, ),
                             "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "inverse": ("BOOLEAN", {"default": False, "label_on": "True", "label_off": "False", "tooltip": "Apply the following weights for each block:\nTrue: 1 - weight\nFalse: weight"}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": ""}),
                             "A": ("FLOAT", {"default": 4.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "B": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "preset": (preset,),
                             "block_vector": ("STRING", {"multiline": True, "placeholder": "block weight vectors", "default": "1,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1", "pysssss.autocomplete": False}),
                             "bypass": ("BOOLEAN", {"default": False, "label_on": "True", "label_off": "False"}),
                             }
                }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "populated_vector")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    @staticmethod
    def validate(vectors):
        for x in vectors:
            if x in ['R', 'r', 'U', 'u', 'A', 'a', 'B', 'b'] or is_numeric_string(x):
                continue
            else:
                subvectors = x.strip().split(' ')
                for y in subvectors:
                    y = y.strip()
                    if y not in ['R', 'r', 'U', 'u', 'A', 'a', 'B', 'b'] and not is_numeric_string(y):
                        return False

        return True

    @staticmethod
    def convert_vector_value(A, B, vector_value):
        def simple_vector(x):
            if x in ['U', 'u']:
                ratio = np.random.uniform(-1.5, 1.5)
                ratio = round(ratio, 2)
            elif x in ['R', 'r']:
                ratio = np.random.uniform(0, 3.0)
                ratio = round(ratio, 2)
            elif x == 'A':
                ratio = A
            elif x == 'a':
                ratio = A/2
            elif x == 'B':
                ratio = B
            elif x == 'b':
                ratio = B/2
            elif is_numeric_string(x):
                ratio = float(x)
            else:
                ratio = None

            return ratio

        v = simple_vector(vector_value)
        if v is not None:
            ratios = [v]
        else:
            ratios = [simple_vector(x) for x in vector_value.split(" ")]

        return ratios

    @staticmethod
    def norm_value(value):  # make to int if 1.0 or 0.0
        if value == 1:
            return 1
        elif value == 0:
            return 0
        else:
            return value

    @staticmethod
    def block_spec_parser(layout, blocks, spec, presets, notes):
        if not spec.startswith("%"):
            return spec

        def expand(text, chain):
            for item in COMMA_OUTSIDE_BRACKETS.split(text):
                item = item.strip()
                if presets.get(item, "").startswith("%"):
                    if item in chain:
                        loop = chain[chain.index(item):] + [item]
                        notes.append((f"the preset {item} leads back to itself",
                                      f"{', '.join(f'{a} uses {b}' for a, b in zip(loop, loop[1:]))}. The node skipped {item} the second time and applied the other items."))
                    else:
                        yield from expand(presets[item][1:], chain + [item])
                elif item:
                    yield item

        items = list(expand(spec[1:], []))

        given = {}
        for item in items:
            target, _, value = item.partition("=")
            if target in ("default", "base") and NUMBER.fullmatch(value):
                given[target] = str(float(value))

        roles = {stack: role for stack, role, _ in layout}
        picks = {"all": ROLES, **{name: (role,) for role in ROLES for name in (role, role.upper())},
                 **{name: (known["role"],) for known in LBW_BLOCKS["well_known"].values() for name in (known["label"], known["label"].lower())}}
        names = [[name_in_block(key[0] if isinstance(key, tuple) else key, stack) for key, _ in patches] for (stack, _), patches in blocks]
        values = [[given.get("default", "1")] * len(patches) for _, patches in blocks]
        preset_base = None
        no_block = []
        not_read = []

        for item in items:
            target, equals, value = item.partition("=")
            if not equals:
                vector = presets.get(item, "").split(",")
                if item not in presets:
                    not_read.append((item, "it has no = and is not the name of a preset"))
                    continue
                if not LoraLoaderBlockWeight.validate(vector):
                    not_read.append((item, f"the preset is not a block vector: {presets[item]}"))
                    continue
                preset_base, entries = vector[0].strip(), vector[1:]
                if len(entries) > len(blocks):
                    notes.append((f"used {len(blocks) + 1} of {len(vector)} entries of {item}", left_out(item, len(vector), len(blocks))))
                for i, block_values in enumerate(values):
                    entry = entries[min(i, len(entries) - 1)].split() if entries else block_values
                    values[i] = [entry[min(k, len(entry) - 1)] for k in range(len(block_values))]
                continue

            if target in ("default", "base"):
                if not NUMBER.fullmatch(value):
                    not_read.append((item, f"{target} takes a number of 0 or more"))
                continue

            match = TARGET.fullmatch(target)
            bracket = re.fullmatch(r"(~?)\[(.*)\]", value)
            entries = [[value]] if bracket is None else [entry.split() for entry in bracket[2].split(",")]
            if match is None or match["name"] not in picks:
                not_read.append((item, f"'{target}' is none of the names {listed(list(picks) + ['default', 'base'], 'or')}, alone or with a number, "
                                       f"a range such as 3-5 or a part such as 2of3, and an element after a dot"))
                continue
            if not all(entry and all(NUMBER.fullmatch(v) for v in entry) for entry in entries):
                not_read.append((item, f"'{value}' is not a number of 0 or more, nor such numbers in [ ] or ~[ ]"))
                continue
            entries = [[str(float(v)) for v in entry] for entry in entries]
            stretched = bracket is not None and bracket[1] == "~"

            name, first, last, parts, element = match.groups()
            start, total = stack_starts(layout, picks[name])
            mine = [(i, start[stack] + number) for i, ((stack, number), _) in enumerate(blocks) if stack in start]
            nth_of_lora = first is not None and parts is None and name.islower()
            lo = hi = None
            if nth_of_lora:
                nth = mine[max(int(first), 1) - 1:int(last or first)]
                picked = [(i, at, len(nth)) for at, (i, _) in enumerate(nth)]
            else:
                if first is None:
                    lo, hi = 0, total
                elif parts is None:
                    lo, hi = int(first), int(last or first) + 1
                else:
                    lo, hi = ceil_div((int(first) - 1) * total, int(parts)), ceil_div(int(last or first) * total, int(parts))
                picked = [(i, place - lo, hi - lo) for i, place in mine if lo <= place < hi]

            if not picked:
                no_block.append((item, why_no_block(layout, target.partition(".")[0], name, picks[name], [block_id(layout, *blocks[i][0]) for i, _ in mine], nth_of_lora, lo, hi)))
                continue

            found = False
            too_many = []
            for at, (i, offset, span) in enumerate(picked):
                entry = entries[offset * len(entries) // span] if stretched else entries[min(at, len(entries) - 1)]
                (stack, number), _ = blocks[i]
                weights = [k for k, weight in enumerate(names[i]) if element is None or picks_weight(element, roles[stack], weight)]
                for n, k in enumerate(weights):
                    values[i][k] = entry[min(n, len(entry) - 1)]
                if len(entry) > len(weights) > 0:
                    of_element = f" that .{element} picks" if element else ""
                    too_many.append((block_id(layout, stack, number), f"{counted(len(weights), 'sub-block')}{of_element} and {counted(len(entry), 'value')}; the node used the first {len(weights)}"))
                found = found or bool(weights)

            if not found:
                notes.append((f"no weight for .{element} in {target.partition('.')[0]}",
                              why_no_weight(layout, blocks, names, element, target.partition('.')[0], [i for i, _, _ in picked])))
            if not stretched and len(entries) > len(picked):
                notes.append((f"used {len(picked)} of {len(entries)} entries of {target}",
                              f"{target} picks {counted(len(picked), 'block')} of this LoRA and has {counted(len(entries), 'entry')} in [ ], one for each block in turn. "
                              f"The node used the first {len(picked)} and left out {from_to(len(picked) + 1, len(entries))}."))
            if too_many:
                notes.append((f"more values than sub-blocks in {', '.join(block for block, _ in too_many)}", "\n".join(f"{block}: {why}." for block, why in too_many)))

        if no_block:
            notes.append((f"the LoRA has no block for {', '.join(item for item, _ in no_block)}",
                          "\n".join(f"{item}: {why}." for item, why in no_block) + "\nThe node applied the other items."))
        if not_read:
            notes.append((f"not read: {', '.join(item for item, _ in not_read)}", "\n".join(f"{item}: {why}." for item, why in not_read) + "\nThe node applied the other items."))

        base = given.get("base", preset_base or given.get("default", "1"))
        return ",".join([base] + [block_values[0] if len(set(block_values)) == 1 else " ".join(block_values) for block_values in values])

    @staticmethod
    def load_lbw(model, clip, lora, inverse, seed, A, B, block_vector):
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
        loaded = comfy.lora.load_lora(lora, key_map)
        layout, blocks, others = sort_blocks(model.model, loaded)

        block_vector = block_vector.split(":")
        if len(block_vector) > 1:
            block_vector = block_vector[1]
        else:
            block_vector = block_vector[0]

        preset_dict = load_preset_dict()
        block_vector = preset_dict.get(block_vector.strip(), block_vector)

        notes = []
        block_vector = LoraLoaderBlockWeight.block_spec_parser(layout, blocks, block_vector, preset_dict, notes)

        vector = block_vector.split(",")

        if not LoraLoaderBlockWeight.validate(vector):
            if len(vector) > 0 and vector[0].strip() in preset_dict:
                vector = preset_dict[vector[0].strip()].split(",")
            else:
                raise ValueError(f"[LoraLoaderBlockWeight] invalid block_vector '{block_vector}'")

        # prepare patch
        np.random.seed(seed % (2**31))
        populated_blocks = []
        block_values = None
        values_given = []
        applied_blocks = []
        ratios = []
        ratio = 1.0
        vector_i = 1

        last_block = None

        block_weights = {}
        muted_weights = []

        for block, k, v in ((block, k, v) for block, patches in blocks for k, v in patches):
            if last_block != block:
                applied_blocks.append([])

            if last_block != block and len(vector) > vector_i:
                ratios = LoraLoaderBlockWeight.convert_vector_value(A, B, vector[vector_i].strip())
                values_given.append(len(ratios))
                ratio = ratios.pop(0)

                if inverse:
                    populated_ratio = 1 - ratio
                else:
                    populated_ratio = ratio

                block_values = []
                populated_blocks.append(block_values)

                vector_i += 1
            else:
                if last_block != block:
                    block_values = None  # a block past the end of the vector has no entry in populated_vector

                if len(ratios) > 0:
                    ratio = ratios.pop(0)
                else:
                    pass # use last used ratio if no more user specified ratio is given

                if inverse:
                    populated_ratio = 1 - ratio
                else:
                    populated_ratio = ratio

            last_block = block

            if block_values is not None:
                block_values.append(LoraLoaderBlockWeight.norm_value(populated_ratio))
            applied_blocks[-1].append(LoraLoaderBlockWeight.norm_value(populated_ratio))

            if populated_ratio != 0:
                block_weights[k] = v, populated_ratio
            else:
                muted_weights.append(k)

        populated_vector_list = [shown(values) for values in populated_blocks]

        # prepare base patch
        ratios = LoraLoaderBlockWeight.convert_vector_value(A, B, vector[0].strip())
        ratio = ratios.pop(0)

        if inverse:
            populated_ratio = 1 - ratio
        else:
            populated_ratio = ratio

        populated_vector_list.insert(0, LoraLoaderBlockWeight.norm_value(populated_ratio))

        for k, v in others:
            if populated_ratio != 0:
                block_weights[k] = v, populated_ratio
            else:
                muted_weights.append(k)

        if len(vector) - 1 > len(blocks):
            notes.append((f"used {len(blocks) + 1} of {len(vector)} entries: the LoRA has {len(blocks)} blocks", left_out("The vector", len(vector), len(blocks))))
        elif len(vector) == 1 and blocks:
            notes.append((f"no entry for the {len(blocks)} blocks: they get 1",
                          f"This LoRA has {counted(len(blocks), 'block')}, and the vector has the base entry alone: no block has an entry, and each gets {shown(applied_blocks[0])}."))
        elif len(vector) - 1 < len(blocks):
            notes.append((f"the last entry weights {len(blocks) - len(vector) + 1} more blocks: {len(vector)} entries for the base and {len(blocks)} blocks",
                          f"The vector has {counted(len(vector), 'entry')}, the base and {counted(len(vector) - 1, 'block')}, and this LoRA has {counted(len(blocks), 'block')}. "
                          f"The last entry, {vector[-1].strip()}, weights {block_id(layout, *blocks[len(vector) - 2][0])} and also the "
                          f"{counted(len(blocks) - len(vector) + 1, 'block')} after it: {from_to(block_id(layout, *blocks[len(vector) - 1][0]), block_id(layout, *blocks[-1][0]))}."))

        too_many = [i for i, values in enumerate(populated_blocks) if values_given[i] > len(values)]
        if too_many:
            notes.append((f"more values than sub-blocks in entry {', '.join(str(i + FIRST_BLOCK_ENTRY) for i in too_many)}",
                          "\n".join(f"entry {i + FIRST_BLOCK_ENTRY}: {counted(values_given[i], 'value')} for {block_id(layout, *blocks[i][0])}, which has "
                                    f"{counted(len(populated_blocks[i]), 'sub-block')}; it used the first {len(populated_blocks[i])}." for i in too_many)))

        if notes:
            warn_on_node(notes, lora_structure(layout, blocks, applied_blocks, len(vector), len(others), populated_vector_list[0]))

        populated_vector = ','.join(map(str, populated_vector_list))
        return block_weights, muted_weights, populated_vector

    @staticmethod
    def load_lora_for_models(model, clip, lora, strength_model, strength_clip, inverse, seed, A, B, block_vector):
        block_weights, muted_weights, populated_vector = LoraLoaderBlockWeight.load_lbw(model, clip, lora, inverse, seed, A, B, block_vector)

        new_modelpatcher = model.clone()
        new_clip = clip.clone()

        muted_weights = set(muted_weights)

        by_ratio = {}
        for k, v in block_weights.items():
            weights, ratio = v
            if k not in muted_weights:
                by_ratio.setdefault(ratio, {})[k] = weights

        for ratio, patches in by_ratio.items():
            new_modelpatcher.add_patches(patches, strength_model * ratio)
            new_clip.add_patches(patches, strength_clip * ratio)

        return new_modelpatcher, new_clip, populated_vector

    def doit(self, model, clip, lora_name, strength_model, strength_clip, inverse, seed, A, B, preset, block_vector, bypass=False, category_filter=None):
        if strength_model == 0 and strength_clip == 0 or bypass:
            return model, clip, ""

        lora_path = folder_paths.get_full_path("loras", lora_name)
        lora = None
        if self.loaded_lora is not None:
            if self.loaded_lora[0] == lora_path:
                lora = self.loaded_lora[1]
            else:
                temp = self.loaded_lora
                self.loaded_lora = None
                del temp

        if lora is None:
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, lora)

        model_lora, clip_lora, populated_vector = LoraLoaderBlockWeight.load_lora_for_models(model, clip, lora, strength_model, strength_clip, inverse, seed, A, B, block_vector)
        return model_lora, clip_lora, populated_vector


class ApplyLBW:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "model": ("MODEL", ),
                    "clip": ("CLIP", ),
                    "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                    "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                    "lbw_model": ("LBW_MODEL",),
                }}

    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Apply LBW_MODEL to MODEL and CLIP"

    @staticmethod
    def doit(model, clip, strength_model, strength_clip, lbw_model):
        new_modelpatcher = model.clone()
        new_clip = clip.clone()

        for layer in lbw_layers(lbw_model):
            muted_weights = set(layer['muted'])

            by_ratio = {}
            for k, v in layer['blocks'].items():
                weights, ratio = v
                if k not in muted_weights:
                    by_ratio.setdefault(ratio, {})[k] = weights

            for ratio, patches in by_ratio.items():
                new_modelpatcher.add_patches(patches, strength_model * layer['strength_model'] * ratio)
                new_clip.add_patches(patches, strength_clip * layer['strength_clip'] * ratio)

        return new_modelpatcher, new_clip


class StackLBW:
    @classmethod
    def INPUT_TYPES(s):
        # prev_lbw_model is the first input, so that a bypassed node passes on what was stacked before it
        return {"required": {
                    "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                    "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                },
                "optional": {
                    "prev_lbw_model": ("LBW_MODEL",),
                    "lbw_model": ("LBW_MODEL",),
                }}

    RETURN_TYPES = ("LBW_MODEL",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Put LBW_MODEL on prev_lbw_model with its own strengths, as one LBW_MODEL. It applies and saves as Apply LoRA Block Weight nodes one after the other do."

    @staticmethod
    def doit(strength_model, strength_clip, prev_lbw_model=None, lbw_model=None):
        layers = []
        if prev_lbw_model is not None:
            layers += lbw_layers(prev_lbw_model)

        if lbw_model is not None:
            layers += [{**layer, 'strength_model': layer['strength_model'] * strength_model, 'strength_clip': layer['strength_clip'] * strength_clip}
                       for layer in lbw_layers(lbw_model)]

        return ({'layers': layers},)


class CreateHookLBW:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "lbw_model": ("LBW_MODEL",),
                    "strength_model": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                    "strength_clip": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                },
                "optional": {
                    "prev_hooks": ("HOOKS",),
                }}

    RETURN_TYPES = ("HOOKS",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Turn LBW_MODEL into HOOKS for the hook nodes of ComfyUI. Use the HOOKS with a MODEL and CLIP the LoRA is not applied to."

    @staticmethod
    def doit(lbw_model, strength_model, strength_clip, prev_hooks=None):
        if prev_hooks is None:
            prev_hooks = comfy.hooks.HookGroup()

        if strength_model == 0 and strength_clip == 0:
            return (prev_hooks,)

        # a WeightHook has one strength, so the weights of each ratio get a hook of their own.
        # each target takes only the keys of its own model, as with Create Hook LoRA.
        hooks = comfy.hooks.HookGroup()
        for layer in lbw_layers(lbw_model):
            layer_model, layer_clip = strength_model * layer['strength_model'], strength_clip * layer['strength_clip']
            if layer_model == 0 and layer_clip == 0:
                continue

            patches_by_ratio = {}
            for k, (weights, ratio) in layer['blocks'].items():
                patches_by_ratio.setdefault(ratio, {})[k] = weights

            for ratio, patches in patches_by_ratio.items():
                hook = comfy.hooks.WeightHook(strength_model=layer_model * ratio, strength_clip=layer_clip * ratio)
                hook.weights = patches
                hook.weights_clip = patches
                hook.need_weight_init = False
                hooks.add(hook)

        return (prev_hooks.clone_and_combine(hooks),)


class XY_Capsule_LoraBlockWeight:
    def __init__(self, x, y, target_vector, label, storage, params):
        self.x = x
        self.y = y
        self.target_vector = target_vector
        self.reference_vector = None
        self.label = label
        self.storage = storage
        self.another_capsule = None
        self.params = params

    def set_reference_vector(self, vector):
        self.reference_vector = vector

    def set_x_capsule(self, capsule):
        self.another_capsule = capsule

    def set_result(self, image, latent):
        if self.another_capsule is not None:
            logging.info(f"XY_Capsule_LoraBlockWeight: ({self.another_capsule.x, self.y}) is processed.")
            self.storage[(self.another_capsule.x, self.y)] = image
        else:
            logging.info(f"XY_Capsule_LoraBlockWeight: ({self.x, self.y}) is processed.")

    def patch_model(self, model, clip):
        lora_name, strength_model, strength_clip, inverse, block_vectors, seed, A, B, heatmap_palette, heatmap_alpha, heatmap_strength, xyplot_mode = self.params

        try:
            if self.y == 0:
                target_vector = self.another_capsule.target_vector if self.another_capsule else self.target_vector
                model, clip, _ = LoraLoaderBlockWeight().doit(model, clip, lora_name, strength_model, strength_clip, inverse,
                                                              seed, A, B, "", target_vector)
            elif self.y == 1:
                reference_vector = self.another_capsule.reference_vector if self.another_capsule else self.reference_vector
                model, clip, _ = LoraLoaderBlockWeight().doit(model, clip, lora_name, strength_model, strength_clip, inverse,
                                                              seed, A, B, "", reference_vector)
        except:
            self.storage[(self.another_capsule.x, self.y)] = "fail"
            pass

        return model, clip

    def pre_define_model(self, model, clip, vae):
        if self.y < 2:
            model, clip = self.patch_model(model, clip)

        return model, clip, vae

    def get_result(self, model, clip, vae):
        _, _, _, _, _, _, _, _, heatmap_palette, heatmap_alpha, heatmap_strength, xyplot_mode = self.params

        if self.y < 2:
            return None

        if self.y == 2:
            # diff
            weighted_image = self.storage[(self.another_capsule.x, 0)]
            reference_image = self.storage[(self.another_capsule.x, 1)]

            if weighted_image == "fail" or reference_image == "fail":
                image = "fail"
            else:
                image = torch.abs(weighted_image - reference_image)
                self.storage[(self.another_capsule.x, self.y)] = image

        elif self.y == 3:
            import matplotlib.cm as cm
            # heatmap
            image = self.storage[(self.another_capsule.x, 0)]

            if image == "fail":
                image = utils.empty_pil_tensor(8,8)
                latent = utils.empty_latent()
                return image, latent
            else:
                image = image.clone()

                diff_image = torch.abs(self.storage[(self.another_capsule.x, 2)])

                heatmap = torch.sum(diff_image, dim=3, keepdim=True)

                min_val = torch.min(heatmap)
                max_val = torch.max(heatmap)
                heatmap = (heatmap - min_val) / (max_val - min_val)
                heatmap *= heatmap_strength

                # viridis / magma / plasma / inferno / cividis
                if heatmap_palette == "magma":
                    colormap = cm.magma
                elif heatmap_palette == "plasma":
                    colormap = cm.plasma
                elif heatmap_palette == "inferno":
                    colormap = cm.inferno
                elif heatmap_palette == "cividis":
                    colormap = cm.cividis
                else:
                    # default: viridis
                    colormap = cm.viridis

                heatmap = torch.from_numpy(colormap(heatmap.squeeze())).unsqueeze(0)
                heatmap = heatmap[..., :3]

                image = heatmap_alpha * heatmap + (1 - heatmap_alpha) * image

        latent = nodes.VAEEncode().encode(vae, image)[0]
        return image, latent

    def getLabel(self):
        return self.label


def load_preset_dict():
    preset = ["Preset"]  # 20
    preset += load_lbw_preset("lbw-preset.txt")
    preset += load_lbw_preset("lbw-preset.custom.txt")

    dict = {}
    for x in preset:
        if not x.startswith('@'):
            item = x.split(':')
            if len(item) > 1:
                dict[item[0]] = item[1]

    return dict


class XYInput_LoraBlockWeight:
    @staticmethod
    def resolve_vector_string(vector_string, preset_dict):
        vector_string = vector_string.strip()

        if vector_string in preset_dict:
            return vector_string, preset_dict[vector_string]

        vector_infos = vector_string.split(':')

        if len(vector_infos) > 1:
            return vector_infos[0], vector_infos[1]
        elif len(vector_infos) > 0:
            return vector_infos[0], vector_infos[0]
        else:
            return None, None

    @classmethod
    def INPUT_TYPES(cls):
        preset = ["Preset"]  # 20
        preset += load_lbw_preset("lbw-preset.txt")
        preset += load_lbw_preset("lbw-preset.custom.txt")

        default_vectors = "SD-NONE/SD-ALL\nSD-ALL/SD-ALL\nSD-INS/SD-ALL\nSD-IND/SD-ALL\nSD-INALL/SD-ALL\nSD-MIDD/SD-ALL\nSD-MIDD0.2/SD-ALL\nSD-MIDD0.8/SD-ALL\nSD-MOUT/SD-ALL\nSD-OUTD/SD-ALL\nSD-OUTS/SD-ALL\nSD-OUTALL/SD-ALL"

        lora_names = folder_paths.get_filename_list("loras")
        lora_dirs = [os.path.dirname(name) for name in lora_names]
        lora_dirs = ["All"] + list(set(lora_dirs))

        return {"required": {
                             "category_filter": (lora_dirs, ),
                             "lora_name": (lora_names, ),
                             "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "inverse": ("BOOLEAN", {"default": False, "label_on": "True", "label_off": "False"}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                             "A": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "B": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                             "preset": (preset,),
                             "block_vectors": ("STRING", {"multiline": True, "default": default_vectors, "placeholder": "{target vector}/{reference vector}", "pysssss.autocomplete": False}),
                             "heatmap_palette": (["viridis", "magma", "plasma", "inferno", "cividis"], ),
                             "heatmap_alpha":  ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                             "heatmap_strength": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.01}),
                             "xyplot_mode": (["Simple", "Diff", "Diff+Heatmap"],),
                             }}

    RETURN_TYPES = ("XY", "XY")
    RETURN_NAMES = ("X (vectors)", "Y (effect_compares)")

    FUNCTION = "doit"
    CATEGORY = "InspirePack/LoraBlockWeight"

    def doit(self, lora_name, strength_model, strength_clip, inverse, seed, A, B, preset, block_vectors, heatmap_palette, heatmap_alpha, heatmap_strength, xyplot_mode, category_filter=None):
        xy_type = "XY_Capsule"

        preset_dict = load_preset_dict()
        common_params = lora_name, strength_model, strength_clip, inverse, block_vectors, seed, A, B, heatmap_palette, heatmap_alpha, heatmap_strength, xyplot_mode

        storage = {}
        x_values = []
        x_idx = 0
        for block_vector in block_vectors.split("\n"):
            if block_vector == "":
                continue

            item = block_vector.split('/')

            if len(item) > 0:
                target_vector = item[0].strip()
                ref_vector = item[1].strip() if len(item) > 1 else ''

                x_item = None
                label, block_vector = XYInput_LoraBlockWeight.resolve_vector_string(target_vector, preset_dict)
                _, ref_block_vector = XYInput_LoraBlockWeight.resolve_vector_string(ref_vector, preset_dict)
                if label is not None:
                    x_item = XY_Capsule_LoraBlockWeight(x_idx, 0, block_vector, label, storage, common_params)
                    x_idx += 1

                if x_item is not None and ref_block_vector is not None:
                    x_item.set_reference_vector(ref_block_vector)

                if x_item is not None:
                    x_values.append(x_item)

        if xyplot_mode == "Simple":
            y_values = [XY_Capsule_LoraBlockWeight(0, 0, '', 'target', storage, common_params)]
        elif xyplot_mode == "Diff":
            y_values = [XY_Capsule_LoraBlockWeight(0, 0, '', 'target', storage, common_params),
                        XY_Capsule_LoraBlockWeight(0, 1, '', 'reference', storage, common_params),
                        XY_Capsule_LoraBlockWeight(0, 2, '', 'diff', storage, common_params)]
        else:
            y_values = [XY_Capsule_LoraBlockWeight(0, 0, '', 'target', storage, common_params),
                        XY_Capsule_LoraBlockWeight(0, 1, '', 'reference', storage, common_params),
                        XY_Capsule_LoraBlockWeight(0, 2, '', 'diff', storage, common_params),
                        XY_Capsule_LoraBlockWeight(0, 3, '', 'heatmap', storage, common_params)]

        return (xy_type, x_values), (xy_type, y_values),


class LoraBlockInfo:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                        "model": ("MODEL", ),
                        "clip": ("CLIP", ),
                        "lora_name": (folder_paths.get_filename_list("loras"), ),
                        "block_info": ("STRING", {"multiline": True}),
                    },
                "hidden": {"unique_id": "UNIQUE_ID"},
                }

    CATEGORY = "InspirePack/LoraBlockWeight"

    OUTPUT_NODE = True

    RETURN_TYPES = ()
    FUNCTION = "doit"

    @staticmethod
    def extract_info(model, clip, lora):
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        key_map = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, key_map)
        loaded = comfy.lora.load_lora(lora, key_map)

        def parse_unet_num(s):
            if s[1] == '.':
                return int(s[0])
            else:
                return int(s)

        layout, blocks, outside = sort_blocks(model.model, loaded)

        text_block_count1 = set()
        text_blocks1 = []
        text_blocks_map1 = {}

        text_block_count2 = set()
        text_blocks2 = []
        text_blocks_map2 = {}

        others = []
        for key, v in outside:
            if isinstance(key, tuple):
                k = key[0]
            else:
                k = key

            k_unet = k[len("diffusion_model."):]

            if k_unet.startswith("er.text_model.encoder.layers."):
                k_unet_num = k_unet[len("er.text_model.encoder.layers."):len("er.text_model.encoder.layers.")+2]
                k_unet_int = parse_unet_num(k_unet_num)

                text_block_count1.add(k_unet_int)
                text_blocks1.append(k_unet)
                if k_unet_int in text_blocks_map1:
                    text_blocks_map1[k_unet_int].append(k_unet)
                else:
                    text_blocks_map1[k_unet_int] = [k_unet]

            elif k_unet.startswith("r.encoder.block."):
                k_unet_num = k_unet[len("r.encoder.block."):len("r.encoder.block.")+2]
                k_unet_int = parse_unet_num(k_unet_num)

                text_block_count2.add(k_unet_int)
                text_blocks2.append(k_unet)
                if k_unet_int in text_blocks_map2:
                    text_blocks_map2[k_unet_int].append(k_unet)
                else:
                    text_blocks_map2[k_unet_int] = [k_unet]

            else:
                others.append(k_unet)

        text = ""

        others = sorted(others)

        for stack in dict.fromkeys(stack for (stack, _), _ in blocks):
            found = [(number, patches) for (name, number), patches in blocks if name == stack]
            title = LBW_BLOCKS["well_known"][stack]["title"] if stack in LBW_BLOCKS["well_known"] else stack
            text += f"\n-------[{title}] ({len(found)}, Subs={sum(len(patches) for _, patches in found)})-------\n"
            for number, patches in found:
                text += f" {block_id(layout, stack, number)}: {len(patches)}\n"

        text += f"\n-------[Base blocks] ({len(text_block_count1) + len(text_block_count2) + len(others)}, Subs={len(text_blocks1) + len(text_blocks2) + len(others)})-------\n"
        text_keys1 = sorted(text_blocks_map1.keys())
        for x in text_keys1:
            text += f" TXT_ENC{x}: {len(text_blocks_map1[x])}\n"

        text_keys2 = sorted(text_blocks_map2.keys())
        for x in text_keys2:
            text += f" TXT_ENC{x} [B]: {len(text_blocks_map2[x])}\n"

        for x in others:
            text += f" {x}\n"

        return text

    def doit(self, model, clip, lora_name, block_info, unique_id):
        lora_path = folder_paths.get_full_path("loras", lora_name)

        lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
        text = LoraBlockInfo.extract_info(model, clip, lora)

        PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": unique_id, "widget_name": "block_info", "type": "text", "data": text})
        return {}


class LoadLBW:
    @classmethod
    def INPUT_TYPES(s):
        files = folder_paths.get_filename_list('lbw_models')
        return {"required": {
            "lbw_model": [sorted(files), ]},
            "optional": {"prev_lbw_model": ("LBW_MODEL",)},
        }

    RETURN_TYPES = ("LBW_MODEL",)
    FUNCTION = "doit"

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Load LBW_MODEL from .lbw.safetensors file. With prev_lbw_model, the file goes on that LBW_MODEL and both are one LBW_MODEL."

    @staticmethod
    def decode_dict(encoded_dict, tensor_dict):
        adapters = {adapter.name: adapter for adapter in comfy.weight_adapter.adapters}
        original_dict = {}

        def decode_value(value):
            if isinstance(value, str) and value.startswith('t') and value[1:].isdigit():
                return tensor_dict[value]
            return value

        for k, ((kind, values), ratio) in encoded_dict.items():
            values = tuple(decode_value(v) for v in values)
            if kind == 'lora' and len(values) == 5:  # saved before ComfyUI added the reshape of a LoRA patch (Nov 2024)
                values += (None,)
            patch = adapters[kind](set(), values) if kind in adapters else (kind, values)
            key = ast.literal_eval(k) if isinstance(k, str) and (k.startswith('(') or k.startswith('[')) else k
            original_dict[key] = patch, ratio

        return original_dict

    @staticmethod
    def load(file):
        tensor_dict = comfy.utils.load_torch_file(file)

        with safe_open(file, framework="pt") as f:
            metadata = f.metadata()

        encoded_dict = json.loads(metadata.get('blocks', '{}'))
        muted_blocks = ast.literal_eval(metadata.get('muted_blocks', '[]'))

        if metadata.get('format') == 'Inspire LBW 2.0':
            strengths = json.loads(metadata['strengths'])
            layers = [{'blocks': LoadLBW.decode_dict(blocks, tensor_dict), 'muted': muted, 'strength_model': strength_model, 'strength_clip': strength_clip}
                      for blocks, muted, (strength_model, strength_clip) in zip(encoded_dict, muted_blocks, strengths)]
            return {'layers': layers}, metadata

        decoded_dict = LoadLBW.decode_dict(encoded_dict, tensor_dict)

        lbw_model = {
            'blocks': decoded_dict,
            'muted': muted_blocks
        }

        return lbw_model, metadata

    def doit(self, lbw_model, prev_lbw_model=None):
        lbw_path = folder_paths.get_full_path("lbw_models", lbw_model)
        lbw_model, _ = LoadLBW.load(lbw_path)
        if prev_lbw_model is not None:
            lbw_model = {'layers': lbw_layers(prev_lbw_model) + lbw_layers(lbw_model)}

        return (lbw_model,)


class SaveLBW:
    def __init__(self):
        self.output_dir = folder_paths.get_folder_paths('lbw_models')[-1]

    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "lbw_model": ("LBW_MODEL", ),
                              "filename_prefix": ("STRING", {"default": "ComfyUI"}) },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
                }
    RETURN_TYPES = ()
    FUNCTION = "doit"

    OUTPUT_NODE = True

    CATEGORY = "InspirePack/LoraBlockWeight"

    DESCRIPTION = "Save LBW_MODEL as a .lbw.safetensors file"

    @staticmethod
    def encode_dict(original_dict, tensors_by_id):
        encoded_dict = {}

        def encode_value(value):
            if isinstance(value, torch.Tensor):
                return tensors_by_id.setdefault(id(value), (f"t{len(tensors_by_id) + 1}", value))[0]
            return value

        for k, (patch, ratio) in original_dict.items():
            kind, values = (patch.name, patch.weights) if isinstance(patch, comfy.weight_adapter.WeightAdapterBase) else patch
            encoded_dict[str(k)] = (kind, tuple(encode_value(v) for v in values)), ratio

        return encoded_dict

    @staticmethod
    def save(lbw_model, file, metadata):
        layers = lbw_layers(lbw_model)
        for layer in layers:
            for k in list(layer['blocks']) + layer['muted']:
                if isinstance(k, tuple) and len(k) > 2:
                    raise ValueError(f"[SaveLBW] '{k[0]}' is patched through the function '{k[2].__name__}', which an .lbw.safetensors file cannot hold")

        tensors_by_id = {}
        if 'layers' in lbw_model:
            metadata['format'] = 'Inspire LBW 2.0'
            metadata['muted_blocks'] = str([layer['muted'] for layer in layers])
            metadata['strengths'] = json.dumps([(layer['strength_model'], layer['strength_clip']) for layer in layers])
            metadata['blocks'] = json.dumps([SaveLBW.encode_dict(layer['blocks'], tensors_by_id) for layer in layers])
        else:
            metadata['format'] = 'Inspire LBW 1.0'
            metadata['muted_blocks'] = str(lbw_model['muted'])
            metadata['blocks'] = json.dumps(SaveLBW.encode_dict(lbw_model['blocks'], tensors_by_id))

        comfy.utils.save_torch_file(dict(tensors_by_id.values()), file, metadata=metadata)

    def doit(self, lbw_model, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, self.output_dir)

        # support save metadata for lbw sharing
        prompt_info = ""
        if prompt is not None:
            prompt_info = json.dumps(prompt)

        metadata = {}
        if not args.disable_metadata:
            metadata = {"prompt": prompt_info}
            if extra_pnginfo is not None:
                for x in extra_pnginfo:
                    metadata[x] = json.dumps(extra_pnginfo[x])

        file = f"{filename}_{counter:05}_.lbw.safetensors"

        results = list()
        results.append({
            "filename": file,
            "subfolder": subfolder,
            "type": "output"
        })

        file = os.path.join(full_output_folder, file)

        SaveLBW.save(lbw_model, file, metadata)

        return {}


NODE_CLASS_MAPPINGS = {
    "XY Input: Lora Block Weight //Inspire": XYInput_LoraBlockWeight,
    "LoraLoaderBlockWeight //Inspire": LoraLoaderBlockWeight,
    "LoraBlockInfo //Inspire": LoraBlockInfo,
    "MakeLBW //Inspire": MakeLBW,
    "ApplyLBW //Inspire": ApplyLBW,
    "StackLBW //Inspire": StackLBW,
    "CreateHookLBW //Inspire": CreateHookLBW,
    "SaveLBW //Inspire": SaveLBW,
    "LoadLBW //Inspire": LoadLBW,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XY Input: Lora Block Weight //Inspire": "XY Input: LoRA Block Weight",
    "LoraLoaderBlockWeight //Inspire": "LoRA Loader (Block Weight)",
    "LoraBlockInfo //Inspire": "LoRA Block Info",
    "MakeLBW //Inspire": "Make LoRA Block Weight",
    "ApplyLBW //Inspire": "Apply LoRA Block Weight",
    "StackLBW //Inspire": "Stack LoRA Block Weight",
    "CreateHookLBW //Inspire": "Create Hook LoRA Block Weight",
    "SaveLBW //Inspire": "Save LoRA Block Weight",
    "LoadLBW //Inspire": "Load LoRA Block Weight",
}
