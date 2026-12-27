import random

import nodes
import server
from enum import Enum
from . import prompt_support
from aiohttp import web
from . import backend_support
from .libs import common
import logging


max_seed = 2**32 - 1
MUTED = 2


@server.PromptServer.instance.routes.get("/inspire/prompt_builder")
def prompt_builder(request):
    result = {"presets": []}

    if "category" in request.rel_url.query:
        category = request.rel_url.query["category"]
        if category in prompt_support.prompt_builder_preset:
            result['presets'] = prompt_support.prompt_builder_preset[category]

    return web.json_response(result)


@server.PromptServer.instance.routes.get("/inspire/cache/remove")
def cache_remove(request):
    if "key" in request.rel_url.query:
        key = request.rel_url.query["key"]
        if key not in backend_support.cache and key.isdecimal():
            key = int(key)

        if key in backend_support.cache:
            del backend_support.cache[key]
        else:
            logging.warning(f"[Inspire Pack] ShowCachedInfo: invalid data key {key}")

    return web.Response(status=200)


@server.PromptServer.instance.routes.get("/inspire/cache/clear")
def cache_clear(request):
    backend_support.cache.clear()
    return web.Response(status=200)


@server.PromptServer.instance.routes.get("/inspire/cache/list")
def cache_refresh(request):
    return web.Response(text=backend_support.ShowCachedInfo.get_data(), status=200)


@server.PromptServer.instance.routes.post("/inspire/cache/settings")
async def set_cache_settings(request):
    data = await request.text()
    try:
        backend_support.ShowCachedInfo.set_cache_settings(data)
        return web.Response(text='OK', status=200)
    except Exception as e:
        return web.Response(text=f"{e}", status=500)


class SGmode(Enum):
    FIX = 1
    INCR = 2
    DECR = 3
    RAND = 4


def counted_up(value):
    return 0 if value == max_seed else value + 1


class SeedGenerator:
    def __init__(self, base_value, action):
        self.base_value = base_value

        if action == "fixed" or action == "increment" or action == "decrement" or action == "randomize":
            self.action = SGmode.FIX
        elif action == 'increment for each node':
            self.action = SGmode.INCR
        elif action == 'decrement for each node':
            self.action = SGmode.DECR
        elif action == 'randomize for each node':
            self.action = SGmode.RAND

    def next(self):
        seed = self.base_value

        if self.action == SGmode.INCR:
            self.base_value = counted_up(self.base_value)
        elif self.action == SGmode.DECR:
            self.base_value -= 1
            if self.base_value < 0:
                self.base_value = max_seed
        elif self.action == SGmode.RAND:
            self.base_value = random.randint(0, max_seed)

        return seed


def control_seed(v):
    action = v['inputs']['action']
    value = v['inputs']['value']

    if action == 'increment' or action == 'increment for each node':
        value = counted_up(value)
    elif action == 'decrement' or action == 'decrement for each node':
        value -= 1
        if value < 0:
            value = max_seed
    elif action == 'randomize' or action == 'randomize for each node':
        value = random.randint(0, max_seed)

    v['inputs']['value'] = value

    return value


def prompt_seed_update(json_data):
    try:
        widget_idx_map = json_data['extra_data']['extra_pnginfo']['workflow']['widget_idx_map']
    except Exception:
        return False, None

    value = None
    mode = None
    node = None
    action = None

    for k, v in json_data['prompt'].items():
        if 'class_type' not in v:
            continue

        cls = v['class_type']
        if cls == 'GlobalSeed //Inspire':
            mode = v['inputs']['mode']
            action = v['inputs']['action']
            value = v['inputs']['value']
            node = k, v

    # control before generated
    if mode is not None and mode:
        value = control_seed(node[1])

    if value is not None:
        seed_generator = SeedGenerator(value, action)

        for k, v in json_data['prompt'].items():
            for k2, v2 in v['inputs'].items():
                if isinstance(v2, str) and '$GlobalSeed.value$' in v2:
                    v['inputs'][k2] = v2.replace('$GlobalSeed.value$', str(value))

            if k not in widget_idx_map or ('seed' not in widget_idx_map[k] and 'noise_seed' not in widget_idx_map[k]):
                continue

            if 'seed' in v['inputs']:
                if isinstance(v['inputs']['seed'], int):
                    v['inputs']['seed'] = seed_generator.next()

            if 'noise_seed' in v['inputs']:
                if isinstance(v['inputs']['noise_seed'], int):
                    v['inputs']['noise_seed'] = seed_generator.next()

            for k2, v2 in v['inputs'].items():
                if isinstance(v2, str) and '$GlobalSeed.value$' in v2:
                    v['inputs'][k2] = v2.replace('$GlobalSeed.value$', str(value))

    # control after generated
    if mode is not None and not mode:
        control_seed(node[1])

    return value is not None, mode


def workflow_nodes(workflow):
    subgraphs = {x['id']: x for x in workflow.get('definitions', {}).get('subgraphs', [])}

    def walk(nodes, prefix):
        for node in nodes:
            node_id = prefix + str(node['id'])
            yield node_id, node
            if node.get('type') in subgraphs:
                yield from walk(subgraphs[node['type']]['nodes'], node_id + ':')

    return walk(workflow['nodes'], '')


# With Comfy.Workflow.NamedValuesRestore the page restores a widget from widgets_values_named in place of widgets_values.
def save_widget(node, idx, name, value):
    node['widgets_values'][idx] = value
    if name in node.get('widgets_values_named', {}):
        node['widgets_values_named'][name] = value


def workflow_seed_update(json_data, mode):
    workflow = json_data['extra_data']['extra_pnginfo']['workflow']
    widget_idx_map = workflow['widget_idx_map']
    prompt = json_data['prompt']
    nodes = dict(workflow_nodes(workflow))

    updated_seed_map = {}
    value = None
    for node_id, node in nodes.items():
        if node_id in prompt:
            if node['type'] == 'GlobalSeed //Inspire':
                if prompt[node_id]['inputs']['action'].endswith('for each node'):
                    node['mode'] = MUTED
                elif mode is True:
                    save_widget(node, 3, 'last_seed', node['widgets_values'][0])
                    save_widget(node, 0, 'value', prompt[node_id]['inputs']['value'])
                    save_widget(node, 2, 'action', 'fixed')

                value = prompt[node_id]['inputs']['value']

            elif node_id in widget_idx_map:
                name = 'noise_seed' if 'noise_seed' in prompt[node_id]['inputs'] else 'seed'
                seed = prompt[node_id]['inputs'].get(name)
                widget_idx = widget_idx_map[node_id].get(name)

                if widget_idx is not None and isinstance(seed, int):
                    save_widget(node, widget_idx, name, seed)
                    # the subgraph nodes that the frontend promoted this seed to restore it from their own widgets
                    for promoted in widget_idx_map[node_id].get('promoted_seed', []):
                        host_id, host_idx = promoted[:2]
                        sent_by_a_page_from_before_the_names = len(promoted) == 2
                        save_widget(nodes[host_id], host_idx, None if sent_by_a_page_from_before_the_names else promoted[2], seed)
                    updated_seed_map[node_id] = seed

    server.PromptServer.instance.send_sync("inspire-global-seed", {"value": value, "seed_map": updated_seed_map})


def combo_options(class_type, name):
    node = nodes.NODE_CLASS_MAPPINGS.get(class_type)
    input_types = node.INPUT_TYPES() if node is not None else {}
    spec = input_types.get('required', {}).get(name) or input_types.get('optional', {}).get(name) or ([],)
    if isinstance(spec[0], (list, tuple)):
        return spec[0]
    return spec[1].get('options', []) if len(spec) > 1 else []


def prompt_sampler_update(json_data):
    try:
        widget_idx_map = json_data['extra_data']['extra_pnginfo']['workflow']['widget_idx_map']
    except Exception:
        return None

    workflow = json_data['extra_data']['extra_pnginfo']['workflow']
    prompt = json_data['prompt']

    sampler_name = None
    scheduler = None

    for v in prompt.values():
        cls = v.get('class_type')
        if cls == 'GlobalSampler //Inspire':
            sampler_name = v['inputs']['sampler_name']
            scheduler = v['inputs']['scheduler']

    if sampler_name is None:
        return

    for node_id, node in workflow_nodes(workflow):
        cls = node.get('type')
        if cls == 'GlobalSampler //Inspire' or cls is None:
            continue

        if node_id in prompt and node_id in widget_idx_map:
            sampler_widget_idx = widget_idx_map[node_id].get('sampler_name')
            scheduler_widget_idx = widget_idx_map[node_id].get('scheduler')

            prompt_inputs = prompt[node_id]['inputs']

            if ('sampler_name' in prompt_inputs and 'scheduler' in prompt_inputs and
                    isinstance(prompt_inputs['sampler_name'], str) and 'scheduler' in prompt_inputs):

                if sampler_widget_idx is not None:
                    prompt_inputs['sampler_name'] = sampler_name
                    save_widget(node, sampler_widget_idx, 'sampler_name', sampler_name)
                    server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": node_id, "widget_name": 'sampler_name', "type": "text", "data": sampler_name})

                if scheduler_widget_idx is not None and scheduler in combo_options(prompt[node_id]['class_type'], 'scheduler'):
                    prompt_inputs['scheduler'] = scheduler
                    save_widget(node, scheduler_widget_idx, 'scheduler', scheduler)
                    server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": node_id, "widget_name": 'scheduler', "type": "text", "data": scheduler})


def workflow_loadimage_update(json_data):
    prompt = json_data['prompt']

    for v in prompt.values():
        if 'class_type' in v and v['class_type'] == 'LoadImage //Inspire':
            v['inputs']['image'] = "#DATA"


def constant_text(value, prompt):
    if isinstance(value, str):
        return value
    source = prompt.get(value[0], {})
    if source.get('class_type') in ('PrimitiveString', 'PrimitiveStringMultiline'):
        text = source['inputs'].get('value')
        if isinstance(text, str):
            return text
    return None


def constant_seed(value, prompt):
    if not isinstance(value, list):
        return int(value)
    source = prompt.get(value[0], {})
    seed = source.get('inputs', {}).get({'ImpactInt': 'value', 'Seed (rgthree)': 'seed'}.get(source.get('class_type')))
    return seed if isinstance(seed, int) else None


def populate_during_run(inputs, wildcard_key, populated_key):
    inputs[populated_key] = inputs[wildcard_key]


populated_widget_idx = {
    'WildcardEncode //Inspire': {'populated_text': 3, 'mode': 4},
    'RegionalWildcardEncode //Inspire': {'populated_text': 1, 'mode': 2},
    'RegionalWildcardEncodeColorMask //Inspire': {'populated_text': 2, 'mode': 3},
    'MakeBasicPipe //Inspire': {'wildcard_mode': 7, 'positive_populated_text': 8, 'negative_populated_text': 9},
}


def populate_wildcards(json_data):
    prompt = json_data['prompt']

    if 'ImpactWildcardProcessor' in nodes.NODE_CLASS_MAPPINGS:
        if not hasattr(nodes.NODE_CLASS_MAPPINGS['ImpactWildcardProcessor'], 'process'):
            logging.warning("[Inspire Pack] Your Impact Pack is outdated. Please update to the latest version.")
            return

        wildcard_process = nodes.NODE_CLASS_MAPPINGS['ImpactWildcardProcessor'].process
        updated_widget_values = {}
        for k, v in prompt.items():
            if 'class_type' in v and 'populated_text' in populated_widget_idx.get(v['class_type'], ()):
                inputs = v['inputs']

                # legacy adapter
                if isinstance(inputs['mode'], bool):
                    if inputs['mode']:
                        new_mode = 'populate'
                    else:
                        new_mode = 'fixed'

                    inputs['mode'] = new_mode

                if inputs['mode'] == 'populate' and isinstance(inputs['populated_text'], str):
                    wildcard_text = constant_text(inputs['wildcard_text'], prompt)
                    input_seed = constant_seed(inputs['seed'], prompt)

                    if wildcard_text is None or input_seed is None:
                        populate_during_run(inputs, 'wildcard_text', 'populated_text')
                        continue

                    inputs['populated_text'] = wildcard_process(text=wildcard_text, seed=input_seed)
                    inputs['mode'] = 'reproduce'

                    server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": k, "widget_name": "populated_text", "type": "text", "data": inputs['populated_text']})
                    updated_widget_values[k] = {'populated_text': inputs['populated_text'], 'mode': 'reproduce'}

                if inputs['mode'] == 'reproduce':
                    server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": k, "widget_name": "mode", "type": "text", "data": 'populate'})

            elif 'class_type' in v and v['class_type'] == 'MakeBasicPipe //Inspire':
                inputs = v['inputs']
                sides = [side for side in ('positive', 'negative') if isinstance(inputs[f'{side}_populated_text'], str)]
                if inputs['wildcard_mode'] == 'populate' and sides:
                    texts = [constant_text(inputs[f'{side}_wildcard_text'], prompt) for side in sides]
                    input_seed = constant_seed(inputs['seed'], prompt)

                    if None in texts or input_seed is None:
                        for side in sides:
                            populate_during_run(inputs, f'{side}_wildcard_text', f'{side}_populated_text')
                        continue

                    for side, text in zip(sides, texts):
                        inputs[f'{side}_populated_text'] = wildcard_process(text=text, seed=input_seed)
                        server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": k, "widget_name": f"{side}_populated_text", "type": "text", "data": inputs[f'{side}_populated_text']})

                    inputs['wildcard_mode'] = 'reproduce'
                    updated_widget_values[k] = {**{f'{side}_populated_text': inputs[f'{side}_populated_text'] for side in sides}, 'wildcard_mode': 'reproduce'}

                if inputs['wildcard_mode'] == 'reproduce':
                    server.PromptServer.instance.send_sync("inspire-node-feedback", {"node_id": k, "widget_name": "wildcard_mode", "type": "text", "data": 'populate'})

        if 'extra_data' in json_data and 'extra_pnginfo' in json_data['extra_data']:
            extra_pnginfo = json_data['extra_data']['extra_pnginfo']
            if 'workflow' in extra_pnginfo and extra_pnginfo['workflow'] is not None and 'nodes' in extra_pnginfo['workflow']:
                for key, node in workflow_nodes(extra_pnginfo['workflow']):
                    for name, value in updated_widget_values.get(key, {}).items():
                        save_widget(node, populated_widget_idx[prompt[key]['class_type']][name], name, value)


def force_reset_useless_params(json_data):
    prompt = json_data['prompt']

    for k, v in prompt.items():
        if 'class_type' in v and v['class_type'] == 'PromptBuilder //Inspire':
            v['inputs']['category'] = '#PLACEHOLDER'

    return json_data


def clear_unused_node_changed_cache(json_data):
    prompt = json_data['prompt']

    unused = []
    for x in common.changed_cache.keys():
        if x not in prompt:
            unused.append(x)

    for x in unused:
        del common.changed_cache[x]
        del common.changed_count_cache[x]

    return json_data


def onprompt(json_data):
    is_changed, mode = prompt_seed_update(json_data)
    if is_changed:
        workflow_seed_update(json_data, mode)

    prompt_sampler_update(json_data)

    workflow_loadimage_update(json_data)
    populate_wildcards(json_data)

    force_reset_useless_params(json_data)
    clear_unused_node_changed_cache(json_data)

    return json_data


server.PromptServer.instance.add_on_prompt_handler(onprompt)


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
