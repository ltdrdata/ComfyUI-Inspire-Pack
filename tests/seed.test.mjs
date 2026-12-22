import assert from 'node:assert/strict';
import test, { mock } from 'node:test';

import { makeApi, makeApp, makeNode, openPage } from './page.mjs';

function numbered(node) {
    for (const widget of node.widgets)
        if (widget.name === 'seed' || widget.name === 'noise_seed')
            widget.type = 'number';
    return node;
}

async function page(nodes, queued = []) {
    const app = makeApp({ _nodes_by_id: nodes });
    const api = makeApi({ queuePrompt: async (...args) => { queued.push(args); return { prompt_id: 'unit' }; } });
    const impact = { get_wildcards_list: () => [], get_wildcard_label: () => 'Select Wildcard', is_wildcard_label: () => false, load_wildcard_status: async () => {} };
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api }, '/ComfyUI-Impact-Pack/impact-pack.js': impact },
                   'prompt.js', 'seed.js');
    return { app, api, queued };
}

function graph() {
    const seed = makeNode('GlobalSeed //Inspire', { value: 100, last_seed: '7' });
    seed.type = 'GlobalSeed //Inspire';
    const nodes = {
        1: seed,
        3: numbered(makeNode('KSampler //Inspire', { seed: 11 })),
        4: numbered(makeNode('SeedExplorer //Inspire')),
        5: numbered(makeNode('LoraLoaderBlockWeight //Inspire', { seed: 13 })),
    };
    for (const id in nodes)
        nodes[id].id = Number(id);
    return nodes;
}

const value = (node, name) => node.widgets.find(widget => widget.name === name).value;

// A subgraph as frontend 1.59 holds it: a promoted seed widget is linked to an input of the subgraph, `promoted` maps
// the ID of the node inside to the name of that input.
function subgraph(nodes, promoted = {}) {
    const links = new Map();
    for (const [id, node] of Object.entries(nodes)) {
        node.inputs = [];
        if (id in promoted) {
            node.inputs.push({ name: 'seed', widget: { name: 'seed' }, link: links.size + 1 });
            links.set(links.size + 1, { resolve: () => ({ subgraphInput: { name: promoted[id] } }) });
        }
        node.getSlotFromWidget = widget => node.inputs.find(input => input.widget?.name === widget.name);
    }
    return { _nodes_by_id: nodes, getLink: id => links.get(id) };
}

// A subgraph node shows the promoted inputs as widgets of its own.
function host(graph, values) {
    const node = { type: '5c8a2323-3962-42a4-be50-8ac3215cf956', subgraph: graph, widgets: [], inputs: [] };
    for (const [name, value] of Object.entries(values)) {
        node.widgets.push({ name, type: 'number', value });
        node.inputs.push({ name, widget: { name }, link: null });
    }
    node.getSlotFromWidget = widget => node.inputs.find(input => input.widget?.name === widget.name);
    return node;
}

const inner = () => ({ 4: numbered(makeNode('KSampler //Inspire', { seed: 2 })), 5: numbered(makeNode('KSampler //Inspire', { seed: 3 })) });
const values = node => node.widgets.map(widget => widget.value);

test('the seeds the server sent are written into the seed widgets and the Global Seed', async () => {
    const nodes = graph();
    const { api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: 101, seed_map: { 3: 101 } });
    assert.equal(value(nodes[1], 'value'), 101);
    assert.equal(value(nodes[1], 'last_seed'), 100);
    assert.equal(value(nodes[3], 'seed'), 101);
    assert.equal(value(nodes[5], 'seed'), 13);
});

test('without a value from the server the Global Seed keeps its value and remembers it as the last seed', async () => {
    const nodes = graph();
    const { api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: null, seed_map: {} });
    assert.equal(value(nodes[1], 'value'), 100);
    assert.equal(value(nodes[1], 'last_seed'), 100);
});

test('a seed promoted to a subgraph node shows the seed of the server on the subgraph node', async () => {
    const nodes = inner();
    const root = { 8: host(subgraph(nodes, { 4: 'seed', 5: 'seed_1' }), { seed: 2, seed_1: 3 }) };
    const { api } = await page(root);
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '8:4': 201, '8:5': 202 } });
    assert.deepEqual(values(root[8]), [201, 202]);
    assert.deepEqual([value(nodes[4], 'seed'), value(nodes[5], 'seed')], [201, 202]);
});

test('two subgraph nodes of one subgraph each show their own seeds', async () => {
    const graph = subgraph(inner(), { 4: 'seed', 5: 'seed_1' });
    const nodes = { 8: host(graph, { seed: 2, seed_1: 3 }), 9: host(graph, { seed: 2, seed_1: 3 }) };
    const { api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '8:4': 201, '8:5': 202, '9:4': 203, '9:5': 204 } });
    assert.deepEqual(values(nodes[8]), [201, 202]);
    assert.deepEqual(values(nodes[9]), [203, 204]);
});

test('a seed promoted through a subgraph inside a subgraph shows on the outer subgraph node', async () => {
    const nodes = inner();
    const middle = host(subgraph(nodes, { 4: 'seed', 5: 'seed_1' }), { seed: 2, seed_1: 3 });
    const root = { 9: host(subgraph({ 8: middle }, { 8: 'seed' }), { seed: 5555 }) };
    const { api } = await page(root);
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '9:8:4': 201, '9:8:5': 202 } });
    assert.deepEqual(values(root[9]), [201]);
    assert.deepEqual(values(middle), [201, 202]);
});

test('a seed widget whose promotion was removed shows its seed inside the subgraph, the promoted one on the subgraph node', async () => {
    const nodes = inner();
    const root = { 8: host(subgraph(nodes, { 5: 'seed_1' }), { seed_1: 3 }) };
    const { api } = await page(root);
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '8:4': 201, '8:5': 202 } });
    assert.equal(value(nodes[4], 'seed'), 201);
    assert.deepEqual(values(root[8]), [202]);
});

test('with a frontend that promotes nothing the seed widgets inside the subgraph show the seeds', async () => {
    const nodes = inner();
    const root = { 8: host(subgraph(nodes), {}) };
    const { api, queued } = await page(root);
    await api.queuePrompt(0, { output: {}, workflow: {} });
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '8:4': 201, '8:5': 202 } });
    assert.deepEqual([value(nodes[4], 'seed'), value(nodes[5], 'seed')], [201, 202]);
    assert.deepEqual(queued[0][1].workflow.widget_idx_map['8:5'], { seed: 0, sampler_name: 4, scheduler: 5 });
});

test('the prompt tells the server which widgets of the subgraph nodes show a promoted seed', async () => {
    const graph = subgraph(inner(), { 5: 'seed_1' });
    const nodes = { 8: host(graph, { seed_1: 3 }), 9: host(graph, { seed_1: 3 }) };
    const { api, queued } = await page(nodes);
    await api.queuePrompt(0, { output: {}, workflow: {} });
    const { widget_idx_map } = queued[0][1].workflow;
    assert.deepEqual(widget_idx_map['8:4'], { seed: 0, sampler_name: 4, scheduler: 5 });
    assert.deepEqual(widget_idx_map['8:5'], { seed: 0, sampler_name: 4, scheduler: 5, promoted_seed: [['8', 0, 'seed_1']] });
    assert.deepEqual(widget_idx_map['9:5'].promoted_seed, [['9', 0, 'seed_1']]);
});

test('the prompt goes to the server with the widget indices of every seed, sampler and scheduler', async () => {
    const nodes = graph();
    const { api, queued } = await page(nodes);
    const output = { 3: { class_type: 'KSampler //Inspire' } };
    await api.queuePrompt(0, { output, workflow: {} }, 'unit');
    assert.equal(queued.length, 1);
    const [number, { workflow }, extra] = queued[0];
    assert.equal(number, 0);
    assert.equal(extra, 'unit');
    assert.deepEqual(workflow.widget_idx_map, {
        3: { seed: 0, sampler_name: 4, scheduler: 5 },
        5: { seed: 5 },
    });
});

function linkedFromAnotherNode(node, name) {
    node.inputs = [...node.inputs ?? [], { name, widget: { name }, link: 77 }];
}

test('a seed linked from another node is left out of the indices', async () => {
    const nodes = graph();
    linkedFromAnotherNode(nodes[3], 'seed');
    const { api, queued } = await page(nodes);
    await api.queuePrompt(0, { output: {}, workflow: {} });
    assert.deepEqual(queued[0][1].workflow.widget_idx_map[3], { sampler_name: 4, scheduler: 5 });
});

test('a sampler and a scheduler linked from another node are left out of the indices', async () => {
    const nodes = graph();
    linkedFromAnotherNode(nodes[3], 'sampler_name');
    linkedFromAnotherNode(nodes[3], 'scheduler');
    const { api, queued } = await page(nodes);
    await api.queuePrompt(0, { output: {}, workflow: {} });
    assert.deepEqual(queued[0][1].workflow.widget_idx_map[3], { seed: 0 });
});

test('inside a subgraph a seed linked from the node beside it is left out, the promoted one stays', async () => {
    const nodes = inner();
    const graph = subgraph(nodes, { 5: 'seed_1' });
    nodes[4].inputs.push({ name: 'seed', widget: { name: 'seed' }, link: 77 });
    const { api, queued } = await page({ 8: host(graph, { seed_1: 3 }) });
    await api.queuePrompt(0, { output: {}, workflow: {} });
    const { widget_idx_map } = queued[0][1].workflow;
    assert.deepEqual(widget_idx_map['8:4'], { sampler_name: 4, scheduler: 5 });
    assert.deepEqual(widget_idx_map['8:5'], { seed: 0, sampler_name: 4, scheduler: 5, promoted_seed: [['8', 0, 'seed_1']] });
});

test('a promoted seed whose widget on the subgraph node is linked from another node is left out', async () => {
    const nodes = inner();
    const root = { 8: host(subgraph(nodes, { 5: 'seed_1' }), { seed_1: 3 }) };
    root[8].inputs[0].link = 77;
    const { api, queued } = await page(root);
    await api.queuePrompt(0, { output: {}, workflow: {} });
    assert.deepEqual(queued[0][1].workflow.widget_idx_map['8:5'], { sampler_name: 4, scheduler: 5 });
});

test('the seeds of Global Seed stay in the widgets after the page has applied control_after_generate', async () => {
    const nodes = graph();
    const { app, api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: 101, seed_map: { 3: 101 } });
    nodes[3].widgets[0].value = 4242;
    const drawn = app.canvas.dirty;
    api.dispatch('promptQueued', { number: 0, batchCount: 1 });
    assert.equal(value(nodes[3], 'seed'), 101);
    assert.equal(value(nodes[1], 'value'), 101);
    assert.equal(value(nodes[1], 'last_seed'), 100);
    assert.ok(app.canvas.dirty > drawn, 'the canvas is drawn again with the seed');
});

test('after a batch the widgets show the seeds of its last prompt, on a subgraph node too', async () => {
    const nodes = inner();
    const root = { 8: host(subgraph(nodes, { 4: 'seed' }), { seed: 2 }) };
    const { api } = await page(root);
    api.dispatch('inspire-global-seed', { value: 201, seed_map: { '8:4': 201 } });
    api.dispatch('inspire-global-seed', { value: 202, seed_map: { '8:4': 202 } });
    root[8].widgets[0].value = 4242;
    nodes[4].widgets[0].value = 4242;
    api.dispatch('promptQueued', { number: 0, batchCount: 2 });
    assert.deepEqual([value(root[8], 'seed'), value(nodes[4], 'seed')], [202, 202]);
});

test('the seeds of a prompt that the server refused are not written after a later prompt without Global Seed', async () => {
    const nodes = graph();
    const { api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: 101, seed_map: { 3: 101 } });
    await api.queuePrompt(0, { output: { 3: { class_type: 'KSampler //Inspire' } }, workflow: {} });
    nodes[3].widgets[0].value = 4242;
    api.dispatch('promptQueued', { number: 0, batchCount: 1 });
    assert.equal(value(nodes[3], 'seed'), 4242);
});

test('a prompt that got no seed from Global Seed leaves the widgets to their own control_after_generate', async () => {
    const nodes = graph();
    const { api } = await page(nodes);
    api.dispatch('inspire-global-seed', { value: 101, seed_map: { 3: 101 } });
    api.dispatch('promptQueued', { number: 0, batchCount: 1 });
    nodes[3].widgets[0].value = 4242;
    api.dispatch('promptQueued', { number: 0, batchCount: 1 });
    assert.equal(value(nodes[3], 'seed'), 4242);
});

test('with a Global Seed in the prompt the next prompt waits for the seeds of the server', async () => {
    const { api } = await page(graph());
    let done = false;
    const queued = api.queuePrompt(0, { output: { 1: { class_type: 'GlobalSeed //Inspire' } }, workflow: {} }).then(() => { done = true; });
    for (let turn = 0; turn < 5; turn++)
        await Promise.resolve();
    assert.equal(done, false);
    api.dispatch('inspire-global-seed', { value: 101, seed_map: {} });
    await queued;
    assert.equal(done, true);
});

test('without a Global Seed the page gets the answer of the server without a wait', async () => {
    const { api } = await page(graph());
    mock.timers.enable({ apis: ['setTimeout'] });
    try {
        let answer;
        api.queuePrompt(0, { output: { 3: { class_type: 'KSampler //Inspire' } }, workflow: {} }).then(result => { answer = result; });
        for (let turn = 0; turn < 10; turn++)
            await Promise.resolve();
        assert.deepEqual(answer, { prompt_id: 'unit' });
    }
    finally {
        mock.timers.reset();
    }
});

test('when the seeds do not come the next prompt goes after one second', async () => {
    const { api } = await page(graph());
    mock.timers.enable({ apis: ['setTimeout'] });
    try {
        let done = false;
        const queued = api.queuePrompt(0, { output: { 1: { class_type: 'GlobalSeed //Inspire' } }, workflow: {} }).then(() => { done = true; });
        for (let turn = 0; turn < 5; turn++)
            await Promise.resolve();
        mock.timers.tick(999);
        await Promise.resolve();
        assert.equal(done, false);
        mock.timers.tick(1);
        await queued;
        assert.equal(done, true);
    }
    finally {
        mock.timers.reset();
    }
});
