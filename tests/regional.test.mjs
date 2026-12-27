import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApi, makeApp, makeNode, openPage } from './page.mjs';

const [{ closeStrip, stripWarning }] = await openPage({ '/scripts/app.js': { app: makeApp(), ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'regional.js');

async function applyNode(type, inputs) {
    const app = makeApp();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'regional.js');
    class NodeType {}
    await app.extensions[0].beforeRegisterNodeDef(NodeType, { name: type }, app);
    const node = Object.assign(new NodeType(), {
        inputs: inputs.map(([name, type, widget]) => ({ name, type, link: null, widget })),
        addInput(name, type) { this.inputs.push({ name, type, link: null }); },
        removeInput(index) {
            const [{ link }] = this.inputs.splice(index, 1);
            if (link !== null)
                this.onConnectionsChange(1, index, false, { id: link });
        },
    });
    node.onNodeCreated?.();
    return node;
}

const names = node => node.inputs.map(input => input.name);

function slot(node, name) {
    const index = names(node).indexOf(name);
    assert.notEqual(index, -1, `no input ${name} in ${names(node)}`);
    return index;
}

async function link(node, name, id) {
    const index = slot(node, name);
    node.inputs[index].link = id;
    node.onConnectionsChange(1, index, id !== null, { id });
    await null;
}

const slotsAsDrawn = node => [...node.inputs.filter(input => !input.widget), ...node.inputs.filter(input => input.widget)].map(input => [input.name, input.link]);
const types = node => Object.fromEntries(node.inputs.map(input => [input.name, input.type]));

const inputsOfNewNode = [['model', 'MODEL'], ['positive', 'CONDITIONING'], ['negative', 'CONDITIONING'], ['regional_adapter1', 'REGIONAL_ADAPTER'], ['adapter_scope', 'COMBO', { name: 'adapter_scope' }]];

test('apply regional adapters: each linked entry gets a free input after it, and an unlinked one goes away', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
    await link(node, 'model', 10);
    await link(node, 'regional_adapter1', 11);
    await link(node, 'regional_adapter2', 12);
    assert.deepEqual(slotsAsDrawn(node), [['model', 10], ['positive', null], ['negative', null],
                                   ['regional_adapter1', 11], ['regional_adapter2', 12], ['regional_adapter3', null], ['adapter_scope', null]]);
    assert.deepEqual(types(node), { model: 'MODEL', positive: 'CONDITIONING', negative: 'CONDITIONING', adapter_scope: 'COMBO',
                                    regional_adapter1: 'REGIONAL_ADAPTER', regional_adapter2: 'REGIONAL_ADAPTER', regional_adapter3: 'REGIONAL_ADAPTER' });
    await link(node, 'regional_adapter1', null);
    assert.deepEqual(slotsAsDrawn(node), [['model', 10], ['positive', null], ['negative', null], ['regional_adapter1', 12], ['regional_adapter2', null], ['adapter_scope', null]]);
});

test('apply regional adapters: with its only linked entry unlinked, one free entry stays', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
    await link(node, 'regional_adapter1', 11);
    await link(node, 'regional_adapter1', null);
    assert.deepEqual(slotsAsDrawn(node), [['model', null], ['positive', null], ['negative', null], ['regional_adapter1', null], ['adapter_scope', null]]);
});

test('apply regional adapters: with its first entry unlinked, the inputs are in the order that a load gives them', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
    await link(node, 'regional_adapter1', 11);
    await link(node, 'regional_adapter2', 12);
    await link(node, 'regional_adapter1', null);
    assert.deepEqual(names(node), [...names(await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode)), 'regional_adapter2']);
});

test('apply regional adapters: unlinking the model, a prompt or adapter_scope keeps its input and the entries', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
    const others = { model: 10, positive: 20, negative: 21, adapter_scope: 30 };
    for (const [name, id] of Object.entries({ ...others, regional_adapter1: 11, regional_adapter2: 12 }))
        await link(node, name, id);
    const entries = [['regional_adapter1', 11], ['regional_adapter2', 12], ['regional_adapter3', null]];
    assert.deepEqual(slotsAsDrawn(node), [['model', 10], ['positive', 20], ['negative', 21], ...entries, ['adapter_scope', 30]]);
    for (const name of Object.keys(others))
        await link(node, name, null);
    assert.deepEqual(slotsAsDrawn(node), [['model', null], ['positive', null], ['negative', null], ...entries, ['adapter_scope', null]]);
});

test('apply regional adapters: a load puts the saved entries after the inputs of a new node and changes none of them', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
    node.inputs.push(...['regional_adapter2', 'regional_adapter3'].map(name => ({ name, type: 'REGIONAL_ADAPTER', link: null })));
    await link(node, 'regional_adapter1', 11);
    await link(node, 'regional_adapter2', 12);
    assert.deepEqual(slotsAsDrawn(node), [['model', null], ['positive', null], ['negative', null],
                                   ['regional_adapter1', 11], ['regional_adapter2', 12], ['regional_adapter3', null], ['adapter_scope', null]]);
});

// Frontends up to 1.52 report the old link gone before they make the new one. Later ones make the new one first, and it is lost when its input goes away.
async function dropOnLinked(node, name, id, newLinkFirst) {
    const index = slot(node, name), input = node.inputs[index], old = input.link;
    input.link = newLinkFirst ? id : null;
    node.onConnectionsChange(1, index, false, { id: old });
    if (!newLinkFirst)
        node.inputs[index].link = id;
    if (!newLinkFirst || node.inputs.includes(input))
        node.onConnectionsChange(1, index, true, { id });
    await null;
}

for (const newLinkFirst of [true, false]) {
    for (const [count, entry] of [[1, 1], [3, 1], [3, 2], [3, 3]]) {
        test(`apply regional adapters: a link dropped on entry ${entry} of ${count} replaces the link of that entry only, the new link made ${newLinkFirst ? 'before' : 'after'} the old one is reported gone`, async () => {
            const node = await applyNode('ApplyRegionalAdapters //Inspire', inputsOfNewNode);
            const ids = [11, 12, 13].slice(0, count);
            for (const [i, id] of ids.entries())
                await link(node, `regional_adapter${i + 1}`, id);
            await dropOnLinked(node, `regional_adapter${entry}`, 20, newLinkFirst);
            assert.deepEqual(slotsAsDrawn(node), [['model', null], ['positive', null], ['negative', null],
                                           ...[...ids.with(entry - 1, 20), null].map((id, i) => [`regional_adapter${i + 1}`, id]), ['adapter_scope', null]]);
        });
    }
}

test('ApplyRegionalIPAdapters //Inspire: a link dropped on a linked entry replaces the link of that entry only', async () => {
    const node = await applyNode('ApplyRegionalIPAdapters //Inspire', [['ipadapter_pipe', 'IPADAPTER_PIPE'], ['regional_ipadapter1', 'REGIONAL_IPADAPTER']]);
    await link(node, 'regional_ipadapter1', 11);
    await link(node, 'regional_ipadapter2', 12);
    await dropOnLinked(node, 'regional_ipadapter1', 20, true);
    assert.deepEqual(slotsAsDrawn(node), [['ipadapter_pipe', null], ['regional_ipadapter1', 20], ['regional_ipadapter2', 12], ['regional_ipadapter3', null]]);
});

test('ApplyRegionalIPAdapters //Inspire: unlinking ipadapter_pipe keeps its input and the entries', async () => {
    const node = await applyNode('ApplyRegionalIPAdapters //Inspire', [['ipadapter_pipe', 'IPADAPTER_PIPE'], ['regional_ipadapter1', 'REGIONAL_IPADAPTER']]);
    await link(node, 'ipadapter_pipe', 10);
    await link(node, 'regional_ipadapter1', 11);
    await link(node, 'regional_ipadapter2', 12);
    await link(node, 'ipadapter_pipe', null);
    assert.deepEqual(slotsAsDrawn(node), [['ipadapter_pipe', null], ['regional_ipadapter1', 11], ['regional_ipadapter2', 12], ['regional_ipadapter3', null]]);
});

// Regional Adapter, IPAdapter Pipe Options and a reroute take the pipe at their first input.
function linked(source, node) {
    node.getInputNode = slot => slot === 0 ? source : null;
    return node;
}

const helper = preset => Object.assign(makeNode('IPAdapterModelHelper //Inspire', { preset }), { inputs: [] });
const regionalAdapter = (source, end_at) => linked(source, Object.assign(makeNode('RegionalAdapter //Inspire', { end_at }), { inputs: [] }));
const shown = node => stripWarning(node) ?? [];
const set = (node, name, value) => { node.widgets.find(w => w.name === name).value = value; };
const stripes = ['⚠ FLUX.1 InstantX: end_at above 0.7', 'lays vertical stripes over the picture.', 'Use 0.7.'];

test('regional adapter: the warning follows the pipe through IPAdapter Pipe Options', () => {
    assert.deepEqual(shown(regionalAdapter(linked(helper('FLUX.1 InstantX'), makeNode('IPAdapterPipeOptions //Inspire')), 1)), stripes);
});

test('regional adapter: the warning follows the pipe through a reroute', () => {
    assert.deepEqual(shown(regionalAdapter(linked(helper('FLUX.1 InstantX'), { type: 'Reroute' }), 1)), stripes);
});

test('regional adapter: no warning on the pipe of another preset, the SD3.5 InstantX file included', () => {
    assert.deepEqual(shown(regionalAdapter(helper('FLUX.1 XLabs'), 1)), []);
    assert.deepEqual(shown(regionalAdapter(helper('SD3.5 Large InstantX'), 1)), []);
});

test('regional adapter: no warning on the pipe of another kind of adapter', () => {
    assert.deepEqual(shown(regionalAdapter(makeNode('PulidModelHelper //Inspire'), 1)), []);
});

test('regional adapter: no warning without a pipe linked', () => {
    assert.deepEqual(shown(regionalAdapter(null, 1)), []);
});

test('regional adapter: end_at 0.7 shows no warning, 0.701 shows it', () => {
    assert.deepEqual(shown(regionalAdapter(helper('FLUX.1 InstantX'), 0.7)), []);
    assert.deepEqual(shown(regionalAdapter(helper('FLUX.1 InstantX'), 0.701)), stripes);
});

test('regional adapter: a closed strip stays closed while end_at stays above 0.7', () => {
    const node = regionalAdapter(helper('FLUX.1 InstantX'), 1);
    closeStrip(node);
    assert.deepEqual(shown(node), []);
    set(node, 'end_at', 0.9);
    assert.deepEqual(shown(node), []);
});

test('regional adapter: closing the strip of one node leaves the strip of another', () => {
    const pipe = helper('FLUX.1 InstantX');
    const closed = regionalAdapter(pipe, 1), other = regionalAdapter(pipe, 1);
    closeStrip(closed);
    assert.deepEqual(shown(closed), []);
    assert.deepEqual(shown(other), stripes);
});

test('regional adapter: a closed strip shows again once end_at has been 0.7 and goes above it again', () => {
    const node = regionalAdapter(helper('FLUX.1 InstantX'), 1);
    closeStrip(node);
    set(node, 'end_at', 0.7);
    assert.deepEqual(shown(node), []);
    set(node, 'end_at', 0.71);
    assert.deepEqual(shown(node), stripes);
});

test('regional adapter: a closed strip shows again once the preset has changed and changed back', () => {
    const pipe = helper('FLUX.1 InstantX');
    const node = regionalAdapter(pipe, 1);
    closeStrip(node);
    set(pipe, 'preset', 'FLUX.1 XLabs');
    assert.deepEqual(shown(node), []);
    set(pipe, 'preset', 'FLUX.1 InstantX');
    assert.deepEqual(shown(node), stripes);
});

// The canvas draws the strip under the node; Nodes 2.0 is off.
globalThis.LiteGraph = { vueNodesMode: false };

async function drawnNode(type, end_at) {
    const app = makeApp();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'regional.js');
    class NodeType { isPointInside() { return false; } }
    await app.extensions[0].beforeRegisterNodeDef(NodeType, { name: type }, app);
    const node = Object.assign(new NodeType(), makeNode(type, { end_at }), { inputs: [], pos: [100, 50], size: [300, 120], flags: {}, setDirtyCanvas() {} });
    return linked(helper('FLUX.1 InstantX'), node);
}

function drawn(node) {
    const texts = [];
    node.onDrawForeground(new Proxy({}, { get: (_, key) => key === 'fillText' ? text => texts.push(text) : () => {}, set: () => true }));
    return texts;
}

for (const type of ['RegionalAdapter //Inspire', 'RegionalAdapterColorMask //Inspire']) {
    test(`${type}: the canvas draws the strip under the node at end_at above 0.7, and a click on its close icon closes it`, async () => {
        assert.deepEqual(drawn(await drawnNode(type, 0.7)), []);
        const node = await drawnNode(type, 1);
        assert.deepEqual(drawn(node), stripes);
        const icon = [node.size[0] - 15, node.size[1] + 6 + 15];
        assert.equal(node.isPointInside(node.pos[0] + icon[0], node.pos[1] + icon[1]), true);
        assert.equal(node.onMouseDown({}, icon), true);
        assert.deepEqual(drawn(node), []);
    });
}
