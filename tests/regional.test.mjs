import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApi, makeApp, makeNode, openPage } from './page.mjs';

const [{ closeStrip, stripWarning }] = await openPage({ '/scripts/app.js': { app: makeApp(), ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'regional.js');

async function applyNode(type, inputs) {
    const app = makeApp();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'regional.js');
    class NodeType {}
    await app.extensions[0].beforeRegisterNodeDef(NodeType, { name: type }, app);
    return Object.assign(new NodeType(), {
        inputs: inputs.map(([name, type]) => ({ name, type, link: null })),
        addInput(name, type) { this.inputs.push({ name, type, link: null }); },
        removeInput(index) { this.inputs.splice(Number(index), 1); },
    });
}

function link(node, index, id) {
    node.inputs[index].link = id;
    node.onConnectionsChange(1, index, id !== null, { id });
}

const slots = node => node.inputs.map(input => [input.name, input.link]);

const adapters = [['model', 'MODEL'], ['positive', 'CONDITIONING'], ['negative', 'CONDITIONING'], ['regional_adapter1', 'REGIONAL_ADAPTER']];

test('apply regional adapters: each linked entry gets a free input after it, and an unlinked one goes away', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', adapters);
    link(node, 0, 10);
    link(node, 3, 11);
    link(node, 4, 12);
    assert.deepEqual(slots(node), [['model', 10], ['positive', null], ['negative', null], ['regional_adapter1', 11], ['regional_adapter2', 12], ['regional_adapter3', null]]);
    assert.equal(node.inputs[5].type, 'REGIONAL_ADAPTER');
    link(node, 3, null);
    assert.deepEqual(slots(node), [['model', 10], ['positive', null], ['negative', null], ['regional_adapter1', 12], ['regional_adapter2', null]]);
});

test('apply regional adapters: unlinking the model or a prompt keeps its input and the entries', async () => {
    const node = await applyNode('ApplyRegionalAdapters //Inspire', adapters);
    [10, 20, 21, 11, 12].forEach((id, index) => link(node, index, id));
    [0, 1, 2].forEach(index => link(node, index, null));
    assert.deepEqual(slots(node), [['model', null], ['positive', null], ['negative', null], ['regional_adapter1', 11], ['regional_adapter2', 12], ['regional_adapter3', null]]);
});

test('ApplyRegionalIPAdapters //Inspire: unlinking ipadapter_pipe keeps its input and the entries', async () => {
    const node = await applyNode('ApplyRegionalIPAdapters //Inspire', [['ipadapter_pipe', 'IPADAPTER_PIPE'], ['regional_ipadapter1', 'REGIONAL_IPADAPTER']]);
    link(node, 0, 10);
    link(node, 1, 11);
    link(node, 2, 12);
    link(node, 0, null);
    assert.deepEqual(slots(node), [['ipadapter_pipe', null], ['regional_ipadapter1', 11], ['regional_ipadapter2', 12], ['regional_ipadapter3', null]]);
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

test('regional adapter: end_at above 0.7 on the pipe of the FLUX.1 InstantX preset shows the warning', () => {
    assert.deepEqual(shown(regionalAdapter(helper('FLUX.1 InstantX'), 1)), stripes);
});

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
