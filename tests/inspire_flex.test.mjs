import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApi, makeApp, makeNode, openPage } from './page.mjs';

async function extension() {
    const app = makeApp();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api: makeApi() } }, 'inspire-pack.js');
    return { app, extension: app.extensions[0] };
}

function withOutputs(node, outputs) {
    node.outputs = outputs;
    node.addOutput = (name, type) => node.outputs.push({ name, type });
    node.removeOutput = index => node.outputs.splice(index, 1);
    return node;
}

async function splitter(type, outputType, count) {
    const { app, extension: inspire } = await extension();
    const node = withOutputs(makeNode(type, { split_count: count }), [{ name: outputType.toLowerCase(), type: outputType, label: outputType }]);
    inspire.nodeCreated(node, app);
    return node;
}

const outputs = node => node.outputs.map(output => [output.name, output.type]);
// The text the canvas draws for a slot: `renderingLabel` of the frontend.
const drawn = node => node.outputs.map(output => output.label || output.localized_name || output.name);

test('image batch splitter: one output for each picture of split_count and one for the rest', async () => {
    const node = await splitter('ImageBatchSplitter //Inspire', 'IMAGE', 3);
    assert.deepEqual(outputs(node), [['image 1', 'IMAGE'], ['image 2', 'IMAGE'], ['image 3', 'IMAGE'], ['remained', 'IMAGE']]);
    assert.equal(node.outputs[0].label, undefined);
    node.widgets[0].value = 1;
    assert.deepEqual(outputs(node), [['image 1', 'IMAGE'], ['remained', 'IMAGE']]);
    assert.equal(node.widgets[0].value, 1);
    node.widgets[0].value = 51;
    node.widgets[0].value = -1;
    assert.equal(node.widgets[0].value, 1);
});

test('batch splitters: the canvas draws the name of every output, the first one too', async () => {
    for (const [type, outputType, name] of [['ImageBatchSplitter //Inspire', 'IMAGE', 'image'], ['LatentBatchSplitter //Inspire', 'LATENT', 'latent']]) {
        const { app, extension: inspire } = await extension();
        const node = withOutputs(makeNode(type, { split_count: 2 }), [{ name: outputType, type: outputType, localized_name: outputType }]);
        inspire.nodeCreated(node, app);
        assert.deepEqual(drawn(node), [`${name} 1`, `${name} 2`, 'remained']);
        node.widgets[0].value = 0;
        assert.deepEqual(drawn(node), ['remained']);
    }
});

test('batch splitters: a workflow saved with another split_count than a new node has loads with the names of its outputs', async () => {
    const { app, extension: inspire } = await extension();
    const node = withOutputs(makeNode('ImageBatchSplitter //Inspire', { split_count: 4 }), [{ name: 'IMAGE', type: 'IMAGE', localized_name: 'IMAGE' }]);
    inspire.nodeCreated(node, app);
    // The frontend loads the saved outputs over those of the new node, which keep their name and localized_name, then sets the widget.
    const saved = [...Array(6).keys()].map(i => ({ name: `image ${i + 1}`, type: 'IMAGE' })).concat({ name: 'remained', type: 'IMAGE' });
    node.outputs = saved.map((output, i) => node.outputs[i] ? { ...output, name: node.outputs[i].name, localized_name: node.outputs[i].localized_name } : output);
    node.widgets[0].value = 6;
    assert.deepEqual(drawn(node), ['image 1', 'image 2', 'image 3', 'image 4', 'image 5', 'image 6', 'remained']);
});

test('latent batch splitter: its outputs are latents', async () => {
    const node = await splitter('LatentBatchSplitter //Inspire', 'LATENT', 2);
    assert.deepEqual(outputs(node), [['latent 1', 'LATENT'], ['latent 2', 'LATENT'], ['remained', 'LATENT']]);
    node.widgets[0].value = 0;
    assert.deepEqual(outputs(node), [['remained', 'LATENT']]);
});

const CONCAT = 'ConcatConditioningsWithMultiplier //Inspire';

async function concat() {
    const { app, extension: inspire } = await extension();
    class NodeType {}
    await inspire.beforeRegisterNodeDef(NodeType, { name: CONCAT }, app);
    const node = Object.assign(new NodeType(), makeNode(CONCAT), {
        inputs: [{ name: 'conditioning1', type: 'CONDITIONING', link: null }, { name: 'multiplier1', type: 'FLOAT', link: null, widget: { name: 'multiplier1' } }],
        outputs: [{ name: 'CONDITIONING', type: 'CONDITIONING', links: [] }],
        addInput(name, type) { this.inputs.push({ name, type, link: null }); },
        removeInput(index) { this.inputs.splice(Number(index), 1); },
        removeWidget(widget) { this.widgets.splice(this.widgets.indexOf(widget), 1); },
        computeSize() { return [1, 1]; },
        setSize() {},
    });
    return node;
}

function link(node, name, id) {
    const index = node.inputs.findIndex(input => input.name === name);
    node.inputs[index].link = id;
    return node.onConnectionsChange(1, index, id !== null, { type: 'CONDITIONING' });
}

const shape = node => ({
    inputs: node.inputs.map(input => [input.name, input.link]),
    multipliers: node.widgets.map(widget => [widget.name, widget.value]),
});

test('concat conditionings: each linked conditioning gets a multiplier and a free input follows', async () => {
    const node = await concat();
    await link(node, 'conditioning1', 11);
    assert.deepEqual(shape(node), { inputs: [['conditioning1', 11], ['multiplier1', null], ['conditioning2', null]], multipliers: [['multiplier1', 1]] });
    await link(node, 'conditioning2', 12);
    assert.deepEqual(shape(node), {
        inputs: [['conditioning1', 11], ['multiplier1', null], ['conditioning2', 12], ['conditioning3', null]],
        multipliers: [['multiplier1', 1], ['multiplier2', 1]],
    });
    await link(node, 'conditioning3', 13);
    assert.deepEqual(shape(node).multipliers, [['multiplier1', 1], ['multiplier2', 1], ['multiplier3', 1]]);
});

test('concat conditionings: a removed link closes the gap and the next conditioning keeps its multiplier', async () => {
    const node = await concat();
    await link(node, 'conditioning1', 11);
    await link(node, 'conditioning2', 12);
    await link(node, 'conditioning3', 13);
    node.widgets[1].value = 0.5;
    node.widgets[2].value = 2;
    await link(node, 'conditioning1', null);
    assert.deepEqual(shape(node).inputs.filter(([name]) => name.startsWith('conditioning')), [['conditioning1', 12], ['conditioning2', 13], ['conditioning3', null]]);
    assert.ok(node.inputs.some(input => input.widget?.name === 'multiplier1'));
    assert.deepEqual(shape(node).multipliers, [['multiplier1', 0.5], ['multiplier2', 2]]);
});

test('concat conditionings: a link of another type changes nothing', async () => {
    const node = await concat();
    node.inputs[0].link = 11;
    await node.onConnectionsChange(1, 0, true, { type: 'MODEL' });
    assert.deepEqual(shape(node), { inputs: [['conditioning1', 11], ['multiplier1', null]], multipliers: [['multiplier1', 1]] });
});

test('concat conditionings: links that a load or a paste makes in one go all stay, each with its multiplier', async () => {
    const node = await concat();
    node.inputs.push(...['conditioning2', 'conditioning3', 'conditioning4'].map(name => ({ name, type: 'CONDITIONING', link: null })));
    await Promise.all([link(node, 'conditioning1', 11), link(node, 'conditioning2', 12), link(node, 'conditioning3', 13)]);
    assert.deepEqual(shape(node), {
        inputs: [['conditioning1', 11], ['multiplier1', null], ['conditioning2', 12], ['conditioning3', 13], ['conditioning4', null]],
        multipliers: [['multiplier1', 1], ['multiplier2', 1], ['multiplier3', 1]],
    });
});

test('concat conditionings: a workflow of an earlier frontend gets back a multiplier for each saved value', async () => {
    const node = await concat();
    node.onConfigure({ widgets_values: [1, 0.5, 2] });
    assert.deepEqual(shape(node).multipliers, [['multiplier1', 1], ['multiplier2', 0.5], ['multiplier3', 2]]);
});

test('concat conditionings: a saved multiplier comes back under its name, and a linked conditioning without one gets it', async () => {
    const node = await concat();
    node.onConfigure({ widgets_values: [1, 0.9], widgets_values_named: { multiplier1: 1, multiplier3: 0.9 } });
    assert.deepEqual(shape(node).multipliers, [['multiplier1', 1], ['multiplier3', 0.9]]);
    node.inputs.push(...['conditioning2', 'conditioning3', 'conditioning4'].map(name => ({ name, type: 'CONDITIONING', link: null })));
    await Promise.all([link(node, 'conditioning1', 11), link(node, 'conditioning2', 12), link(node, 'conditioning3', 13)]);
    assert.deepEqual(shape(node).multipliers, [['multiplier1', 1], ['multiplier2', 1], ['multiplier3', 0.9]]);
});
