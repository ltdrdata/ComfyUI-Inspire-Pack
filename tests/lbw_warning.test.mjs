import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApi, makeApp, makeDocument, makeNode, openPage } from './page.mjs';

globalThis.document = makeDocument();
globalThis.LiteGraph = { NODE_TITLE_HEIGHT: 30 };
let frames = [];
globalThis.requestAnimationFrame = callback => frames.push(callback);

function nextFrame() {
    const due = frames;
    frames = [];
    due.forEach(callback => callback());
}

const WARNING = {
    node_id: '7',
    notes: [{ short: 'used 17 of 20 entries: the LoRA has 16 blocks', why: 'The vector has 20 entries. The node used the first 17 and left out 18 to 20.' },
            { short: 'the LoRA has no block for double=1', why: 'double=1: double stands for the two-stream blocks.\nThe node applied the other items.' }],
    lora: {
        stacks: [{ title: 'Input blocks', role: 'in', model_blocks: 12, blocks: [{ id: 'IN1', entry: 2, weights: 3, value: '0 1 1' }, { id: 'IN2', entry: null, weights: 1, value: '1' }] },
                 { title: 'Middle blocks', role: 'mid', model_blocks: 3, blocks: [] }],
        base: { weights: 132, value: '0.5' },
    },
};

const CANVAS = { left: 40, top: 30, right: 840, bottom: 630 }, LAYER_AWAY_FROM_THE_PAGE_CORNER = { left: 5, top: 7, right: 900, bottom: 700 }, SCALE = 2, OFFSET = [10, 20], ABOVE_THE_TITLE = 14;
const titleCorner = pos => [CANVAS.left + (pos[0] + OFFSET[0]) * SCALE, CANVAS.top + (pos[1] - LiteGraph.NODE_TITLE_HEIGHT + OFFSET[1]) * SCALE];

async function page() {
    const root = { getNodeById: id => ({ 7: loader, 5: group })[id] };
    const inner = { getNodeById: id => ({ 3: nested })[id] };
    const loader = Object.assign(makeNode('LoraLoaderBlockWeight //Inspire', { lora_name: 'sd15/style.safetensors' }), { id: 7, pos: [100, 50], graph: root });
    const group = { id: 5, pos: [0, 0], graph: root, subgraph: inner };
    const nested = { id: 3, pos: [10, 40], graph: inner };
    const app = makeApp(root);
    app.rootGraph = root;
    const canvas = Object.assign(document.createElement('canvas'), { rect: CANVAS });
    document.createElement('div').append(canvas);
    Object.assign(app.canvas, { canvas, graph: root, ds: { scale: SCALE, offset: OFFSET } });
    const api = makeApi();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} }, '/scripts/api.js': { api } }, 'lbw-warning.js');
    app.extensions[0].setup();
    const layer = canvas.parentElement.children.at(-1);
    layer.rect = LAYER_AWAY_FROM_THE_PAGE_CORNER;
    const bubbles = () => layer.children.filter(child => child.className === 'inspire-lbw-bubble');
    return { app, api, inner, bubbles };
}

const find = (root, tagName, text) => [...root.descendants()].find(child => child.tagName === tagName && (text === undefined || child.textContent === text));

test('a warning puts a bubble with a short text and a Details button over the node', async () => {
    const { api, bubbles } = await page();
    api.dispatch('inspire-lbw-warning', WARNING);
    const [bubble] = bubbles();
    assert.equal(bubble.children[0].textContent, 'The block weights do not fit this LoRA');
    assert.ok(find(bubble, 'BUTTON', 'Details'));
    assert.ok(!bubble.textContent.includes('used 17 of 20 entries'));
    const [x, y] = titleCorner([100, 50]);
    assert.deepEqual([bubble.hidden, bubble.style.left, bubble.style.bottom], [false, `${x - LAYER_AWAY_FROM_THE_PAGE_CORNER.left}px`, `${LAYER_AWAY_FROM_THE_PAGE_CORNER.bottom - y + ABOVE_THE_TITLE}px`]);
});

test('Details shows the file, the notes and the blocks of the LoRA', async () => {
    const { api, bubbles } = await page();
    api.dispatch('inspire-lbw-warning', WARNING);
    find(bubbles()[0], 'BUTTON', 'Details').click();
    const dialog = find(document.body, 'DIALOG');
    assert.ok(dialog.open);
    const parts = [...dialog.descendants()];
    const lines = parts.map(part => part.textContent);
    assert.deepEqual(parts.filter(part => /^H\d$/.test(part.tagName)).map(part => part.textContent), [
        'The block weights do not fit this LoRA', 'What does not fit', WARNING.notes[0].short, WARNING.notes[1].short, 'Blocks of this LoRA',
        'Input blocks: 2 of 12 blocks of the model', 'Middle blocks: 0 of 3 blocks of the model', 'Base: the text encoder and the weights outside the blocks']);
    assert.ok(lines.includes('LoRA: sd15/style.safetensors'));
    assert.ok(lines.includes(WARNING.notes[0].why) && lines.includes(WARNING.notes[1].why));
    const rows = parts.filter(part => part.tagName === 'TR').map(row => row.children.map(cell => cell.textContent));
    assert.deepEqual(rows, [['Entry', 'Block', 'Sub-blocks', 'Weight'], ['2', 'IN1', '3', '0 1 1'], ['last entry', 'IN2', '1', '1'],
                            ['Entry', 'Block', 'Sub-blocks', 'Weight'], ['1', 'base', '132', '0.5']]);
    find(dialog, 'BUTTON', 'Close').click();
    assert.ok(!find(document.body, 'DIALOG'));
});

test('a new run takes the bubble away and a cached rerun of the node shows it again', async () => {
    const { api, bubbles } = await page();
    api.dispatch('inspire-lbw-warning', WARNING);
    api.dispatch('execution_start', {});
    assert.equal(bubbles().length, 0);
    api.dispatch('execution_cached', { nodes: ['4', '7'] });
    assert.equal(bubbles().length, 1);
    api.dispatch('inspire-lbw-warning', WARNING);
    assert.equal(bubbles().length, 1);
});

test('a node that runs again forgets its warning, and the close button takes the bubble away', async () => {
    const { api, bubbles } = await page();
    api.dispatch('inspire-lbw-warning', WARNING);
    find(bubbles()[0], 'BUTTON', '').click();
    assert.equal(bubbles().length, 0);
    api.dispatch('execution_start', {});
    api.dispatch('executing', '7');
    api.dispatch('execution_cached', { nodes: ['7'] });
    assert.equal(bubbles().length, 0);
});

test('the bubble of a node in a subgraph shows while its graph is shown', async () => {
    const { app, api, inner, bubbles } = await page();
    api.dispatch('inspire-lbw-warning', { ...WARNING, node_id: '5:3' });
    const [bubble] = bubbles();
    assert.equal(bubble.hidden, true);
    app.canvas.graph = inner;
    nextFrame();
    assert.deepEqual([bubble.hidden, bubble.style.left], [false, `${titleCorner([10, 40])[0] - LAYER_AWAY_FROM_THE_PAGE_CORNER.left}px`]);
    find(bubble, 'BUTTON', 'Details').click();
    const dialog = find(document.body, 'DIALOG');
    assert.ok(![...dialog.descendants()].some(part => part.textContent.startsWith('LoRA:')));
    dialog.close();
});
