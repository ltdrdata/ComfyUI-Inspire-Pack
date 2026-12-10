import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApp, makeNode, openPage } from './page.mjs';

globalThis.Image = class { complete = true; src = ''; width = 8; height = 8; naturalWidth = 8; naturalHeight = 8; };

const INVALID_VALUE = 0x501;
const DRAWS = { error: 0 }, REFUSES_THE_PICTURE = { error: INVALID_VALUE }, SHRINKS_THE_CANVAS = { error: 0, bufferSize: 4 };
const NO_WEBGL = null;
let webgl = DRAWS;
globalThis.document = {
    createElement() {
        let drawn, context;
        const canvas = {
            getContext(kind) {
                if (kind === 'webgl' && webgl === NO_WEBGL)
                    return null;
                context = kind;
                return kind === 'webgl' ? gl(webgl) : { drawImage(image) { drawn = image; } };
            },
            toDataURL: () => `data:image/png;base64,${context}:${drawn.src}:${canvas.width}x${canvas.height}`,
        };
        const gl = ({ error, bufferSize }) => new Proxy({
            NO_ERROR: 0, drawingBufferWidth: bufferSize ?? canvas.width, drawingBufferHeight: bufferSize ?? canvas.height, getError: () => error,
            texImage2D: (...args) => { drawn = args.at(-1); },
        }, { get: (target, name) => target[name] ?? (() => {}) });
        return canvas;
    },
};

const STORED = 'data:image/png;base64,stored';
const file = name => Object.assign(new Image(), { src: `/api/view?filename=${name}&type=input` });
const copied = (name, context = 'webgl', size = '8x8') => `data:image/png;base64,${context}:/api/view?filename=${name}&type=input:${size}`;
const widget = (node, name) => node.widgets.find(w => w.name === name);

async function loadImageNode(stored) {
    const app = makeApp();
    await openPage({ '/scripts/app.js': { app, ComfyApp: {} } }, 'image_util.js');
    const node = makeNode('LoadImage //Inspire');
    app.extensions[0].nodeCreated(node, app);
    if (stored)
        widget(node, 'image_data').value = stored;
    return node;
}

test('a new node takes the last picture that the page shows of its file', async () => {
    const node = await loadImageNode();
    node.imgs = [file('first.png&drawn')];
    node.imgs = [file('first.png')];
    assert.equal(widget(node, 'image_data').value, copied('first.png'));
});

test('a loaded workflow keeps its picture when the page shows the file named in image', async () => {
    const node = await loadImageNode(STORED);
    node.imgs = [file('shared.png')];
    node.imgs = [file('shared.png')];
    assert.equal(widget(node, 'image_data').value, STORED);
    assert.equal(node.imgs[0].src, STORED);
});

test('a file that the user picks or uploads replaces the picture', async () => {
    const node = await loadImageNode(STORED);
    node.imgs = undefined;
    node.imgs = [file('pick.png')];
    assert.equal(widget(node, 'image_data').value, copied('pick.png'));
    assert.equal(node.imgs[0].src, '/api/view?filename=pick.png&type=input');
});

test('a file picked on a frontend that only calls the callback of image replaces the picture', async () => {
    const node = await loadImageNode(STORED);
    widget(node, 'image').callback('pick.png');
    node.imgs = [file('pick.png')];
    assert.equal(widget(node, 'image_data').value, copied('pick.png'));
});

test('a pick that loads no file, such as #DATA, keeps the picture', async () => {
    const node = await loadImageNode(STORED);
    node.imgs = undefined;
    assert.equal(widget(node, 'image_data').value, STORED);
    assert.equal(node.imgs[0].src, STORED);
});

test('a MaskEditor save replaces the picture with the file it saved', async () => {
    const node = await loadImageNode(STORED);
    node.imgs = [Object.assign(new Image(), { src: 'data:image/png;base64,edited' })];
    node.imgs = undefined;
    node.imgs = [file('clipspace-painted-masked-1.png')];
    assert.equal(widget(node, 'image_data').value, copied('clipspace-painted-masked-1.png'));
});

test('a Clipspace paste keeps the picture it copies, not the file of its name', async () => {
    const node = await loadImageNode();
    node.imgs = undefined;
    widget(node, 'image_data').value = STORED;
    node.imgs = [file('shared.png')];
    assert.equal(widget(node, 'image_data').value, STORED);
});

for (const [reason, page] of [['has no WebGL', NO_WEBGL], ['has a GPU that refuses the picture', REFUSES_THE_PICTURE], ['makes the canvas smaller than the picture', SHRINKS_THE_CANVAS]])
    test(`a page that ${reason} takes the copy of a 2D canvas`, async t => {
        webgl = page;
        t.after(() => { webgl = DRAWS; });
        const node = await loadImageNode();
        node.imgs = [file('pick.png')];
        assert.equal(widget(node, 'image_data').value, copied('pick.png', '2d'));
    });

for (const [renderer, page] of [['WebGL', DRAWS], ['a 2D canvas', NO_WEBGL]])
    test(`the copy made with ${renderer} has the size of the picture, not the size the page shows it at`, async t => {
        webgl = page;
        t.after(() => { webgl = DRAWS; });
        const node = await loadImageNode();
        node.imgs = [Object.assign(file('pick.png'), { width: 254, height: 196, naturalWidth: 96, naturalHeight: 64 })];
        assert.equal(widget(node, 'image_data').value, copied('pick.png', page === NO_WEBGL ? '2d' : 'webgl', '96x64'));
    });
