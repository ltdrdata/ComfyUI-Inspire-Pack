import assert from 'node:assert/strict';
import test from 'node:test';

import { makeApi, makeApp, makeNode, openPage } from './page.mjs';

async function page() {
    const asked = [];
    const api = makeApi({ fetchApi: async (url) => (asked.push(url), { text: async () => 'unit list' }) });
    const [backend] = await openPage({ '/scripts/app.js': { app: makeApp(), ComfyApp: {} }, '/scripts/api.js': { api } }, 'inspire-backend.js');
    return { asked, backend };
}

const widget = (node, name) => node.widgets.find(w => w.name === name);

test('Remove Key asks the server for the key the box holds', async () => {
    const { asked, backend } = await page();
    const node = makeNode('ShowCachedInfo //Inspire');
    backend.register_cache_info(node, makeApp());
    widget(node, 'key').value = 'a&b c+d';
    await widget(node, 'Remove Key').callback();
    assert.deepEqual(asked, ['/inspire/cache/list', '/inspire/cache/remove?key=a%26b%20c%2Bd', '/inspire/cache/list']);
    assert.equal(widget(node, 'key').value, '');
});
