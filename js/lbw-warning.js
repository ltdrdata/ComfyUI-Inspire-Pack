import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";

const warnings = new Map();

let marks = [];
let layer;
const frames = document.createElement("style");
const looks = document.createElement("style");
looks.textContent = `
    .inspire-lbw-layer { position: absolute; inset: 0; overflow: hidden; pointer-events: none; z-index: 10; }
    .inspire-lbw-bubble { position: absolute; display: flex; align-items: center; gap: 8px; padding: 6px 7px 6px 12px; border-radius: 12px;
        background: #f5a623; color: #000; font: 600 13px sans-serif; white-space: nowrap; pointer-events: auto; }
    .inspire-lbw-bubble[hidden] { display: none; }
    .inspire-lbw-bubble::after { content: ""; position: absolute; left: 18px; top: 100%; border: 10px solid transparent; border-bottom-width: 0; border-top-color: #f5a623; }
    .inspire-lbw-details { border: 0; border-radius: 8px; padding: 2px 8px; background: #0002; color: #000; font: inherit; cursor: pointer; }
    .inspire-lbw-close { width: 18px; height: 18px; border: 0; border-radius: 50%; padding: 0; cursor: pointer; background: #0002 center / 10px no-repeat
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 10 10'%3E%3Cpath d='M1.5 1.5l7 7m0-7l-7 7' stroke='%23000' stroke-width='1.6' stroke-linecap='round'/%3E%3C/svg%3E"); }
    .inspire-lbw-details:hover, .inspire-lbw-close:hover { background-color: #0005; }
    .inspire-lbw-dialog { max-width: min(900px, 90vw); max-height: 85vh; overflow: auto; padding: 0 20px 16px; border: 1px solid var(--border-color); border-radius: 8px;
        background: var(--comfy-menu-bg); color: var(--fg-color); font: 13px sans-serif; }
    .inspire-lbw-dialog::backdrop { background: #0008; }
    .inspire-lbw-dialog header { position: sticky; top: 0; display: flex; justify-content: space-between; align-items: center; gap: 24px; padding: 14px 0 8px;
        background: var(--comfy-menu-bg); }
    .inspire-lbw-dialog h2 { margin: 0; font-size: 16px; }
    .inspire-lbw-stacks { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 0 28px; }
    .inspire-lbw-dialog h3 { margin: 18px 0 6px; font-size: 14px; }
    .inspire-lbw-dialog h4 { margin: 12px 0 4px; font-size: 13px; }
    .inspire-lbw-dialog p { margin: 0 0 8px; white-space: pre-line; }
    .inspire-lbw-dialog table { border-collapse: collapse; margin-bottom: 8px; }
    .inspire-lbw-dialog th, .inspire-lbw-dialog td { border: 1px solid var(--border-color); padding: 2px 10px; text-align: left; }
    .inspire-lbw-dialog th { background: var(--comfy-input-bg); }
    .inspire-lbw-dialog button { padding: 4px 16px; border: 1px solid var(--border-color); border-radius: 4px;
        background: var(--comfy-input-bg); color: var(--fg-color); cursor: pointer; }`;
document.head.append(looks, frames);

function element(tag, text) {
    const made = document.createElement(tag);
    if (text !== undefined) made.textContent = text;
    return made;
}

function nodeOf(executionId) {
    let graph = app.rootGraph ?? app.graph;
    let node;
    for (const id of String(executionId).split(":")) {
        node = graph?.getNodeById(id);
        graph = node?.subgraph;
    }
    return node;
}

function draw() {
    const area = layer.getBoundingClientRect();
    const canvas = app.canvas.canvas.getBoundingClientRect();
    const { scale, offset } = app.canvas.ds;
    const framed = [];
    for (const { node, bubble } of marks) {
        bubble.hidden = node.graph !== app.canvas.graph;
        if (bubble.hidden) continue;
        bubble.style.left = `${canvas.left - area.left + (node.pos[0] + offset[0]) * scale}px`;
        bubble.style.bottom = `${area.bottom - canvas.top - (node.pos[1] - LiteGraph.NODE_TITLE_HEIGHT + offset[1]) * scale + 14}px`;
        framed.push(`[data-node-id="${node.id}"] { outline: 3px solid #f5a623; outline-offset: 3px; }`);
    }
    if (frames.textContent !== framed.join("")) frames.textContent = framed.join("");
}

let following = false;
function follow() {
    draw();
    following = marks.length > 0;
    if (following) requestAnimationFrame(follow);
}

function unmark(gone) {
    for (const { bubble } of gone) bubble.remove();
    marks = marks.filter(kept => !gone.includes(kept));
    draw();
}

function table(rows) {
    const made = element("table");
    for (const [cell, values] of [["th", ["Entry", "Block", "Sub-blocks", "Weight"]], ...rows.map(values => ["td", values])]) {
        const row = element("tr");
        row.append(...values.map(value => element(cell, value)));
        made.append(row);
    }
    return made;
}

function showDetails({ notes, lora, loraName }) {
    const dialog = element("dialog");
    dialog.className = "inspire-lbw-dialog";
    // Close comes first: a dialog scrolls to the control it gives the focus to
    const header = element("header");
    const close = element("button", "Close");
    close.addEventListener("click", () => dialog.close());
    header.append(element("h2", "The block weights do not fit this LoRA"), close);
    dialog.append(header);
    if (loraName !== undefined) dialog.append(element("p", `LoRA: ${loraName}`));
    dialog.append(element("h3", "What does not fit"));
    for (const { short, why } of notes) dialog.append(element("h4", short), element("p", why));
    dialog.append(element("h3", "Blocks of this LoRA"));
    const stacks = element("div");
    stacks.className = "inspire-lbw-stacks";
    for (const stack of lora.stacks) {
        const part = element("div");
        part.append(element("h4", `${stack.title}: ${stack.blocks.length} of ${stack.model_blocks} blocks of the model`));
        if (stack.blocks.length) part.append(table(stack.blocks.map(block => [block.entry ?? "last entry", block.id, block.weights, block.value])));
        stacks.append(part);
    }
    dialog.append(stacks, element("h4", "Base: the text encoder and the weights outside the blocks"), table([[1, "base", lora.base.weights, lora.base.value]]));
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog);
    dialog.showModal();
}

function mark(id) {
    const node = nodeOf(id);
    const warning = warnings.get(String(id));
    if (!node || !warning) return;
    unmark(marks.filter(other => other.node === node));
    const bubble = element("div");
    bubble.className = "inspire-lbw-bubble";
    const details = element("button", "Details");
    details.className = "inspire-lbw-details";
    details.addEventListener("click", () => showDetails(warning));
    const close = element("button");
    close.className = "inspire-lbw-close";
    close.title = close.ariaLabel = "Remove this mark";
    const made = { node, bubble };
    close.addEventListener("click", () => unmark([made]));
    bubble.append(element("span", "The block weights do not fit this LoRA"), details, close);
    layer.append(bubble);
    marks.push(made);
    if (!following) follow();
}

app.registerExtension({
    name: "Comfy.Inspire.LBWWarning",
    setup() {
        layer = element("div");
        layer.className = "inspire-lbw-layer";
        app.canvas.canvas.parentElement.append(layer);
    }
});

api.addEventListener("inspire-lbw-warning", ({ detail }) => {
    const loraName = nodeOf(detail.node_id)?.widgets?.find(w => w.name === "lora_name")?.value;
    warnings.set(String(detail.node_id), { ...detail, loraName });
    mark(detail.node_id);
});
api.addEventListener("execution_start", () => unmark(marks));
api.addEventListener("executing", ({ detail }) => warnings.delete(String(detail)));
api.addEventListener("execution_cached", ({ detail }) => detail.nodes.forEach(id => mark(id)));
