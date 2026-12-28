import { ComfyApp, app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// The nodes that make a REGIONAL_ADAPTER entry from a pipe; the strip under them warns of settings that spoil the picture.
const adapterNodes = ['RegionalAdapter //Inspire', 'RegionalAdapterColorMask //Inspire'];

// Settings of Regional Adapter that spoil the picture with the pipe of one preset, and the warning drawn under the node.
const adapterWarnings = [
	{
		helper: 'IPAdapterModelHelper //Inspire', preset: 'FLUX.1 InstantX', widget: 'end_at', above: 0.7,
		lines: ['⚠ FLUX.1 InstantX: end_at above 0.7', 'lays vertical stripes over the picture.', 'Use 0.7.'],
	},
];

// A widget whose input is linked gets its value at run time, which the page does not guess.
function widgetValue(node, name) {
	if (node.inputs.some(input => input.widget?.name === name && input.link != null))
		return undefined;
	return node.widgets.find(w => w.name === name).value;
}

// The adapter nodes, IPAdapter Pipe Options and a reroute take the pipe at their first input.
function adapterWarning(node) {
	let source = node.getInputNode(0);
	while (source?.type === 'IPAdapterPipeOptions //Inspire' || source?.type === 'Reroute')
		source = source.getInputNode(0);
	return adapterWarnings.find(rule => source?.type === rule.helper && widgetValue(source, 'preset') === rule.preset && widgetValue(node, rule.widget) > rule.above)?.lines;
}

// The nodes whose strip was closed by its close icon, in the page's memory only.
const closedStrips = new WeakSet();

// The warning of the strip under the node. A closed strip stays closed until its warning goes away.
export function stripWarning(node) {
	const lines = adapterWarning(node);
	if (!lines)
		closedStrips.delete(node);
	return closedStrips.has(node) ? undefined : lines;
}

export function closeStrip(node) {
	closedStrips.add(node);
}

const stripTop = node => node.size[1] + 6;

// The close icon at the right end of the strip's first line, where the canvas draws the strip (Nodes 2.0 draws none);
// x and y are in the node's coordinates.
function onCloseIcon(node, x, y) {
	const top = stripTop(node);
	return x >= node.size[0] - 26 && x < node.size[0] - 4 && y >= top + 4 && y < top + 26
		&& !LiteGraph.vueNodesMode && !node.flags.collapsed && !!stripWarning(node);
}

app.registerExtension({
	name: "Comfy.Inspire.Regional",
	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (adapterNodes.includes(nodeData.name)) {
			const onDrawForeground = nodeType.prototype.onDrawForeground;
			nodeType.prototype.onDrawForeground = function (ctx) {
				const r = onDrawForeground?.apply?.(this, arguments);
				const lines = stripWarning(this);
				if (!lines || this.flags.collapsed)
					return r;

				const top = stripTop(this);
				ctx.save();
				ctx.fillStyle = "rgb(245, 200, 60)";
				ctx.beginPath();
				ctx.roundRect(0, top, this.size[0], lines.length * 18 + 14, 8);
				ctx.fill();
				ctx.fillStyle = "rgb(30, 26, 10)";
				ctx.textBaseline = "top";
				lines.forEach((line, i) => {
					ctx.font = i ? "14px sans-serif" : "bold 14px sans-serif";
					ctx.fillText(line, 12, top + 8 + i * 18);
				});
				const x = this.size[0] - 15, y = top + 15;
				ctx.strokeStyle = "rgb(30, 26, 10)";
				ctx.lineWidth = 2;
				ctx.beginPath();
				ctx.moveTo(x - 5, y - 5);
				ctx.lineTo(x + 5, y + 5);
				ctx.moveTo(x + 5, y - 5);
				ctx.lineTo(x - 5, y + 5);
				ctx.stroke();
				ctx.restore();
				return r;
			};

			// The strip lies under the node's box: the close icon is made part of the node for the pointer, and its click
			// closes the strip and goes no further, so the node is neither selected nor dragged.
			const isPointInside = nodeType.prototype.isPointInside;
			nodeType.prototype.isPointInside = function (x, y) {
				return isPointInside.call(this, x, y) || onCloseIcon(this, x - this.pos[0], y - this.pos[1]);
			};

			const onMouseDown = nodeType.prototype.onMouseDown;
			nodeType.prototype.onMouseDown = function (e, pos) {
				if (!onCloseIcon(this, pos[0], pos[1]))
					return onMouseDown?.apply(this, arguments);
				closeStrip(this);
				this.setDirtyCanvas(true, true);
				return true;
			};
		}

		if (nodeData.name === 'ApplyRegionalIPAdapters //Inspire' || nodeData.name === 'ApplyRegionalAdapters //Inspire') {
			var input_name = "input";
			var base_slot = 0;

			switch(nodeData.name) {
			case 'ApplyRegionalIPAdapters //Inspire':
				input_name = "regional_ipadapter";
				base_slot = 1;
				break;
			case 'ApplyRegionalAdapters //Inspire':
				input_name = "regional_adapter";
				base_slot = 4;
				break;
			}

			if (nodeData.name === 'ApplyRegionalAdapters //Inspire') {
				// The page puts the socket of `adapter_scope` after `regional_adapter1`, and a load puts the other entries after that socket.
				const onNodeCreated = nodeType.prototype.onNodeCreated;
				nodeType.prototype.onNodeCreated = function () {
					onNodeCreated?.apply(this, arguments);
					this.inputs.splice(base_slot - 1, 0, this.inputs.pop());
				};
			}

			function numberEntriesAndKeepOneFree(node) {
				let slot_i = 1;
				for (let i = base_slot; i < node.inputs.length; i++) {
					let input_i = node.inputs[i];
					input_i.name = `${input_name}${slot_i}`
					slot_i++;
				}

				let last_slot = node.inputs[node.inputs.length - 1];
				if (last_slot.link != undefined) {
					node.addInput(`${input_name}${slot_i}`, node.inputs[base_slot].type);
				}
			}

			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if(!link_info || type == 2)
					return;

				if (connected) {
					numberEntriesAndKeepOneFree(this);
					return;
				}

				// Frontends up to 1.52 report the old link gone before they make the new one when a link is dropped on a linked entry, so the entries are read after the drop.
				// The page takes no undo step between the two emits, so one Ctrl+Z brings back the link and its entry.
				app.canvas.emitBeforeChange();
				queueMicrotask(() => {
					for (let i = this.inputs.length - 2; i >= base_slot; i--) {
						if (this.inputs[i].link == undefined)
							this.removeInput(i);
					}
					numberEntriesAndKeepOneFree(this);
					app.canvas.emitAfterChange();
				});
			}
		}
	}});