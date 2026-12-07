import { api } from "../../scripts/api.js";

function nodeOfPromptId(id) {
	let graph = app.graph;
	let node;
	for(const part of String(id).split(':')) {
		node = graph?._nodes_by_id[part];
		graph = node?.subgraph;
	}
	return node;
}

function nodeFeedbackHandler(event) {
	let node = nodeOfPromptId(event.detail.node_id);
	if(node) {
		if(event.detail.type == "text") {
			const w = node.widgets.find((w) => event.detail.widget_name === w.name);
			if(w) {
				w.value = event.detail.data;
			}
		}
	}
}

api.addEventListener("inspire-node-feedback", nodeFeedbackHandler);

function seedLoggerHandler(event) {
	const seeds = nodeOfPromptId(event.detail.node_id)?.widgets.find((w) => w.name == 'seeds');
	if(seeds) {
		const lines = [event.detail.seed, ...(seeds.value ? seeds.value.split('\n') : [])];
		seeds.value = (event.detail.limit > 0 ? lines.slice(0, event.detail.limit) : lines).join('\n');
	}
}

api.addEventListener("inspire-seed-logger", seedLoggerHandler);


function nodeOutputLabelHandler(event) {
	let node = nodeOfPromptId(event.detail.node_id);
	if(node) {
		node.outputs[event.detail.output_idx].label = event.detail.label;
	}
}

api.addEventListener("inspire-node-output-label", nodeOutputLabelHandler);