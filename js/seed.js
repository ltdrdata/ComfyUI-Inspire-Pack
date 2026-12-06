import { api } from "../../scripts/api.js";

// Frontend 1.59 promotes a widget of a node inside a subgraph by linking it to an input of the subgraph: the subgraph node
// shows that input as a widget of its own, and the prompt takes the value from there. That widget can be promoted in turn.
export function promotedWidgets(scope, node, widget) {
	const promoted = [];
	for(; scope; scope = scope.parent) {
		const graph = scope.host.subgraph;
		const input = graph.getLink(node.getSlotFromWidget(widget)?.link)?.resolve(graph).subgraphInput;
		widget = input && scope.host.widgets?.find((w) => w.name == input.name);
		if(!widget)
			break;

		node = scope.host;
		promoted.push({ id: scope.id, node, widget });
	}
	return promoted;
}

let seeds_from_global_seed = [];

export function forgetSeedsOfGlobalSeed() {
	seeds_from_global_seed = [];
}

function updateSeeds(graph, prefix, event, scope) {
	for(const [key, node] of Object.entries(graph._nodes_by_id)) {
		const id = prefix + key;

		if(node.type == 'GlobalSeed //Inspire') {
			if(node.widgets) {
				const w = node.widgets.find((w) => w.name == 'value');
				const last_w = node.widgets.find((w) => w.name == 'last_seed');
				last_w.value = w.value;
				if(event.detail.value != null)
					w.value = event.detail.value;
			}
		}
		else
			if(node.widgets) {
				const w = node.widgets.find((w) => (w.name == 'seed' || w.name == 'noise_seed') && w.type == 'number');
				const seed = event.detail.seed_map[id];
				if(w && seed != undefined) {
					for(const widget of [w, ...promotedWidgets(scope, node, w).map((promoted) => promoted.widget)]) {
						widget.value = seed;
						seeds_from_global_seed.push([widget, seed]);
					}
				}
			}

		if(node.subgraph)
			updateSeeds(node.subgraph, id + ':', event, { host: node, id, parent: scope });
	}
}

function globalSeedHandler(event) {
	forgetSeedsOfGlobalSeed();
	updateSeeds(app.graph, '', event);
}

api.addEventListener("inspire-global-seed", globalSeedHandler);

// When the prompts are queued, the page applies the control_after_generate of each node to its seed widget.
api.addEventListener("promptQueued", () => {
	for(const [widget, seed] of seeds_from_global_seed)
		widget.value = seed;
	forgetSeedsOfGlobalSeed();
	app.canvas.setDirty(true);
});