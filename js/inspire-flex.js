import { ComfyApp, app } from "../../scripts/app.js";

function add_multiplier(node, name, value) {
	return node.addWidget("number", name, value, null, { min: 0, max: 10, step: 0.1, round: 0.01, precision: 2 });
}

function update_conditionings(node) {
	const multiplier = i => node.widgets.find((w) => w.name == `multiplier${i}`);
	let values = [];
	for(let i = node.inputs.length-1; i >= 0; i--) {
		let input = node.inputs[i];
		if(!input.name.startsWith('conditioning'))
			continue;

		if(input.link == undefined)
			node.removeInput(i);
		else
			values.unshift(multiplier(Number(input.name.substring(12)))?.value ?? 1.0);
	}

	let con_i = 0;
	for(let input of node.inputs) {
		if(input.name.startsWith('conditioning'))
			input.name = `conditioning${++con_i}`;
	}
	node.addInput(`conditioning${con_i+1}`, node.outputs[0].type);

	for(let w of node.widgets.filter((w) => w.name.startsWith('multiplier') && w.name != 'multiplier1'))
		node.removeWidget(w);

	if(values.length > 0)
		multiplier(1).value = values[0];

	for(let i = 1; i < values.length; i++)
		add_multiplier(node, `multiplier${i+1}`, values[i]);
}

export function register_concat_conditionings_with_multiplier_node(nodeType, nodeData, app) {
	if (nodeData.name === 'ConcatConditioningsWithMultiplier //Inspire') {
		const onConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function (info) {
			onConfigure?.apply(this, arguments);

			let saved = info.widgets_values_named ?? Object.fromEntries((info.widgets_values ?? []).map((value, i) => [`multiplier${i+1}`, value]));
			for(let [name, value] of Object.entries(saved)) {
				if(!this.widgets.some((w) => w.name == name))
					add_multiplier(this, name, value);
			}
		};

		nodeType.prototype.onConnectionsChange = async function (type, index, connected, link_info) {
			if(!link_info || link_info.type != 'CONDITIONING')
				return;

			// A load or a paste links the inputs one by one, and a load moves the links to their slots only at its end: wait for it.
			await null;
			update_conditionings(this);
			this.setSize(this.computeSize());
		};
	}
}

function ensure_splitter_outputs(node, output_name, value, type) {
	while(node.outputs.length != (value + 1)) {
		if(node.outputs.length > value + 1) {
			node.removeOutput(node.outputs.length-1);
		}
		else {
			node.addOutput(`output${node.outputs.length+1}`, type);
		}
	}

	// The page draws localized_name before name, and loads a workflow over the outputs of a new node: name every output each time.
	for(let i in node.outputs) {
		let output = node.outputs[i];
		output.name = `${output_name} ${parseInt(i)+1}`;
		delete output.localized_name;
	}

	if(node.outputs[0].label == type || node.outputs[0].label == 'remained')
		delete node.outputs[0].label;


	let last_output = node.outputs[node.outputs.length-1];
	last_output.name = 'remained';
}

export function register_splitter(node, app) {
	if(node.comfyClass === 'ImageBatchSplitter //Inspire' || node.comfyClass === 'LatentBatchSplitter //Inspire') {
		let split_count = node.widgets[0];

		let output_name = 'output';
		let output_type = "*";

		if(node.comfyClass === 'ImageBatchSplitter //Inspire') {
			output_name = 'image';
			output_type = "IMAGE";
		}
		else if(node.comfyClass === 'LatentBatchSplitter //Inspire') {
			output_name = 'latent';
			output_type = "LATENT";
		}

		ensure_splitter_outputs(node, output_name, split_count.value, output_type);

		Object.defineProperty(split_count, "value", {
			set: async function(value) {
				if(value < 0 || value > 50)
					return;

				ensure_splitter_outputs(node, output_name, value, output_type);
			},
			get: function() {
				return node.outputs.length - 1;
			}
		});
	}
}