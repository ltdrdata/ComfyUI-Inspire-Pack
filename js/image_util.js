import { ComfyApp, app } from "../../scripts/app.js";

function load_image(str) {
	let base64String = canvas.toDataURL('image/png');
	let img = new Image();
	img.src = base64String;
}

// A 2D canvas keeps each color multiplied by its alpha, which loses the color of a transparent pixel. WebGL keeps the color.
function copy_with_colors_of_transparent_pixels(image) {
	const canvas = document.createElement('canvas');
	canvas.width = image.naturalWidth;
	canvas.height = image.naturalHeight;
	const gl = canvas.getContext('webgl', { premultipliedAlpha: false });
	if(!gl)
		return;
	const program = gl.createProgram();
	const shaders = [
		[gl.VERTEX_SHADER, 'attribute vec2 p; varying vec2 t; void main() { t = vec2(p.x, -p.y) * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }'],
		[gl.FRAGMENT_SHADER, 'precision highp float; varying vec2 t; uniform sampler2D s; void main() { gl_FragColor = texture2D(s, t); }'],
	];
	for(const [type, source] of shaders) {
		const shader = gl.createShader(type);
		gl.shaderSource(shader, source);
		gl.compileShader(shader);
		gl.attachShader(program, shader);
	}
	gl.bindAttribLocation(program, 0, 'p');
	gl.linkProgram(program);
	gl.useProgram(program);
	gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
	gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
	gl.enableVertexAttribArray(0);
	gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
	gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
	for(const name of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
		gl.texParameteri(gl.TEXTURE_2D, name, gl.NEAREST);
	for(const name of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
		gl.texParameteri(gl.TEXTURE_2D, name, gl.CLAMP_TO_EDGE);
	gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
	gl.drawArrays(gl.TRIANGLES, 0, 3);
	// A picture over the size limit of the GPU is not drawn.
	const drawn = gl.getError() == gl.NO_ERROR && gl.drawingBufferWidth == image.naturalWidth && gl.drawingBufferHeight == image.naturalHeight;
	const copy = drawn ? canvas.toDataURL('image/png') : undefined;
	// The browser drops the oldest WebGL context of the page when too many are open.
	gl.getExtension('WEBGL_lose_context')?.loseContext();
	return copy;
}

app.registerExtension({
	name: "Comfy.Inspire.img",

	nodeCreated(node, app) {
		if(node.comfyClass == "LoadImage //Inspire") {
			let w = node.widgets.find(obj => obj.name === 'image_data');
			let keep_stored = false;

			// An older frontend (1.17.4) loads the file of a pick or an upload without clearing the picture first.
			let image = node.widgets.find(obj => obj.name === 'image');
			let pick = image.callback;
			image.callback = function() {
				keep_stored = false;
				return pick?.apply(this, arguments);
			};

			Object.defineProperty(w, 'value', {
				set(v) {
					if(v != '[IMAGE DATA]') {
						w._value = v;
						keep_stored = !!v;
					}
				},
				get() {
					const stackTrace = new Error().stack;
					if(!stackTrace.includes('draw') && !stackTrace.includes('graphToPrompt') && stackTrace.includes('app.js')) {
						return "[IMAGE DATA]";
					}
					else {
						return w._value;
					}
				}
			});

			let set_img_act = (v) => {
				node._img = v;
				var base64Image = copy_with_colors_of_transparent_pixels(v[0]);
				if(!base64Image) {
					var canvas = document.createElement('canvas');
					canvas.width = v[0].naturalWidth;
					canvas.height = v[0].naturalHeight;

					var context = canvas.getContext('2d');
					context.drawImage(v[0], 0, 0);

					base64Image = canvas.toDataURL('image/png');
				}
				w._value = base64Image;
			};

			Object.defineProperty(node, 'imgs', {
				set(v) {
					// The frontend clears the picture before it loads the file of a pick, an upload, a drop, a paste or a MaskEditor save.
					if (!v) {
						keep_stored = false;
						node._img = undefined;
						return;
					}
					if (keep_stored)
						return;
					if (!v[0].complete) {
						let orig_onload = v[0].onload;
						v[0].onload = function(v2) {
							if(orig_onload)
								orig_onload();
							set_img_act(v);
						};
					}
					else {
						set_img_act(v);
					}
				},
				get() {
					if(this._img == undefined && w.value != '') {
						this._img = [new Image()];
						if(w.value && w.value != '[IMAGE DATA]')
							this._img[0].src = w.value;
					}

					return this._img;
				}
			});
		}
    }
})