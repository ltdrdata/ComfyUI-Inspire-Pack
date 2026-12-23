# Tests of the Inspire Pack

Run both groups below before a pull request. They need no browser, no running server and no model.
The Chrome suites at the end need an isolated server and run only when named.

## Python tests

The tests import the code of the pack into a real ComfyUI and run it on the CPU. Use the Python environment of that
ComfyUI, with the requirements of the pack and pytest (`python -m pip install -r tests/requirements.txt`).
Run them from the `tests/` folder:

```bash
cd tests
INSPIRE_COMFY_ROOT=/path/to/ComfyUI python -m pytest -q
```

`INSPIRE_COMFY_ROOT` is the ComfyUI folder that holds `nodes.py` and `comfy/`. Without it the run stops with that message.
Set `INSPIRE_IMPACT_ROOT` to an Impact Pack checkout to also run `test_populate.py`, which needs the wildcard code of the
Impact Pack, and the cases of `test_segs_preprocessors.py` that run a detector with its SEGS code and hooks; without it those cases
are skipped and say why.

Only `server.PromptServer.instance` is replaced, by a stand-in in `conftest.py` that keeps the routes, the prompt
handler and the messages the pack sends. Each test gets a fresh stand-in and a fresh backend cache. The `comfyui`
fixture registers the nodes of the pack as ComfyUI does at its start, for ComfyUI's validation and executor.
Importing the pack creates `resources/prompt-builder.yaml` from its example, as the first start of ComfyUI does.
Python's `socket` module may look up, connect to and send to `localhost`, `127.0.0.1`, `::1` and Unix sockets only. Any other
host is refused, even this machine by its name or another address, and the test that runs at that moment fails and names the
host, also when a thread asked or the code caught the refusal. A refusal outside a test, as in an import, stops the run or,
when the code caught it, fails the next test. Not seen are a library that opens its connections without that module, another
process, and the lookup of a name given straight to `connect()`, `sendto()`, `sendmsg()` or `bind()` of a socket: Python
makes it before it announces the call.

| File | What it checks |
| --- | --- |
| `test_prompt_handlers.py` | The prompt handler, run as the server runs it: Global Seed in each mode and action, the wrap at the ends of the seed range, a value above that range, the workflow saved with the picture by position and by name, Global Seed muted in it after an action "for each node", a seed that comes from a link, Global Sampler, a scheduler the node does not offer, Load Image (Inspire) and Prompt Builder passing validation, List Counter and Random Generator for List starting again when a prompt runs, not when one is queued |
| `test_populate.py` | Wildcard Encode and Make Basic Pipe in populate, fixed and reproduce mode, with the wildcard code of the Impact Pack: the widget values of the workflow saved with the picture, the key the mode feedback reaches the page under, the message when Advanced CLIP Text Encode is missing |
| `test_server_routes.py` | The HTTP routes of `inspire_server.py` through aiohttp's test client: Prompt Builder presets, the cache list, remove, clear and settings |
| `test_noise.py` | RandomNoise (inspire) on the CPU against ComfyUI's RandomNoise, the batch seed modes, GPU noise where the torch device is not CUDA, the variation, the internal seed, Seed Explorer, its start noise from another device, Composite Noise on a square and on a longer destination, the start latent of KSampler Advanced Progress with a stand-in for its sampler, the tiles HyperTile (Inspire) splits into for a later run |
| `test_lora_block_weight.py` | LoRA Loader (Block Weight), Make and Apply LBW, Create Hook LoRA Block Weight and LoRA Block Info on a tiny made-up model, against ComfyUI's LoRA loader and Apply LBW, with a hook keyframe and previous hooks; vectors, the values of sub-blocks in the weights on each way of applying and what `populated_vector` shows of them, the log line for weights that do not fit the LoRA and the warning the running node gets: what each note says of the vector, the LoRA and the model, and the blocks of the LoRA by the stacks of the model, A and B, R, inverse, presets, block specs, a bypassed Make LBW; the `%` line on made-up SD1.5, FLUX, SD3 and Wan models: roles read from the model and a refiner left with the base, blocks by their order in the LoRA, by their ID in the model and by parts of the model, values for the picked blocks in turn and stretched, elements by alias and by weight name, a start from a preset and presets that are `%` lines, also in the XY input, the notes for what does not fit, with a name of a role the model has no block of, the IDs LoRA Block Info shows, sub-blocks kept in the order of the model whatever order ComfyUI loads the patches in, the LoRA keys of one model not reaching the next; `lbw-blocks.custom.yaml` on top of `resources/lbw-blocks.yaml`: a stack it names taking that role or staying with the base, by its whole name before its last part, a word it adds to an element or a new element, a file or an entry of the wrong kind left out and named in the log while the rest applies and nothing stops, a shipped file that cannot be read, its example changing nothing; Stack LoRA Block Weight against one Apply LBW after the other, with Create Hook LoRA Block Weight, saved and loaded, a stack on a stack, an LBW_MODEL stacked twice, a LoRA at strength 0 in a stack, `prev_lbw_model` of Make and Load LBW, the input a bypassed node of the three passes on, the file of one LoRA in the format of the older versions |
| `test_backend_cache.py` | TaggedCache sizes, the cache nodes through ComfyUI's list handling, the reserved key refused by both Cache Backend Data forms and the saved tag sizes kept when it drops every key, Is Cached, Cache Bridge in ComfyUI's executor with its default cache: a flip of `trigger`, either way, or a removed key takes the input again, the same prompt queued again runs nothing, data stored under the key by Cache Backend Data, a muted node before, a list cached whole, Retrieve Backend Data after a store, after a removal and after it found nothing, the shared checkpoint loader reading the cache, the shared text encoder loader: its types against those of ComfyUI's loaders, the loader and type that one, two or three text encoders reach, the message for a type of another count, its cache key and modes, `Read Only` of the three shared loaders stopping at a key that is not cached |
| `test_list_nodes.py` | Float Range, Random Generator for List drawing from its seed, the Foreach List loop and Drop Items run by ComfyUI's executor, the turns its badge counts with and without Drop Items, a loop with nothing to iterate over giving its first value without running the nodes inside, two loops on one item list each reporting their own progress, a loop that no page queued reporting to none, a value shaped like a node link carried to the next iteration, Bind [ImageList, PromptList] and its prompt labels in ComfyUI's executor |
| `test_prompt_nodes.py` | Prompt files from a folder of the test's own, a separator line at the end of a file, the name Load Prompts From Dir gives a prompt without `name:`, what `reload` and `load_cap` of Load Prompts From Dir report, Zip and Unzip Prompt, Prompt Extractor, Prompt Extractor From Dir next to Load Image List From Dir, Seed Logger |
| `test_image_nodes.py` | Load Image (Inspire) from its data, the directory loaders: a palette picture without a mask and a still turned by its EXIF orientation, every frame of an animated WEBP or PNG as core Load Image gives them, with the cap and start index counting files, each frame turned by the EXIF orientation of its file, the file named when Pillow cannot read a frame, and the first picture of an MPO file, batch sizes, the noise masks and batch indexes Change Latent Batch Size and Latent Batch Splitter give each latent, the splitters, Color Map To Masks and the masks it makes of a batch, RGB Hex To HSV |
| `test_regional_and_conditioning.py` | Color masks, Color Mask To Depth Mask, the Regional Seed Explorers and the node each names in its log line when it cannot vary the noise, Regional CFG, Apply Regional IPAdapters with stand-ins for the nodes of IPAdapter Plus, Apply Regional Adapters with stand-in entries: the order of the model parts in ComfyUI's executor, the changes to the prompt in the order of the entries before the copies of the prompt per region and the plain prompt where none lies, masks of different sizes, an entry without a mask, the entry it names when the prompts are missing; Regional Adapter with the pipe of each kind: IPAdapter Plus with stand-ins for its nodes, the same calls as Regional IPAdapter Mask at its defaults, with IPAdapter Pipe Options as with that node's widgets, with embeds as Regional IPAdapter Encoded Mask, the pipe of IPAdapter Pipe Options in the nodes that unpack one, the pipe ToIPAdapterPipe gives a FaceID adapter whose clip_vision is not linked, the mask of the color mask nodes against Convert Image Color to Mask of ComfyUI, the unused noise, unfold_batch and faceid_v2, the pipe of a FLUX.1 or SD3.5 preset in Apply Regional IPAdapters, IPAdapter Pipe Options and From IPAdapterPipe, PuLID with stand-ins for its model and its face tokens: what its patches add to each cross attention of SDXL by the `method` of PuLID Pipe Options or its default, in the mask and the range of each entry, and that they move with the model and keep their dtype, PuLID Pipe Options with a FLUX.1 pipe, InstantID with stand-ins for the split nodes of ComfyUI InstantID: the settings of InstantID Pipe Options and their defaults, the keypoints of `image_kps`, of the reference placed in its mask or of the whole reference, two regions of one PuLID Model Helper with two PuLID Pipe Options that load the models once in ComfyUI's executor, the message of the face kinds when the reference shows no face, the message when `image` is missing, Redux with stand-ins for the Redux and CLIP vision models: the prompt of Apply Style Model without a mask, the regions and ranges of two references through Regional Adapter and Apply Regional Adapters in ComfyUI's executor, the message for a base model of another width, IPAdapter SD3.5 with stand-ins: the first picture of a batch and its log line, the message for a FLUX model; IPAdapter Plus and PuLID on one apply node; the pipe types of the union input and of the options nodes; the deprecated nodes; Remove ControlNet, Conditioning Upscale and Stretch on an area in pixels and on one in percentages; Concat Conditionings with Multiplier in ComfyUI's executor with a stand-in for ConditioningMultiplier_PoP: the multiplier of each conditioning, also from a linked Float, 1 for one the prompt does not hold, a single conditioning |
| `test_segs_preprocessors.py` | NormalMap and DepthAnything Preprocessor Provider (SEGS) with stand-ins for the nodes of ControlNet Auxiliary Preprocessors: the node each choice runs, the widget values and resolution it gets, the request to install the pack when it is missing; MediaPipeFaceMesh Detector Provider called as the Detector (SEGS) nodes of the Impact Pack call it, with a detailer_hook: with the SEGS nodes and hooks of the Impact Pack, the crop regions and SEGS that its detectors give with the same hook, and the request for a newer Impact Pack without them |
| `test_model_nodes.py` | IPAdapter Model Helper with a preset and the SDXL check, every IPAdapter Plus preset with its files and loader calls, the FLUX.1 and SD3.5 presets with stand-ins for their loaders: their pipe, outputs and labels with or without an SDXL clip and without IPAdapter Plus, the files they miss with the folders of their nodepacks; IPAdapter Model Helper [Manual] with the picked files and the folders of `extra_model_paths.yaml`, with stand-ins for the loaders of IPAdapter Plus; PuLID and InstantID Model Helper with stand-ins for the loaders of their packs: the loads and the backend cache of each `cache_mode`, the face analysis both share, an SDXL file for PuLID_ComfyUI and a FLUX.1 file for PuLID FLUX with the label of the `pulid` output, a file of neither kind, the request to install the pack, the model folder listed without it; Redux Model Helper with stand-ins for the loaders of ComfyUI: the loads and the backend cache of each `cache_mode`, the CLIP vision model it shares with IPAdapter Model Helper [Manual]; the loaders of the FLUX.1 and SD3.5 IP-Adapters: a file of another layout, a CLIP vision model that does not fit the file, the folders of both FLUX.1 packs |
| `test_network.py` | A test that looks up, connects to or sends to another machine fails and names it: one case per call of `socket`, one from a thread, one that catches the refusal, one in the teardown of a fixture; `localhost`, `127.0.0.1`, `::1` and a Unix socket pass |
| `test_registration.py` | The pack registers the node types of the widget catalog, each with a display name |

## JavaScript tests

The tests load the shipped files of `js/` as ES modules, with stand-ins for `app`, `api`, the module of the
Impact Pack and the few parts of the DOM that marks and dialogs use (`page.mjs`, `page_hooks.mjs`). They need Node 20.6 or newer and nothing else. Run from the repository root:

```bash
node --test tests/*.test.mjs
```

| File | What it checks |
| --- | --- |
| `seed.test.mjs` | `seed.js` writes the seeds the server sent and writes them again after the page has applied `control_after_generate`; `prompt.js` sends the widget indices of seeds, samplers and schedulers, leaves out a widget linked from another node, and holds the next prompt until the seeds have come |
| `prompt.test.mjs` | The LoRA, wildcard and preset combos that add a pick to a text, in both renderers; the mode widget; the Seed Explorer button |
| `lora_block_weight.test.mjs` | The preset combo fills `block_vector`, also with a `%` line, the category filter of the LoRA list, the test presets of the XY input |
| `lbw_warning.test.mjs` | The mark of LoRA Block Weight: a bubble with a short text and Details over the node, placed from the transform of the canvas; Details shows the file, the notes and the blocks of the LoRA; a new run takes the bubble away, a cached rerun shows it again, a node that runs again forgets it, the close button; a node in a subgraph shows while its graph is shown |
| `inspire_flex.test.mjs` | The outputs the batch splitters grow, the name the canvas draws on each, also on a node loaded with another `split_count`, and the inputs and multipliers of Concat Conditionings with Multiplier, also when a load or a paste links its inputs and brings back its multipliers |
| `common.test.mjs` | The feedback of the server reaches the widget and the output it names, Seed Logger adds a seed at the top of the box that the page shows |
| `image_util.test.mjs` | Load Image (Inspire) keeps the picture of a loaded workflow or of a Clipspace paste when the page shows the file named in `image`, and takes the file of a pick, an upload or a MaskEditor save; the copy is the one that keeps the colors of transparent pixels, and the copy of a 2D canvas where the page cannot make it, each at the size of the picture, not the size the page shows it at |
| `regional.test.mjs` | The numbered inputs of Apply Regional IPAdapters and Apply Regional Adapters: a free input after each linked entry, an unlinked entry goes away, unlinking the pipe, the model or a prompt keeps its input |
| `inspire_backend.test.mjs` | The Remove Key button of Show Cached Info asks the server for the key its box holds, with the characters of the key encoded |

## Chrome suites

These drive the page of a running, isolated test server through Chrome with Playwright. Never point them at a server
in use. `python -m pytest` leaves them out unless they are named:

```bash
cd tests
INSPIRE_E2E_BASE_URL=http://127.0.0.1:18188 INSPIRE_E2E_ARTIFACTS=/tmp/inspire-e2e python -m pytest test_e2e_widget_catalog.py test_e2e_ui.py test_e2e_cache_bridge.py test_e2e_load_image.py test_e2e_global_seed.py test_e2e_composite_noise.py
```

`test_e2e_widget_catalog.py` loads `workflows/all-inspire-nodes.json` and compares the widget names, order and values of
every node with `workflows/all-inspire-nodes.widgets.json`, in positional and in named restoration. Both files are a
fixed reference: do not regenerate them from a running server. The server needs the Impact Pack, IPAdapter Plus and
`workflows/all-inspire-nodes.input.png` as the first picture of its input directory:
[`docs/E2E_TEST_STRATEGY.md`](../docs/E2E_TEST_STRATEGY.md) has the setup and the way to add a node. `test_e2e_ui.py` checks the driver in `e2e_ui.py`
against intercepted requests and a server of its own. `test_e2e_cache_bridge.py` runs Cache Bridge (Inspire) between Empty Image and Preview Image
on the CPU. `test_e2e_load_image.py` uploads a picture with transparent pixels to Load Image (Inspire) and compares the
colors of the IMAGE with the file. `test_e2e_global_seed.py` runs Global Seed (Inspire) with Seed Logger (Inspire) and reads
the seed of the run and the seed widget, also with the seed linked from a Primitive, runs the workflow of a run for each node
again, and reads the box of Seed Logger after a batch of three prompts. `test_e2e_composite_noise.py` types 3 and 5
into `x` and `y` of Composite Noise (Inspire) and reads the values it runs with. Screenshots and traces go to
`INSPIRE_E2E_ARTIFACTS`.
