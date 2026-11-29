# Third-party notices

`inspire/regional_adapters.py` holds code ported from the works below. Each part was modified: rewritten for ComfyUI's model
patch mechanisms (ModelPatcher, `patches_replace` block patches, attention patches and one `APPLY_MODEL` wrapper) and ComfyUI's
ops, and changed in other ways. It is distributed in this repository under the terms of its own license below.

None of the Apache-2.0 works below ships a `NOTICE` file.

## Apache License 2.0

The license text is in `LICENSE-APACHE-2.0.txt`.

| Work | Commit or version | Files ported from | In `inspire/regional_adapters.py` |
| --- | --- | --- | --- |
| [ComfyUI_PuLID_Flux_ll](https://github.com/lldacing/ComfyUI_PuLID_Flux_ll) | `7c7362b` | `encoders_flux.py`, `PulidFluxHook.py`, `pulidflux.py` | `feed_forward`, `mapping`, `PerceiverAttention`, `IDFormer`, `PulidFlux`, `PulidFluxApplication`, `PulidFluxBlock`, `pulid_targets`, `token_mask` |
| [PuLID_ComfyUI](https://github.com/cubiq/PuLID_ComfyUI) | 1.0.1 | `pulid.py` (`ApplyPulid`, `PulidModel`, `Attn2Replace`, `pulid_attention`), `encoders.py` (`IDEncoder`) | `to_gray`, `id_embedding`, `pulid_embeds`, `IDEncoder`, `PulidSDXL`, `PulidApplication`, `PulidAttention`, `pulid_attention` |
| [ComfyUI-IPAdapter-Flux](https://github.com/Shakker-Labs/ComfyUI-IPAdapter-Flux) | `eef22b6` | `ipadapter_flux.py`, `attention_processor.py`, `flux/layers.py` | `siglip_input`, `InstantXIPAdapter`, `IPAdapterFluxQuery`, `IPAdapterFluxAttentionOutput` |
| [x-flux-comfyui](https://github.com/XLabs-AI/x-flux-comfyui) | `0032855` | `layers.py`, `nodes.py` | `XLabsIPAdapter`, `IPAdapterFluxBlockOutput` |
| [ComfyUI-InstantX-IPAdapter-SD3](https://github.com/Slickytail/ComfyUI-InstantX-IPAdapter-SD3) | `9f9a9a8` | `models/resampler.py`, `models/jointblock.py`, `nodes.py` | `TimePerceiverAttention`, `TimeResampler`, `IPAttnProcessor`, `IPSD3Application`, the IP attention of `IPSD3Block` |
| [transformers](https://github.com/huggingface/transformers) | 4.57.6 | `models/siglip/modeling_siglip.py` (`SiglipMultiheadAttentionPoolingHead`) | `SiglipPoolingHead` |

Of these source files only `modeling_siglip.py` carries a copyright notice; the license file of transformers carries the second line:

    Copyright 2024 Google AI and The HuggingFace Team. All rights reserved.
    Copyright 2018- The Hugging Face team. All rights reserved.

## MIT License

`eva_clip/eva_vit_model.py` and `eva_clip/rope.py` of PuLID_ComfyUI 1.0.1 are EVA-CLIP of [EVA](https://github.com/baaivision/EVA), whose
`EVAVisionTransformer` is adapted from BEiT of [unilm](https://github.com/microsoft/unilm); both are MIT. `EvaVisionTower`, `EvaBlock`,
`EvaAttention` and `eva_rope` keep the structure of `EVAVisionTransformer` and `VisionRotaryEmbeddingFast`. The copyright lines of
the LICENSE files of EVA and of unilm:

    Copyright (c) 2022 BAAI-Vision

    Copyright (c) Microsoft Corporation

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

`models/resampler.py` of ComfyUI-InstantX-IPAdapter-SD3 is modified from `open_flamingo/src/helpers.py` of
[OpenFlamingo](https://github.com/mlfoundations/open_flamingo). `TimePerceiverAttention` and `feed_forward` keep the structure
of its `PerceiverAttention` and `FeedForward`.

    Copyright (c) 2023 Anas Awadalla, Irena Gao, Joshua Gardner, Jack Hessel, Yusuf Hanafy, Wanrong Zhu, Kalyani Marathe,
    Yonatan Bitton, Samir Gadre, Jenia Jitsev, Simon Kornblith, Pang Wei Koh, Gabriel Ilharco, Mitchell Wortsman, Ludwig Schmidt.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
