import math
from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close


def latent(batch=1, height=8, width=12):
    return {"samples": torch.zeros(batch, 4, height, width)}


def core(seed, batch=1, batch_index=None):
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
    samples = latent(batch)
    if batch_index is not None:
        samples["batch_index"] = batch_index
    return Noise_RandomNoise(seed).generate_noise(samples)


def inspire(pack, seed, batch=1, mode="comfy", strength=0.0, variation_seed=0, method="linear", noise_mode="CPU", **extra):
    noise = pack.a1111_compat.RandomNoise().get_noise(seed, noise_mode, mode, variation_seed, strength, method)[0]
    return noise.generate_noise({**latent(batch), **extra})


@pytest.mark.parametrize("batch", [1, 3])
def test_comfy_batch_mode_on_the_cpu_is_the_noise_of_comfyui(pack, batch):
    for seed in (5, 6):
        assert torch.equal(inspire(pack, seed, batch), core(seed, batch))


def test_comfy_batch_mode_follows_the_batch_index_as_comfyui_does(pack):
    assert torch.equal(inspire(pack, 5, 3, batch_index=[2, 0, 2]), core(5, 3, [2, 0, 2]))


def test_incremental_batch_mode_gives_each_picture_the_noise_of_the_next_seed(pack):
    noise = inspire(pack, 5, 3, "incremental")
    for index in range(3):
        assert torch.equal(noise[index:index + 1], core(5 + index))


def test_gpu_noise_follows_the_seed_where_the_torch_device_is_not_cuda(pack):
    gpu = dict(noise_mode="GPU(=A1111)")
    assert torch.equal(inspire(pack, 5, **gpu), inspire(pack, 5, **gpu))
    assert not torch.equal(inspire(pack, 5, **gpu), inspire(pack, 6, **gpu))


@pytest.mark.parametrize("method", ["linear", "slerp"])
def test_variation_strength_moves_the_noise_from_the_seed_to_the_variation_seed(pack, method):
    assert torch.equal(inspire(pack, 5, 2, strength=0.0, variation_seed=9, method=method), core(5, 2))
    full = inspire(pack, 5, 2, strength=1.0, variation_seed=9, method=method)
    assert_close(full, core(9).expand(2, -1, -1, -1))
    part = inspire(pack, 5, 2, strength=0.3, variation_seed=9, method=method)
    assert not torch.allclose(part, core(5, 2)) and not torch.allclose(part, full)
    assert part.std().item() == pytest.approx(1.0, abs=0.15)


def test_a_linear_variation_is_the_sum_of_the_shares_of_both_noises_brought_back_to_the_spread_of_one(pack):
    spread = math.sqrt(0.7 ** 2 + 0.3 ** 2)
    assert_close(inspire(pack, 5, strength=0.3, variation_seed=9, method="linear"), (0.7 * core(5) + 0.3 * core(9)) / spread)


def test_a_slerp_variation_lies_at_its_strength_on_the_arc_from_one_noise_to_the_other(pack):
    start, end = core(5), core(9)
    arc = torch.nn.functional.cosine_similarity(start.flatten(), end.flatten(), dim=0).acos()
    assert_close(inspire(pack, 5, strength=0.3, variation_seed=9, method="slerp"), ((0.7 * arc).sin() * start + (0.3 * arc).sin() * end) / arc.sin())


def test_variation_str_inc_raises_the_strength_picture_by_picture(pack):
    noise = inspire(pack, 5, 3, "variation str inc:0.05", strength=0.1, variation_seed=9)
    for index in range(3):
        assert_close(noise[index:index + 1], inspire(pack, 5, 1, strength=0.1 + 0.05 * index, variation_seed=9))


@pytest.mark.parametrize("mode,strength", [("comfy", 0.5), ("incremental", 0.0), ("incremental", 0.5), ("variation str inc:0.05", 0.1)])
def test_a_latent_with_a_batch_index_gets_the_noise_of_those_pictures_in_the_whole_batch(pack, mode, strength):
    whole = inspire(pack, 5, 3, mode, strength=strength, variation_seed=9)
    assert_close(inspire(pack, 5, 2, mode, strength=strength, variation_seed=9, batch_index=[2, 0]), whole[[2, 0]])


def test_internal_seed_is_the_seed_the_sampler_gets_and_noise_seed_makes_the_noise(pack):
    node = pack.a1111_compat.RandomNoise()
    plain = node.get_noise(5, "CPU", "comfy", 0, 0.0)[0]
    assert plain.seed == 5
    other = node.get_noise(5, "CPU", "comfy", 0, 0.0, internal_seed=9)[0]
    assert other.seed == 9
    assert torch.equal(other.generate_noise(latent()), plain.generate_noise(latent()))


def explore(pack, prompt, enable_additional=False, seed=0, strength=0.0, mode="comfy", batch=1, method="linear"):
    return pack.prompt_support.SeedExplorer.doit(latent(batch), prompt, enable_additional, seed, strength, "CPU", mode, method)[0]


def test_seed_explorer_starts_from_the_noise_of_its_first_seed(pack):
    assert torch.equal(explore(pack, "5"), core(5))
    noise = explore(pack, "5", mode="incremental", batch=2)
    assert torch.equal(noise[1:], core(6))


def test_seed_explorer_moves_toward_each_further_seed_by_its_strength(pack):
    assert torch.equal(explore(pack, "5, 9:0"), core(5))
    assert_close(explore(pack, "5,\n9:1.0"), core(9))
    assert not torch.allclose(explore(pack, "5, 9:0.3"), core(5))
    assert torch.equal(explore(pack, "5, 9:0.3"), explore(pack, "5", True, 9, 0.3))


@pytest.mark.parametrize("method", ["linear", "slerp"])
def test_seed_explorer_mixes_a_variation_as_the_variation_of_the_samplers_does(pack, method):
    for strength in (0.3, 0.5):
        noise = explore(pack, f"5, 9:{strength}", method=method)
        assert_close(noise, inspire(pack, 5, strength=strength, variation_seed=9, method=method))
        assert noise.std().item() == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("entry", ["nine:0.3", "9:much"])
def test_seed_explorer_skips_an_entry_whose_seed_or_strength_is_not_a_number_with_one_line_in_the_log(pack, caplog, entry):
    assert torch.equal(explore(pack, f"5, {entry}"), core(5))
    assert [(record.levelname, record.getMessage(), record.exc_info) for record in caplog.records] == [("WARNING", f"[Inspire Pack] Seed Explorer: skipped '{entry}' of seed_prompt. The seed and the strength of a variation must be numbers, such as '8:0.1'.", None)]


def test_seed_explorer_mixes_a_variation_into_a_start_noise_from_another_device(pack, caplog):
    another_device = torch.device("meta")
    start = torch.randn(1, 4, 8, 12, device=another_device)
    noise = pack.prompt_support.SeedExplorer.apply_variation(start, ["9:1.0"], "cpu")
    assert noise is not start and noise.device == start.device
    assert not caplog.records


@pytest.mark.parametrize("entry", ["9", "9:0.3:1"])
def test_seed_explorer_names_an_entry_that_is_not_seed_and_strength_in_the_log(pack, caplog, entry):
    assert torch.equal(explore(pack, f"5, {entry}"), core(5))
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [("WARNING", f"[Inspire Pack] Seed Explorer: skipped '{entry}' of seed_prompt. A variation needs a strength: write it as 'seed:strength', such as '8:0.1'.")]


def test_seed_explorer_says_nothing_about_an_empty_entry(pack, caplog):
    assert torch.equal(explore(pack, "5, 9:0.3,"), explore(pack, "5, 9:0.3"))
    assert not caplog.records


def composite(pack, mode, x=0, y=0, size=8):
    destination = torch.zeros(1, 4, size, size)
    source = torch.ones(1, 4, 4, 4)
    return pack.prompt_support.CompositeNoise().doit(destination, source, mode, x, y)[0], destination


@pytest.mark.parametrize("mode,x,y,top,left", [
    ("center", 0, 0, 2, 2), ("left-top", 0, 0, 0, 0), ("right-top", 0, 0, 0, 4),
    ("left-bottom", 0, 0, 4, 0), ("right-bottom", 0, 0, 4, 4), ("xy", 1, 3, 3, 1),
])
def test_composite_noise_lays_the_source_on_the_destination(pack, mode, x, y, top, left):
    out, destination = composite(pack, mode, x, y)
    expected = torch.zeros(1, 4, 8, 8)
    expected[:, :, top:top + 4, left:left + 4] = 1
    assert torch.equal(out, expected)
    assert not destination.any()


def test_composite_noise_cuts_off_what_falls_outside_the_destination(pack):
    out, _ = composite(pack, "xy", 6, 7)
    expected = torch.zeros(1, 4, 8, 8)
    expected[:, :, 7:, 6:] = 1
    assert torch.equal(out, expected)


@pytest.mark.parametrize("mode,top,left", [
    ("center", 8, 16), ("left-top", 0, 0), ("right-top", 0, 32),
    ("left-bottom", 16, 0), ("right-bottom", 16, 32),
])
def test_composite_noise_finds_the_corners_of_a_destination_that_is_not_square(pack, mode, top, left):
    destination = torch.zeros(1, 4, 32, 48)
    source = torch.ones(1, 4, 16, 16)
    out = pack.prompt_support.CompositeNoise().doit(destination, source, mode, 0, 0)[0]
    expected = torch.zeros(1, 4, 32, 48)
    expected[:, :, top:top + 16, left:left + 16] = 1
    assert torch.equal(out, expected)


def test_ksampler_advanced_progress_keeps_a_start_latent_of_the_channels_of_the_model(pack, monkeypatch):
    import comfy.latent_formats

    model = SimpleNamespace(get_model_object=lambda name: comfy.latent_formats.Flux())
    sampled = {"samples": torch.randn(1, 16, 8, 12)}
    monkeypatch.setattr(pack.a1111_compat.KSamplerAdvanced_inspire, "sample", lambda *args, **kwargs: (sampled, None))

    latent_out, progress = pack.sampler_nodes.KSamplerAdvanced_progress().doit(
        model, True, 5, 2, 8.0, "euler", "normal", [], [], {"samples": torch.zeros(1, 4, 8, 12)},
        0, 10000, "CPU", False, 1, False, False)

    assert latent_out is sampled
    assert progress["samples"].shape == (2, 16, 8, 12)


TILE_SIZE = 256


@pytest.fixture
def hypertile_run(pack):
    import comfy.model_patcher
    import comfy.patcher_extension
    cpu = torch.device("cpu")
    (model,) = pack.a1111_compat.HyperTileInspire().patch(comfy.model_patcher.ModelPatcher(torch.nn.Module(), cpu, cpu), TILE_SIZE, 4, 0, False, 3)
    patches = model.model_options["transformer_options"]["patches"]
    (split,), (join,) = patches["attn1_patch"], patches["attn1_output_patch"]

    def run(height, width):
        tokens = torch.cartesian_prod(torch.arange(2), torch.arange(height), torch.arange(width)).unflatten(0, (2, -1))

        def attention():
            tiles, _, _ = split(tokens, tokens, tokens, {"original_shape": [2, 4, height, width]})
            return tiles, torch.equal(join(tiles, {}), tokens)

        for wrapper in model.get_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, None):
            wrapper(lambda: None)
        return zip(*(attention() for _ in range(8)))
    return run


def test_hypertile_cuts_a_square_latent_into_rectangles_of_tile_size_or_more_and_puts_them_back_in_their_places(hypertile_run):
    tile_size_in_the_latent = TILE_SIZE // 8
    splits, in_place = hypertile_run(96, 96)
    assert max(len(tiles) for tiles in splits) > 2
    for tile in (tile for tiles in splits for tile in tiles):
        (latent, top, left), (_, bottom, right) = tile.amin(dim=0).tolist(), tile.amax(dim=0).tolist()
        assert bottom - top + 1 >= tile_size_in_the_latent and right - left + 1 >= tile_size_in_the_latent
        assert torch.equal(tile, torch.cartesian_prod(torch.tensor([latent]), torch.arange(top, bottom + 1), torch.arange(left, right + 1)))
    assert all(in_place)


def test_hypertile_on_a_latent_that_is_not_square_has_only_to_put_the_tokens_back_in_their_places(hypertile_run):
    splits, in_place = hypertile_run(64, 96)
    assert max(len(tiles) for tiles in splits) > 2
    assert all(in_place)


def test_hypertile_tiles_a_later_run_the_way_it_tiled_the_first(hypertile_run):
    (first, _), (later, _) = hypertile_run(96, 96), hypertile_run(96, 96)
    assert all(torch.equal(*tiles) for tiles in zip(later, first))
