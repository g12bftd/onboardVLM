"""Gemma 4-architecture student: the unchanged transformers Gemma4VisionModel at a smaller size."""

import json

import pytest
import torch

from onboard_vlm.data.collator import DualViewCollator
from onboard_vlm.students.gemma4_vit import Gemma4ViTStudent


@pytest.fixture(scope="module")
def batch():
    imgs = [{"sample_id": str(i), "image": torch.randint(0, 256, (3, *hw), dtype=torch.uint8)} for i, hw in enumerate([(480, 640), (300, 1200), (97, 131)])]
    return DualViewCollator(70)(imgs)


def _teacher_sized_student(teacher):
    vc = teacher.vision_tower.config
    s = Gemma4ViTStudent(
        out_dim=vc.hidden_size, hidden_size=vc.hidden_size, num_hidden_layers=vc.num_hidden_layers, num_attention_heads=vc.num_attention_heads,
        head_dim=vc.head_dim, intermediate_size=vc.intermediate_size, position_embedding_size=vc.position_embedding_size,
        use_clipped_linears=vc.use_clipped_linears, rms_norm_eps=vc.rms_norm_eps, rope_theta=vc.rope_parameters["rope_theta"],
        attn_implementation="eager",
    )
    s.encoder.load_state_dict(teacher.vision_tower.state_dict())
    return s.eval()


def test_student_is_the_gemma4_vision_architecture(tiny_teacher, batch):
    """At the teacher's size and with the teacher's weights, the student reproduces the teacher exactly:
    same module code, same patch input, same pooling, same token order."""
    s = _teacher_sized_student(tiny_teacher)
    ref = tiny_teacher.encode_vision(batch.teacher_inputs, layers=[0, 2])
    with torch.no_grad():
        out = s(pixel_values=batch.teacher_inputs.pixel_values, pixel_position_ids=batch.teacher_inputs.pixel_position_ids, return_layers=[0, 2])
        dense = s(batch.student_images, batch.valid_token_mask)
    assert out.image_token_lengths == ref.image_token_lengths
    torch.testing.assert_close(out.tokens, ref.tokens, rtol=1e-5, atol=1e-5)
    for i in (0, 2):
        torch.testing.assert_close(out.intermediate_tokens[i], ref.intermediate_tokens[i], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dense.tokens, ref.tokens, rtol=1e-4, atol=1e-4)  # dense path rebuilds the same patches


@pytest.mark.parametrize("layers,hidden,heads", [(2, 32, None), (3, 64, 2), (1, 48, 4)])
def test_smaller_students(batch, layers, hidden, heads):
    s = Gemma4ViTStudent(out_dim=48, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads, head_dim=16, position_embedding_size=64)
    assert s.config.num_hidden_layers == layers and s.config.num_attention_heads == (heads or hidden // 16)
    assert set(s.layer_dims) == set(range(layers)) and isinstance(s.head, torch.nn.Linear if hidden != 48 else torch.nn.Identity)
    out = s(batch.student_images, batch.valid_token_mask, return_layers=[layers - 1])
    n = sum(batch.image_token_lengths)
    assert out.tokens.shape == (n, 48) and out.intermediate_tokens[layers - 1].shape == (n, hidden)
    out.tokens.square().mean().backward()
    assert all(p.grad is not None for p in s.parameters())
    with pytest.raises(KeyError):
        s(batch.student_images, batch.valid_token_mask, return_layers=[layers])



# ------------------------------------------------------------------ gemma4_shrink: the teacher, made smaller
SHRINK_TINY = {"vision_hidden": 96, "vision_layers": 4}


def _shrink_batch():
    from onboard_vlm.data.collator import DualViewCollator
    from onboard_vlm.data.datasets import SyntheticVQADataset
    from onboard_vlm.geometry import target_size

    ds = SyntheticVQADataset(3, max_side=300)
    shape = target_size(*ds[0]["image"].shape[-2:], 70)
    return DualViewCollator(train=False)([{**ds[0], "batch_spec": ("full", 70, *shape)}]).teacher_inputs


def _shrink(teacher, **kw):
    from onboard_vlm.registry import build_student

    s = build_student({"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96, "load_teacher_weights": False, **kw})
    if kw.get("init", "teacher") == "teacher":
        s.inherit_from(teacher.vision_tower.state_dict())
    return s.eval()


def test_shrink_at_full_size_is_the_teacher_and_shrinks_consistently(tmp_path):
    import torch

    from onboard_vlm.students.gemma4_shrink import select
    from onboard_vlm.students.io import load_student, save_student
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher
    from onboard_vlm.utils.tiny import tiny_gemma4_config

    teacher = Gemma4Teacher(config=tiny_gemma4_config(**SHRINK_TINY), load="vision", dtype="float32")
    ti = _shrink_batch()
    run = lambda m: m(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids).tokens  # noqa: E731
    with torch.no_grad():
        t = teacher.encode_vision(ti).tokens
        full = _shrink(teacher)
        assert full.config.to_dict() == teacher.vision_tower.config.to_dict()  # the teacher's own config
        torch.testing.assert_close(run(full), t, rtol=0, atol=0)  # weight for weight the teacher
        small = _shrink(teacher, num_hidden_layers=2, hidden_size=48)
        assert small.source_layers == [0, 3] and small.config.num_attention_heads == 1 and small.config.intermediate_size == 96
        assert run(small).shape == t.shape
        # the kept channel of a kept head is the teacher's, in every layer
        c, rows = small._sel["chans"], small._sel["heads"][0] * 48
        q_s = small.encoder.encoder.layers[1].self_attn.q_proj.linear.weight
        q_t = teacher.vision_tower.encoder.layers[3].self_attn.q_proj.linear.weight
        torch.testing.assert_close(q_s, q_t[rows : rows + 48][:, c])
        a, b = _shrink(teacher, init="random", hidden_size=48, init_seed=1), _shrink(teacher, init="random", hidden_size=48, init_seed=1)
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
        save_student(str(tmp_path / "exp"), small, {"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96,
                                                    "num_hidden_layers": 2, "hidden_size": 48})
        back, _ = load_student(str(tmp_path / "exp"))
        torch.testing.assert_close(run(back.eval()), run(small))
    assert select(16, 8, "uniform") == [0, 2, 4, 6, 9, 11, 13, 15] and select(16, 4, "last") == [12, 13, 14, 15]
    with pytest.raises(ValueError):
        _shrink(teacher, hidden_size=50)  # not a whole number of heads


def test_weight_multiplexing_shares_weights_and_starts_as_the_shared_teacher(tmp_path):
    """MiniViT on the Gemma 4 encoder: k consecutive layers share attention + MLP (stored and counted once), each
    layer keeps its norms and one identity-initialised transform; teacher init takes a group's weights from its
    first layer; exports reload exactly."""
    import torch

    from onboard_vlm.students.io import load_student, save_student
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher
    from onboard_vlm.utils.tiny import tiny_gemma4_config

    teacher = Gemma4Teacher(config=tiny_gemma4_config(**SHRINK_TINY), load="vision", dtype="float32")
    ti = _shrink_batch()
    run = lambda m: m(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids).tokens  # noqa: E731
    plain = _shrink(teacher)
    with torch.no_grad():
        for transform in ("none", "linear", "dwconv"):
            m = _shrink(teacher, share_every=2, share_transform=transform)
            L = m.encoder.encoder.layers
            assert L[1].self_attn is L[0].self_attn and L[3].mlp is L[2].mlp and L[2].self_attn is not L[0].self_attn
            assert L[1].input_layernorm is not L[0].input_layernorm  # norms are never shared
            torch.testing.assert_close(L[1].self_attn.q_proj.linear.weight, teacher.vision_tower.encoder.layers[0].self_attn.q_proj.linear.weight)
            if transform == "none":
                base, n_base = run(m), m.unique_parameters()
                assert n_base < plain.unique_parameters()
            else:
                torch.testing.assert_close(run(m), base)  # identity-initialised transforms change nothing at step 0
                assert m.unique_parameters() > n_base
        m = _shrink(teacher, share_every=2, share_transform="dwconv")
        for t in m.transforms:  # break the identity, then check the export round trip
            t.conv.weight.add_(0.01 * torch.randn_like(t.conv.weight))
        out = run(m)
        save_student(str(tmp_path / "mx"), m, {"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96, "share_every": 2,
                                               "share_transform": "dwconv"})
        back, _ = load_student(str(tmp_path / "mx"))
        torch.testing.assert_close(run(back.eval()), out)
        assert back.encoder.encoder.layers[1].mlp is back.encoder.encoder.layers[0].mlp
        assert json.load(open(tmp_path / "mx" / "student_stats.json"))["parameters"] == m.unique_parameters()


def _unrolled(student, times):
    """``student`` with its encoder layers applied ``times`` times in turn (the same modules: a reference for a looped
    student built without any sharing code)."""
    import copy

    from torch import nn

    u = copy.deepcopy(student)
    enc = u.encoder.encoder
    k = len(enc.layers)
    enc.layers = nn.ModuleList([enc.layers[j % k] for j in range(k * times)])
    enc.config.num_hidden_layers = k * times
    return u


@pytest.mark.parametrize("L,s", [(4, 2), (8, 2), (8, 4), (3, 3)])  # k = 2, 4 (= the teacher's depth), 2, 1 (Universal Transformer)
def test_looped_student_is_the_untied_block_applied_again(L, s, tmp_path):
    """A looped student (``share_pattern: cycle``): a block of ``k = L / s`` distinct layers applied ``s`` times, layer
    ``j`` computing with block layer ``j mod k``'s attention (q / k / v norms included) and MLP (the same modules: stored,
    counted and updated once), each layer with its own four residual-stream norms. Teacher init: the block is the ``k``
    teacher layers an untied ``k``-layer student inherits, norms included, so at step 0 the looped student computes
    exactly that ``k``-layer student applied ``s`` times. Its depth may exceed the teacher's; ``depth_layers`` (``layer_map:
    auto``) is the proportional depth. Exports reload exactly, sharing included."""
    from onboard_vlm.students.io import load_student, save_student
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher
    from onboard_vlm.utils.tiny import tiny_gemma4_config

    teacher = Gemma4Teacher(config=tiny_gemma4_config(**SHRINK_TINY), load="vision", dtype="float32")
    T, k, h = SHRINK_TINY["vision_layers"], L // s, 48
    ti = _shrink_batch()
    run = lambda m: m(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids).tokens  # noqa: E731
    loop = dict(num_hidden_layers=L, hidden_size=h, share_every=s, share_pattern="cycle", share_transform="none")
    m, u = _shrink(teacher, **loop), _shrink(teacher, num_hidden_layers=k, hidden_size=h)
    assert m.source_layers == [u.source_layers[j % k] for j in range(L)]
    assert m.depth_layers == [max(0, round((j + 1) * T / L) - 1) for j in range(L)] and u.depth_layers == u.source_layers
    from onboard_vlm.tasks.feature_distillation import auto_layer_map

    amap = auto_layer_map(m, teacher_layers=T)  # intermediate-layer losses: matched by depth, not by the block layer reused
    assert amap and amap == {j: m.depth_layers[j] for j in amap} and amap[L - 1] == T - 1
    layers = m.encoder.encoder.layers
    for j in range(L):
        assert layers[j].self_attn is layers[j % k].self_attn and layers[j].mlp is layers[j % k].mlp and m._leader(j) == j % k
        assert len({id(layers[i].input_layernorm) for i in range(j + 1)}) == j + 1  # every layer its own norms
    assert m.unique_parameters() == u.unique_parameters() + (L - k) * 4 * h  # + the four residual norms of every further layer
    with torch.no_grad():
        want = run(_unrolled(u, s))
        assert torch.equal(run(m), want)
        for layer in layers:  # the norms are per layer: change them, export, reload
            layer.post_feedforward_layernorm.weight.mul_(1.0 + 0.01 * torch.randn_like(layer.post_feedforward_layernorm.weight))
        layers[0].mlp.down_proj.linear.weight.mul_(1.01)
        out = run(m)
        assert not torch.equal(out, want)
    cfg = {"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96, **loop}
    save_student(str(tmp_path / "loop"), m, cfg)
    back, _ = load_student(str(tmp_path / "loop"))
    with torch.no_grad():
        torch.testing.assert_close(run(back.eval()), out, rtol=0, atol=0)
    bl = back.encoder.encoder.layers
    assert all(bl[j].mlp is bl[j % k].mlp and bl[j].self_attn is bl[j % k].self_attn for j in range(L))
    assert json.load(open(tmp_path / "loop" / "student_stats.json"))["parameters"] == m.unique_parameters()
    r = _shrink(teacher, init="random", init_seed=1, **loop)  # random init: shared the same way; proportional depth
    assert r.source_layers == r.depth_layers and r.encoder.encoder.layers[L - 1].mlp is r.encoder.encoder.layers[(L - 1) % k].mlp


def test_looped_student_trains_its_shared_weights_once():
    """A shared tensor receives the sum of its layers' gradients (one tensor, used s times): the gradient of the looped
    student equals the sum over the unrolled copies' gradients."""
    import copy

    from torch import nn

    from onboard_vlm.teachers.gemma4 import Gemma4Teacher
    from onboard_vlm.utils.tiny import tiny_gemma4_config

    teacher = Gemma4Teacher(config=tiny_gemma4_config(**SHRINK_TINY), load="vision", dtype="float32")
    ti = _shrink_batch()
    m = _shrink(teacher, num_hidden_layers=4, hidden_size=48, share_every=2, share_pattern="cycle", share_transform="none").train()
    u = copy.deepcopy(m)  # untie: every layer its own copy of the shared modules
    for j, layer in enumerate(u.encoder.encoder.layers):
        layer.self_attn, layer.mlp = copy.deepcopy(layer.self_attn), copy.deepcopy(layer.mlp)
    assert u.unique_parameters() > m.unique_parameters()
    for x in (m, u):
        x(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids).tokens.pow(2).mean().backward()
    g = m.encoder.encoder.layers[0].mlp.down_proj.linear.weight.grad
    parts = [u.encoder.encoder.layers[j].mlp.down_proj.linear.weight.grad for j in (0, 2)]
    assert all(p.abs().sum() > 0 for p in parts)
    torch.testing.assert_close(g, parts[0] + parts[1], rtol=1e-5, atol=1e-7)
    assert isinstance(m.encoder.encoder.layers, nn.ModuleList)


def test_looped_student_construction_errors():
    from onboard_vlm.registry import build_student

    base = {"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96, "load_teacher_weights": False, "share_transform": "none",
            "share_pattern": "cycle"}
    for bad, match in [({"num_hidden_layers": 4, "share_every": 1}, "share_every >= 2"), ({"num_hidden_layers": 6, "share_every": 4}, "dividing"),
                       ({"num_hidden_layers": 10, "share_every": 2}, "distinct layers"),  # a block of 5 > the teacher's 4 layers
                       ({"num_hidden_layers": 4, "share_every": 2, "share_transform": "linear"}, "share_transform must be none"),
                       ({"num_hidden_layers": 4, "share_every": 2, "share_pattern": "ring"}, "share_pattern")]:
        with pytest.raises(ValueError, match=match):
            build_student({**base, **bad})
