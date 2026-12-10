"""World root-layer RTX settings are not inherited through a prim reference."""

from usim_isaacsim.sim import _world_tonemap_operator


def test_world_tonemap_operator_preserves_authored_value_including_zero():
    data = {'renderSettings': {'rtx:post:tonemap:op': 2, 'unrelated': 1}}
    assert _world_tonemap_operator(data) == 2
    data['renderSettings']['rtx:post:tonemap:op'] = 0
    assert _world_tonemap_operator(data) == 0


def test_world_tonemap_operator_leaves_default_without_valid_metadata():
    assert _world_tonemap_operator({}) is None
    assert _world_tonemap_operator({'renderSettings': 'invalid'}) is None
    for value in ('2', True, -1, 1.5, 2**31):
        assert _world_tonemap_operator({'renderSettings': {'rtx:post:tonemap:op': value}}) is None
