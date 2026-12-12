"""Test the Isaac runner clock without requiring Kit or a GPU."""

import pytest

from usim_isaacsim.sim import _PhysicsClock


class _World:
    def __init__(self):
        self.playing = True
        self.current_time = 0.0
        self.calls = []

    def get_physics_dt(self):
        return 1 / 60

    def is_playing(self):
        return self.playing

    def step(self, *, render, update_fabric):
        self.calls.append(('step', render, update_fabric))
        # Camera-on Isaac 6.1 can report two timer callbacks for one simulate().
        self.current_time += 2 * self.get_physics_dt()

    def render(self):
        self.calls.append(('render',))


def test_rendering_does_not_change_physics_clock():
    world = _World()
    clock = _PhysicsClock(world)
    for render in (False, True, False):
        clock.advance(render=render)
    assert clock.steps == 3
    assert clock.seconds == pytest.approx(3 / 60)
    assert world.calls == [
        ('step', False, True),
        ('step', False, True),
        ('render',),
        ('step', False, True),
    ]


def test_paused_gui_can_render_without_advancing_motion_clock():
    world = _World()
    world.playing = False
    clock = _PhysicsClock(world)
    clock.advance(render=True)
    assert world.calls == [('render',)]
    assert clock.seconds == 0
