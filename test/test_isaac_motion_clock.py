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

    def step(self, *, render, update_fabric=False):
        self.calls.append(('step', render, update_fabric))
        # Camera-on Isaac 6.1 can report two timer callbacks for one simulate().
        if self.playing:
            self.current_time += 2 * self.get_physics_dt()


def test_rendering_does_not_change_physics_clock():
    world = _World()
    clock = _PhysicsClock(world)
    for render in (False, True, False):
        clock.advance(render=render)
    assert clock.steps == 4
    assert clock.seconds == pytest.approx(4 / 60)
    assert world.calls == [
        ('step', False, True),
        ('step', True, False),
        ('step', False, True),
    ]


def test_paused_gui_can_render_without_advancing_motion_clock():
    world = _World()
    world.playing = False
    clock = _PhysicsClock(world)
    clock.advance(render=True)
    assert world.calls == [('step', True, False)]
    assert clock.seconds == 0
