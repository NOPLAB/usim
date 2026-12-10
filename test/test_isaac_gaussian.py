"""Gaussian scene settings are opt-in and need no native SDK to parse."""

from unittest.mock import patch

import pytest

from usim.cli import build_parser
from usim_isaacsim import IsaacSimulator


SIMULATE = ['simulate', '--world', 'room.usdz', '--robot-urdf', 'robot.urdf']


def test_gaussian_cli_passes_explicit_options_to_isaac():
    args = build_parser().parse_args(
        SIMULATE + ['--gaussian-tonemapping', '--gaussian-sorting', 'rayHitDistance']
    )
    with patch('usim.factory.create_runner') as create:
        args.handler(args)
    backend = create.call_args
    assert backend.args == ('isaacsim',)
    assert backend.kwargs['gaussian_tonemapping'] is True
    assert backend.kwargs['gaussian_sorting'] == 'rayHitDistance'


def test_gaussian_cli_rejects_other_backends():
    args = build_parser().parse_args(SIMULATE + ['--backend', 'gazebo', '--gaussian-tonemapping'])
    with pytest.raises(ValueError, match='require --backend isaacsim'):
        args.handler(args)


def test_gaussian_sorting_validates_python_options():
    with pytest.raises(ValueError, match='Gaussian sorting'):
        IsaacSimulator(gaussian_sorting='wrong')
