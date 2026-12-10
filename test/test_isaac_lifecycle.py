"""Deterministic supervisor receipts, including a native zero exit without results."""

import io
import json
from pathlib import Path
import subprocess
import threading
from unittest.mock import patch

import pytest

from usim import SimulationConfig
from usim_isaacsim import IsaacSimulator
from usim_isaacsim.runner import main


class Process:
    def __init__(self, output):
        self.stdout = io.StringIO(output)

    def wait(self, timeout):
        return 0

    def poll(self):
        return 0


@pytest.mark.parametrize(
    'output,passes',
    [
        ('{"status":"finished","physics_steps":1,"camera_frames":1}\n', True),
        ('', False),
        ('{"status":"error","error":"fixture"}\n', False),
    ],
)
def test_worker_result_required_and_owned_files_removed(tmp_path, output, passes):
    world, robot = tmp_path / 'world.usd', tmp_path / 'robot.urdf'
    world.write_bytes(b'fixture')
    robot.write_bytes(b'fixture')
    process = Process(output)
    configurations = []

    def launch(command, **kwargs):
        configurations.append(Path(command[-1]))
        data = json.loads(configurations[-1].read_text())
        assert data['configuration']['world'] == str(world.resolve())
        assert data['port']['world_index'] == str((tmp_path / 'index.json').resolve())
        assert data['port']['residency_radius'] == 65.0
        assert data['port']['preview_hz'] == 5.0
        assert data['port']['camera_startup_timeout'] == 200.0
        assert data['port']['camera_frame_timeout'] == 45.0
        assert data['port']['physics_dt'] == 0.001
        assert data['port']['lidar_mode'] == 'rtx'
        assert Path(data['stop_file']).parent == configurations[-1].parent
        assert kwargs['stdin'] is subprocess.DEVNULL
        return process

    with patch('usim_isaacsim.runner.subprocess.Popen', side_effect=launch):
        index = tmp_path / 'index.json'
        index.write_text('[]')
        port = IsaacSimulator(
            world_index=index,
            residency_radius=65.0,
            preview_hz=5.0,
            camera_startup_timeout=200.0,
            camera_frame_timeout=45.0,
            physics_dt=0.001,
            lidar_mode='rtx',
        )
        if passes:
            port.run(SimulationConfig(world, robot))
        else:
            with pytest.raises(RuntimeError, match='Isaac worker failed'):
                port.run(SimulationConfig(world, robot))
    assert len(configurations) == 1
    assert not configurations[0].parent.exists()
    assert process.stdout.closed


def test_shutdown_timeout_kills_worker_and_removes_assets(tmp_path):
    world, robot = tmp_path / 'world.usd', tmp_path / 'robot.urdf'
    world.write_bytes(b'fixture')
    robot.write_bytes(b'fixture')
    parsed, released = threading.Event(), threading.Event()
    clock = [0.0]

    class Output:
        closed = False

        def __iter__(self):
            yield '{"status":"finished","physics_steps":1,"camera_frames":1}\n'
            # Re-entered only after the reader has recorded the yielded result.
            parsed.set()
            assert released.wait(timeout=5)

        def close(self):
            self.closed = True

    class Hung:
        stdout = Output()
        calls = 0
        killed = False

        def wait(self, timeout):
            if self.killed:
                return -9
            assert parsed.wait(timeout=5)
            self.calls += 1
            if self.calls == 2:
                clock[0] = 31.0
            raise subprocess.TimeoutExpired('fixture', timeout)

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True
            released.set()

    process = Hung()
    directories = []

    def launch(command, **kwargs):
        directories.append(Path(command[-1]).parent)
        return process

    with (
        patch('usim_isaacsim.runner.subprocess.Popen', side_effect=launch),
        patch('usim_isaacsim.runner.time.monotonic', side_effect=lambda: clock[0]),
        pytest.raises(TimeoutError, match='shutdown exceeded'),
    ):
        IsaacSimulator().run(SimulationConfig(world, robot))
    assert process.killed and process.stdout.closed
    assert not directories[0].exists()


def test_precancel_does_not_start_sdk(tmp_path):
    stop = threading.Event()
    stop.set()
    with patch('usim_isaacsim.runner.subprocess.Popen') as launch:
        IsaacSimulator().run(
            SimulationConfig(tmp_path / 'missing', tmp_path / 'missing2'), stop=stop
        )
    launch.assert_not_called()


def test_worker_deserializes_wheel_groups_as_tuples(tmp_path):
    from dataclasses import asdict

    config = SimulationConfig(
        tmp_path / 'world.usd',
        tmp_path / 'robot.urdf',
        left_joints=('lf', 'lr'),
        right_joints=('rf', 'rr'),
        initial_position=(300.0, -190.0, 0.2),
        initial_yaw=1.5,
        real_time=True,
        lidar_enabled=True,
        lidar_offset=(0.144, 0.0, 0.105),
        lidar_vertical_angles=(0.0, 0.2, 0.4),
        ros=None,
    )
    fields = asdict(config)
    fields.update(world=str(config.world), robot_urdf=str(config.robot_urdf))
    path = tmp_path / 'configuration.json'
    path.write_text(
        json.dumps(
            {
                'configuration': fields,
                'port': {
                    'contact_out': None,
                    'world_index': str(tmp_path / 'index.json'),
                    'residency_radius': 65.0,
                    'preview_hz': 5.0,
                    'physics_dt': 0.001,
                    'lidar_mode': 'rtx',
                },
                'stop_file': str(tmp_path / 'stop'),
                'asset_directory': str(tmp_path),
            }
        )
    )
    with (
        patch('sys.argv', ['worker', str(path)]),
        patch('usim_isaacsim.runner.threading.Thread'),
        patch('usim_isaacsim.sim._run') as execute,
    ):
        main()
    restored = execute.call_args.args[0]
    port = execute.call_args.args[1]
    assert port.world_index == tmp_path / 'index.json'
    assert port.residency_radius == 65.0
    assert port.preview_hz == 5.0
    assert port.physics_dt == 0.001
    assert port.lidar_mode == 'rtx'
    assert restored == config
    assert isinstance(restored.left_joints, tuple)
    assert isinstance(restored.right_joints, tuple)


def test_rtx_rejects_planar_scan_contract_before_starting_sdk(tmp_path):
    with patch('usim_isaacsim.runner.subprocess.Popen') as launch:
        with pytest.raises(ValueError, match='PointCloud2'):
            IsaacSimulator(lidar_mode='rtx').run(
                SimulationConfig(tmp_path / 'world', tmp_path / 'robot', lidar_enabled=True)
            )
    launch.assert_not_called()
