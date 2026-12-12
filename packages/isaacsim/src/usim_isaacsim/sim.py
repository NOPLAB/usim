"""Isaac Sim ROS 2 runtime for configured differential-drive mobile robots.

Requires an expanded mobile robot URDF and a collidable, Z-up USD world. This
module is kept separate from ROS launch because Isaac uses Python 3.12.
"""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path

from threading import Event

from usim.simulation import RobotState, SimulationConfig, Velocity, wheel_velocities
from usim_isaacsim.contacts import ObstacleContactLog


def _world_tonemap_operator(layer_data: dict) -> int | None:
    settings = layer_data.get('renderSettings')
    if not isinstance(settings, dict):
        return None
    operator = settings.get('rtx:post:tonemap:op')
    return operator if type(operator) is int and 0 <= operator <= 2**31 - 1 else None


def _load_ros_python() -> None:
    """Compatibility entry point for the ROS runtime loader."""
    from usim.bridges.ros_runtime import load_ros_python

    load_ros_python()


def _lidar_ranges(query, position, orientation, args, robot_path, elevation=0.0):
    """Cast instantaneous body-fixed rays against live PhysX collision geometry."""
    import carb
    import numpy as np

    w, x, y, z = orientation
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    origin = carb.Float3(*map(float, np.asarray(position) + rotation @ args.lidar_offset))
    ranges = []
    for angle in np.linspace(args.lidar_angle_min, args.lidar_angle_max, args.lidar_samples):
        nearest = math.inf

        def report(hit):
            nonlocal nearest
            if any(
                path == robot_path or path.startswith(robot_path + '/')
                for path in (hit.collision, hit.rigid_body)
            ):
                return True
            nearest = min(nearest, float(hit.distance))
            return True

        direction = rotation @ (
            math.cos(elevation) * math.cos(angle),
            math.cos(elevation) * math.sin(angle),
            math.sin(elevation),
        )
        query.raycast_all(
            origin, carb.Float3(*map(float, direction)), args.lidar_max_range, report
        )
        # A closer-than-minimum obstruction is invalid, not a farther visible surface.
        ranges.append(
            nearest if args.lidar_min_range <= nearest <= args.lidar_max_range else math.inf
        )
    return ranges


def _lidar_points(query, position, orientation, args, robot_path):
    """Return only real finite hits, expressed in the body-fixed sensor frame."""
    import numpy as np

    points = []
    for elevation in args.lidar_vertical_angles:
        ranges = _lidar_ranges(query, position, orientation, args, robot_path, elevation)
        for angle, distance in zip(
            np.linspace(args.lidar_angle_min, args.lidar_angle_max, args.lidar_samples), ranges
        ):
            if math.isfinite(distance):
                points.append(
                    (
                        distance * math.cos(elevation) * math.cos(angle),
                        distance * math.cos(elevation) * math.sin(angle),
                        distance * math.sin(elevation),
                    )
                )
    return np.asarray(points, dtype='<f4').reshape(-1, 3)


def _pace(begin, elapsed, stop, max_seconds):
    """Wait only for simulated time ahead of wall time, bounded by cancellation/deadline."""
    target = begin + elapsed
    if max_seconds:
        target = min(target, begin + max_seconds)
    remaining = target - time.monotonic()
    if remaining > 0:
        stop.wait(remaining)


class _PhysicsClock:
    """Count explicit PhysX integrations, independent of Kit's render timer."""

    def __init__(self, world):
        self.world = world
        self.dt = world.get_physics_dt()
        self.steps = 0

    @property
    def seconds(self):
        return self.steps * self.dt

    def advance(self, *, render):
        if render:
            # The Kit render update can run more than one real PhysX substep.
            before = self.world.current_time
            self.world.step(render=True)
            self.steps += max(0, round((self.world.current_time - before) / self.dt))
        elif self.world.is_playing():
            # SimulationContext.step(False) calls simulate(dt) once even when the
            # native timer callback is delivered twice (observed with camera on).
            self.world.step(render=False, update_fabric=True)
            self.steps += 1


class IsaacSimulator:
    """Blocking Isaac lifecycle; engine-specific scene paths remain constructor options."""

    def __init__(
        self,
        *,
        robot_prim_path: str = '/World/Robot',
        environment_prim_path: str = '/World/Environment',
        camera_prim_path: str = '/World/Mobile_Camera',
        ground_name: str = 'Ground',
        contact_out: Path | None = None,
        world_index: Path | None = None,
        residency_radius: float = 60.0,
        preview_hz: float = 30.0,
        camera_startup_timeout: float = 180.0,
        camera_frame_timeout: float = 30.0,
        physics_dt: float = 1 / 60,
        lidar_mode: str = 'physx',
        optical_frame: str = 'camera_link',
        lidar_frame: str = 'lidar_link',
        gaussian_tonemapping: bool | None = None,
        gaussian_sorting: str | None = None,
        python: str = sys.executable,
    ):
        paths = (robot_prim_path, environment_prim_path, camera_prim_path)
        for path in paths:
            if not re.fullmatch(r'/[A-Za-z_][A-Za-z_0-9]*(/[A-Za-z_][A-Za-z_0-9]*)+', path):
                raise ValueError(f'invalid absolute USD prim path: {path}')
        for index, path in enumerate(paths):
            if any(
                path == other or path.startswith(other + '/') or other.startswith(path + '/')
                for other in paths[index + 1 :]
            ):
                raise ValueError('robot, environment and camera prim paths must not overlap')
        self.robot_prim_path = robot_prim_path
        self.environment_prim_path = environment_prim_path
        self.camera_prim_path = camera_prim_path
        self.ground_name = ground_name
        self.contact_out = contact_out
        if not math.isfinite(residency_radius) or residency_radius <= 0:
            raise ValueError('residency_radius must be finite and positive')
        self.world_index = world_index
        self.residency_radius = residency_radius
        if not math.isfinite(preview_hz) or preview_hz <= 0:
            raise ValueError('preview_hz must be finite and positive')
        self.preview_hz = preview_hz
        for name, timeout in (
            ('camera_startup_timeout', camera_startup_timeout),
            ('camera_frame_timeout', camera_frame_timeout),
        ):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f'{name} must be finite and positive')
        self.camera_startup_timeout = camera_startup_timeout
        self.camera_frame_timeout = camera_frame_timeout
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError('physics_dt must be finite and positive')
        self.physics_dt = physics_dt
        if lidar_mode not in ('physx', 'rtx'):
            raise ValueError('lidar_mode must be physx or rtx')
        self.lidar_mode = lidar_mode
        self.optical_frame = optical_frame
        self.lidar_frame = lidar_frame
        if gaussian_sorting not in (None, 'zDepth', 'cameraDistance', 'rayHitDistance'):
            raise ValueError('Gaussian sorting must be zDepth, cameraDistance or rayHitDistance')
        if gaussian_tonemapping is not None and not isinstance(gaussian_tonemapping, bool):
            raise ValueError('Gaussian tonemapping must be a bool or None')
        self.gaussian_tonemapping = gaussian_tonemapping
        self.gaussian_sorting = gaussian_sorting
        self.python = python

    def run(self, configuration: SimulationConfig, *, stop: Event | None = None) -> None:
        if stop is not None and stop.is_set():
            return
        if (
            self.lidar_mode == 'rtx'
            and configuration.lidar_enabled
            and configuration.lidar_vertical_angles is None
        ):
            raise ValueError('RTX lidar outputs PointCloud2; configure lidar_vertical_angles')
        for path in (configuration.world, configuration.robot_urdf):
            if not path.is_file():
                raise ValueError(f'missing asset: {path}')
        if self.world_index is not None and not self.world_index.is_file():
            raise ValueError(f'missing world index: {self.world_index}')
        from usim_isaacsim.runner import run

        run(configuration, self, stop=stop)


def _run(
    args: SimulationConfig,
    port: IsaacSimulator,
    *,
    stop: Event | None = None,
    asset_directory: Path | None = None,
) -> None:
    import faulthandler

    print('USIM_ISAAC_IMPORT', flush=True)
    # A stalled native bootstrap reports where it is blocked instead of hanging silently.
    faulthandler.dump_traceback_later(120)
    from isaacsim import SimulationApp

    faulthandler.cancel_dump_traceback_later()
    print('USIM_ISAAC_IMPORTED', flush=True)

    robot_assets = None
    contact_log = None
    contact_subscription = None
    contacts_saved = False
    bridge = None
    rtx_lidar = None
    ros_started = False
    stop = stop if stop is not None else Event()
    app = SimulationApp(
        {
            'headless': args.headless,
            'multi_gpu': False,
            'create_new_stage': False,
            'enable_crashreporter': False,
            'width': args.camera_width,
            'height': args.camera_height,
            'samples_per_pixel_per_frame': 1,
            'extra_args': (
                [
                    '--/rtx/rtpt/gaussian/skipTonemapping/enabled='
                    f'{str(not port.gaussian_tonemapping).lower()}'
                ]
                if port.gaussian_tonemapping is not None
                else []
            ),
        }
    )
    print('USIM_ISAAC_APP_READY', flush=True)
    try:
        import carb
        import numpy as np
        import isaacsim.core.experimental.utils.app as app_utils
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension('isaacsim.asset.importer.urdf')
        if args.ros is not None:
            _load_ros_python()
            import rclpy
            from builtin_interfaces.msg import Time
            from usim.bridges.ros2 import Bridge
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        robot_assets = tempfile.TemporaryDirectory(prefix='urdf-', dir=asset_directory)
        wheel_names = args.left_wheel_joints + args.right_wheel_joints
        wheel_joints = '^(' + '|'.join(re.escape(name) for name in wheel_names) + ')$'
        import_config = URDFImporterConfig(
            urdf_path=str(args.robot_urdf.resolve()),
            usd_path=robot_assets.name,
            merge_fixed_joints=True,
            fix_base=False,
            collision_from_visuals=False,
            joint_target_type={wheel_joints: 'velocity'},
            joint_drive_type={wheel_joints: 'force'},
            override_joint_stiffness={wheel_joints: 0.0},
            override_joint_damping={wheel_joints: 1000.0},
        )
        robot_usd = URDFImporter(import_config).import_urdf()
        print('USIM_ISAAC_ROBOT_IMPORTED', flush=True)
        if not Path(robot_usd).is_file():
            raise RuntimeError('robot URDF import failed')

        world = World(stage_units_in_meters=1.0, physics_dt=port.physics_dt, rendering_dt=1 / 30)
        physics = _PhysicsClock(world)
        world_path = str(args.world.resolve())
        # A prim reference does not compose the source layer's render metadata.
        # Inverse-tonemapped content needs the same operator on the receiving stage.
        layer = Sdf.Layer.FindOrOpen(world_path)
        tonemap_operator = _world_tonemap_operator(layer.customLayerData) if layer else None
        if tonemap_operator is not None:
            carb.settings.get_settings().set_int('/rtx/post/tonemap/op', tonemap_operator)
        add_reference_to_stage(world_path, port.environment_prim_path)
        add_reference_to_stage(str(robot_usd), port.robot_prim_path)
        stage = omni.usd.get_context().get_stage()
        robot_prim = stage.GetPrimAtPath(port.robot_prim_path)
        robot_prim.GetVariantSet('Physics').SetVariantSelection('physx')
        residency = None
        if port.world_index is not None:
            from usim_isaacsim.world_residency import WorldResidency

            stage.SetEditTarget(stage.GetSessionLayer())
            residency = WorldResidency(
                stage, port.world_index, port.environment_prim_path, port.residency_radius
            )
            initial_position = args.initial_position
            if initial_position is None:
                initial_position = (
                    UsdGeom.XformCache().GetLocalToWorldTransform(robot_prim).ExtractTranslation()
                )
            residency.update(initial_position)
        stage.Load()
        if port.gaussian_sorting is not None:
            environment = stage.GetPrimAtPath(port.environment_prim_path)
            for prim in Usd.PrimRange(environment) if environment else ():
                if prim.GetTypeName() == 'ParticleField3DGaussianSplat':
                    if not prim.GetAttribute('sortingModeHint').Set(port.gaussian_sorting):
                        raise RuntimeError(f'could not set sorting mode on {prim.GetPath()}')
        if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise RuntimeError('Isaac world must be Z-up')
        if not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
            raise RuntimeError('Isaac world must use metres')
        if not any(
            prim.HasAPI(UsdPhysics.CollisionAPI)
            for prim in stage.Traverse()
            if prim.GetPath().pathString.startswith(port.environment_prim_path)
        ):
            raise RuntimeError('world USD has no collision geometry')

        robot_prefix = port.robot_prim_path.rstrip('/') + '/'
        articulation_roots = [
            prim
            for prim in stage.Traverse()
            if prim.GetPath().pathString.startswith(robot_prefix)
            and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        if len(articulation_roots) != 1:
            raise RuntimeError(
                f'expected one robot articulation root, got {len(articulation_roots)}'
            )
        for name in wheel_names:
            joints = [
                prim
                for prim in stage.Traverse()
                if prim.GetPath().pathString.startswith(robot_prefix) and prim.GetName() == name
            ]
            if len(joints) != 1 or not joints[0].HasAPI(UsdPhysics.DriveAPI, 'angular'):
                raise RuntimeError(f'wheel drive missing from imported URDF: {name}')
            drive = UsdPhysics.DriveAPI.Get(joints[0], 'angular')
            drive.GetStiffnessAttr().Set(0.0)
            drive.GetDampingAttr().Set(10000.0)
            drive.GetMaxForceAttr().Set(1000.0)
        spawn = {}
        if args.initial_position is not None:
            spawn['position'] = np.asarray(args.initial_position)
        if args.initial_position is not None or args.initial_yaw:
            spawn['orientation'] = np.array(
                [math.cos(args.initial_yaw / 2), 0.0, 0.0, math.sin(args.initial_yaw / 2)]
            )
        robot = world.scene.add(
            SingleArticulation(
                prim_path=articulation_roots[0].GetPath().pathString,
                name=args.robot_name,
                **spawn,
            )
        )
        if port.contact_out is not None:
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools, PhysxSchema

            environment = stage.GetPrimAtPath(port.environment_prim_path)
            obstacles = {
                child.GetName()
                for child in environment.GetChildren()
                if child.GetName() != port.ground_name
                and any(
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    for prim in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                )
            }
            contact_log = ObstacleContactLog(
                obstacles,
                robot_prim_path=port.robot_prim_path,
                scene_prim_path=port.environment_prim_path,
                ground_name=port.ground_name,
            )
            bodies = [
                prim
                for prim in stage.Traverse()
                if prim.GetPath().pathString.startswith(robot_prefix)
                and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if not bodies:
                raise RuntimeError('imported robot has no rigid bodies for contact reports')
            for prim in bodies:
                PhysxSchema.PhysxContactReportAPI.Apply(prim)

            def on_contacts(headers, _data):
                for header in headers:
                    if header.num_contact_data < 1:
                        continue
                    paths = [
                        str(PhysicsSchemaTools.intToSdfPath(value))
                        for value in (
                            header.actor0,
                            header.actor1,
                            header.collider0,
                            header.collider1,
                        )
                    ]
                    contact_log.record(*paths, physics.seconds, header.num_contact_data)

            contact_subscription = (
                get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
            )
        world.reset()
        set_camera_view = None
        if not args.headless:
            from isaacsim.core.utils.viewports import set_camera_view
            from pxr import UsdLux

            if not any(prim.HasAPI(UsdLux.LightAPI) for prim in stage.Traverse()):
                light = UsdLux.DomeLight.Define(stage, '/World/UsimDefaultLight')
                light.CreateIntensityAttr(1000.0)
            spawn_position, _ = robot.get_world_pose()
            set_camera_view(
                eye=np.asarray(spawn_position) + np.array([4.0, -4.0, 3.0]),
                target=np.asarray(spawn_position),
            )
        query = None
        if args.lidar_enabled:
            if port.lidar_mode == 'rtx':
                from usim_isaacsim.rtx_lidar import RtxLidar

                rtx_lidar = RtxLidar(args, world)
            else:
                from omni.physx import get_physx_scene_query_interface

                query = get_physx_scene_query_interface()
        camera = None
        if args.camera_enabled:
            enable_extension('isaacsim.sensors.camera')
            from isaacsim.sensors.camera import Camera

            UsdGeom.Camera.Define(stage, port.camera_prim_path)
            camera = Camera(
                port.camera_prim_path,
                resolution=(args.camera_width, args.camera_height),
                annotator_device='cpu',
            )
            camera.initialize()
            camera.add_distance_to_image_plane_to_frame()
            app_utils.play(commit=True)
        left = [robot.get_dof_index(name) for name in args.left_wheel_joints]
        right = [robot.get_dof_index(name) for name in args.right_wheel_joints]
        wheel_indices = left + right
        if any(index is None or index < 0 for index in wheel_indices) or len(
            set(wheel_indices)
        ) != len(wheel_indices):
            raise RuntimeError('wheel joints missing from imported URDF')

        if args.ros is not None:
            rclpy.init()
            ros_started = True
            bridge = Bridge(
                camera_enabled=camera is not None,
                configuration=args.ros,
                base_link=args.base_link,
                optical_frame=port.optical_frame,
                lidar_enabled=args.lidar_enabled,
                lidar_frame=port.lidar_frame,
                lidar_offset=args.lidar_offset,
                lidar_points=args.lidar_vertical_angles is not None,
            )
        begin = time.monotonic()
        next_step_wall = begin
        print('USIM_ISAAC_RUNNING', flush=True)
        camera_period = 1 / args.camera_hz
        next_camera = physics.seconds
        camera_wait_started = None
        last_preview = -math.inf
        last_completed_camera_time = -math.inf
        last_scan = physics.seconds if rtx_lidar is not None else -math.inf
        scan_frames = 0
        camera_frames = 0
        driven_steps = 0
        peak_joint_velocity = [0.0] * len(wheel_indices)
        position, orientation = robot.get_world_pose()
        while (
            (stop is None or not stop.is_set())
            and app.is_running()
            and (args.max_seconds == 0 or time.monotonic() - begin < args.max_seconds)
        ):
            if args.real_time:
                _pace(begin, next_step_wall - begin, stop, args.max_seconds)
                if stop.is_set() or (
                    args.max_seconds and time.monotonic() - begin >= args.max_seconds
                ):
                    break
            step_wall = time.monotonic()
            if bridge is not None:
                rclpy.spin_once(bridge, timeout_sec=0)
            motion = bridge.gate.sample() if bridge is not None else Velocity()
            command = (motion.linear, motion.angular)
            velocity = wheel_velocities(*command, args.wheel_radius, args.wheel_separation)
            robot.apply_action(
                ArticulationAction(
                    joint_velocities=np.asarray(
                        [velocity[0]] * len(left) + [velocity[1]] * len(right)
                    ),
                    joint_indices=np.asarray(wheel_indices),
                )
            )
            previous_position, previous_orientation = robot.get_world_pose()
            if residency is not None:
                residency.update(previous_position)
                if set_camera_view is not None:
                    set_camera_view(
                        eye=np.asarray(previous_position) + np.array([4.0, -4.0, 3.0]),
                        target=np.asarray(previous_position),
                    )
            previous_yaw = math.atan2(
                2
                * (
                    previous_orientation[0] * previous_orientation[3]
                    + previous_orientation[1] * previous_orientation[2]
                ),
                1 - 2 * (previous_orientation[2] ** 2 + previous_orientation[3] ** 2),
            )
            if camera is not None:
                w, x, y, z = previous_orientation
                camera_orientation = (
                    np.array([w - x + y + z, w + x - y + z, -w + x + y + z, -w - x - y + z]) * 0.5
                )
                camera.set_world_pose(
                    position=previous_position
                    + np.array(
                        [
                            args.camera_offset[0] * math.cos(previous_yaw)
                            - args.camera_offset[1] * math.sin(previous_yaw),
                            args.camera_offset[0] * math.sin(previous_yaw)
                            + args.camera_offset[1] * math.cos(previous_yaw),
                            args.camera_offset[2],
                        ]
                    ),
                    orientation=camera_orientation,
                    camera_axes='usd',
                )
            # Completed-image callbacks run during rendering. Copy their CPU snapshot
            # on this Kit thread before another update can replace borrowed arrays.
            render_time = time.monotonic()
            capture = camera is not None and physics.seconds >= next_camera
            if capture:
                # Schedule attempts, not successful publishes. A miss still pumps Kit,
                # but it cannot turn all subsequent physics steps into capture attempts.
                slots = 1 + math.floor((physics.seconds - next_camera) / camera_period)
                next_camera += slots * camera_period
            preview = not args.headless and render_time - last_preview >= 1 / port.preview_hz
            render = preview or capture
            if camera is not None:
                camera.pause()
                if capture:
                    camera.resume()
            previous_step = physics.steps
            physics.advance(render=render and rtx_lidar is None)
            # A slow render or startup stall must not cause a burst of future
            # physics steps: their fresh ROS commands arrive in wall time.
            next_step_wall = step_wall + max(1, physics.steps - previous_step) * physics.dt
            if command != (0.0, 0.0):
                driven_steps += physics.steps - previous_step
            if render and not args.headless and rtx_lidar is None:
                last_preview = render_time
            if camera is not None and rtx_lidar is None:
                camera.pause()
            if command != (0.0, 0.0):
                joint_velocity = robot.get_joint_velocities()[wheel_indices]
                peak_joint_velocity = [
                    max(old, abs(float(new)))
                    for old, new in zip(peak_joint_velocity, joint_velocity)
                ]
            if contact_log is not None and physics.steps != previous_step:
                contact_log.tick()
            position, orientation = robot.get_world_pose()
            yaw = math.atan2(
                2 * (orientation[0] * orientation[3] + orientation[1] * orientation[2]),
                1 - 2 * (orientation[2] ** 2 + orientation[3] ** 2),
            )
            linear_world = robot.get_linear_velocity()
            angular_world = robot.get_angular_velocity()
            stamp = None
            if bridge is not None:
                state = RobotState(
                    sim_time=physics.seconds,
                    position=tuple(float(v) for v in position),
                    orientation_xyzw=tuple(float(orientation[i]) for i in (1, 2, 3, 0)),
                    velocity=Velocity(
                        float(linear_world[0] * math.cos(yaw) + linear_world[1] * math.sin(yaw)),
                        float(angular_world[2]),
                    ),
                )
                stamp = bridge.publish_state(state)
            if rtx_lidar is not None:
                scan_due = physics.seconds + 1e-12 >= last_scan + 1 / args.lidar_hz
                if render or scan_due:
                    cloud = rtx_lidar.capture(position, orientation)
                    if render and not args.headless:
                        last_preview = render_time
                    if camera is not None:
                        camera.pause()
                    if scan_due:
                        last_scan = physics.seconds
                    if cloud is not None:
                        if bridge is not None:
                            bridge.publish_points(stamp, *cloud)
                        scan_frames += 1
            elif query is not None and physics.seconds + 1e-12 >= last_scan + 1 / args.lidar_hz:
                if args.lidar_vertical_angles is not None:
                    points = _lidar_points(
                        query, position, orientation, args, port.robot_prim_path
                    )
                    if bridge is not None:
                        bridge.publish_points(stamp, points)
                else:
                    ranges = _lidar_ranges(
                        query, position, orientation, args, port.robot_prim_path
                    )
                    if bridge is not None:
                        bridge.publish_scan(
                            stamp,
                            ranges,
                            angle_min=args.lidar_angle_min,
                            angle_max=args.lidar_angle_max,
                            range_min=args.lidar_min_range,
                            range_max=args.lidar_max_range,
                            scan_time=1 / args.lidar_hz,
                        )
                last_scan = physics.seconds
                scan_frames += 1
            if camera is not None and capture:
                frame = camera.get_current_frame(clone=True)
                color = frame['rgb']
                depth = frame['distance_to_image_plane']
                completed_time = frame['rendering_time']
                if (
                    color is None
                    or depth is None
                    or np.size(color) == 0
                    or np.size(depth) == 0
                    or not math.isfinite(completed_time)
                    or completed_time <= last_completed_camera_time
                ):
                    if camera_wait_started is None:
                        camera_wait_started = time.monotonic()
                else:
                    camera_wait_started = None
                    rgba = np.asarray(color)
                    if rgba.shape not in (
                        (args.camera_height, args.camera_width, 3),
                        (args.camera_height, args.camera_width, 4),
                    ):
                        raise RuntimeError(f'unexpected camera frame: {rgba.shape}')
                    depth = np.asarray(depth)
                    if depth.shape == (args.camera_height, args.camera_width, 1):
                        depth = depth[:, :, 0]
                    if depth.shape != (args.camera_height, args.camera_width):
                        raise RuntimeError('depth camera frame unavailable')
                    if bridge is not None:
                        seconds, nanoseconds = divmod(
                            round(completed_time * 1_000_000_000), 1_000_000_000
                        )
                        image = bridge.publish_color(Time(sec=seconds, nanosec=nanoseconds), rgba)
                        bridge.publish_depth(image.header, depth)
                    last_completed_camera_time = completed_time
                    camera_frames += 1
            camera_timeout = (
                port.camera_frame_timeout if camera_frames else port.camera_startup_timeout
            )
            if (
                camera_wait_started is not None
                and time.monotonic() - camera_wait_started >= camera_timeout
            ):
                raise RuntimeError(
                    'Isaac camera produced no new completed RGB-D frame for '
                    f'{camera_timeout:g} seconds'
                )
        if contact_log is not None:
            contact_payload = contact_log.save(port.contact_out)
            contacts_saved = True
        complete = physics.steps and (not args.camera_enabled or camera_frames)
        status = 'finished' if complete else 'incomplete'
        if stop is not None and stop.is_set():
            status = 'stopped'
        print(
            json.dumps(
                {
                    'status': status,
                    'physics_steps': physics.steps,
                    'camera_frames': camera_frames,
                    'scan_frames': scan_frames,
                    'sim_seconds': physics.seconds,
                    'physics_only': not args.camera_enabled,
                    'command_count': bridge.command_count if bridge is not None else 0,
                    'motor_requests': bridge.motor_requests if bridge is not None else 0,
                    'driven_steps': driven_steps,
                    'final_position': [float(v) for v in position],
                    'wheel_velocities': [
                        float(v) for v in robot.get_joint_velocities()[wheel_indices]
                    ],
                    'peak_wheel_velocities': peak_joint_velocity,
                    'collisions': contact_payload['collisions']
                    if contact_log is not None
                    else None,
                }
            ),
            flush=True,
        )
        if status == 'incomplete':
            raise RuntimeError('Isaac exited before producing camera frames')
    except Exception as error:
        # Kit may exit during close() before Python reports the re-raised traceback.
        traceback.print_exc()
        print(
            json.dumps({'status': 'error', 'error': f'{type(error).__name__}: {error}'}),
            flush=True,
        )
        raise
    finally:
        try:
            if contact_log is not None and not contacts_saved:
                contact_log.save(port.contact_out)
        finally:
            if rtx_lidar is not None:
                rtx_lidar.close()
            if bridge is not None:
                bridge.destroy_node()
            if ros_started:
                rclpy.shutdown()
            del contact_subscription
            try:
                app.close()
            finally:
                if robot_assets is not None:
                    robot_assets.cleanup()
