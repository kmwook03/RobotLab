"""MuJoCo model handles, base_link frame helpers and contact queries.

Every position returned here is in the robot base frame (base_link), in meters.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np


ROBOT_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
PAN, LIFT, ELBOW, WRIST_FLEX, WRIST_ROLL, GRIPPER = range(6)


def project_directory() -> Path:
    return Path(__file__).resolve().parents[1]


def object_id(model: mujoco.MjModel, kind, name: str) -> int:
    index = int(mujoco.mj_name2id(model, kind, name))
    if index < 0:
        raise ValueError(f"MuJoCo model does not contain {name!r}")
    return index


@dataclass
class ContactSummary:
    cube_fixed_jaw: bool = False
    cube_moving_jaw: bool = False
    cube_robot: bool = False      # any robot geom (jaws included) touches the cube
    cube_floor: bool = False
    robot_floor: bool = False     # robot geom touches the work surface
    cube_floor_force: float = 0.0   # 큐브-작업면 법선력 합 (N). 큐브 무게만이면 약 0.11 N
    robot_floor_force: float = 0.0  # 로봇-작업면 법선력 합 (N)
    robot_floor_depth: float = 0.0  # 로봇 geom이 작업면에 들어간 최대 깊이 (m)

    @property
    def cube_pinched(self) -> bool:
        return self.cube_fixed_jaw and self.cube_moving_jaw


@lru_cache(maxsize=2)
def compiled_model(path: str) -> mujoco.MjModel:
    """장면 XML은 프로세스에서 한 번만 컴파일한다 (메시 처리에 약 0.5 GB를 쓴다). Scene은 복사본을 쓴다."""
    return mujoco.MjModel.from_xml_path(path)


class Scene:
    """Owns MjModel/MjData and exposes Task-level geometry."""

    def __init__(self, model_path: Path, surface_z: float) -> None:
        self.model = copy.copy(compiled_model(str(model_path)))        # 무작위화가 값을 바꾸므로 환경마다 복사
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)   # site frames valid before the first reset
        self.surface_z = float(surface_z)
        m = self.model
        obj = mujoco.mjtObj

        self.base_site = object_id(m, obj.mjOBJ_SITE, "baseframe")
        self.eef_site = object_id(m, obj.mjOBJ_SITE, "gripperframe")
        self.tip_site = object_id(m, obj.mjOBJ_SITE, "moving_fingertip")
        self.floor_geom = object_id(m, obj.mjOBJ_GEOM, "floor")
        self.cube_body = object_id(m, obj.mjOBJ_BODY, "object_cube")
        self.cube_geom = object_id(m, obj.mjOBJ_GEOM, "object_cube_geom")
        cube_joint = object_id(m, obj.mjOBJ_JOINT, "object_cube_free")
        self.cube_qpos = int(m.jnt_qposadr[cube_joint])
        self.cube_dof = int(m.jnt_dofadr[cube_joint])
        self.cube_half = np.asarray(m.geom_size[self.cube_geom, :3], dtype=np.float64)

        self.joint_ids = np.asarray(
            [object_id(m, obj.mjOBJ_JOINT, n) for n in ROBOT_JOINT_NAMES], dtype=np.int32
        )
        self.qpos_addr = m.jnt_qposadr[self.joint_ids].astype(np.int32)
        self.dof_addr = m.jnt_dofadr[self.joint_ids].astype(np.int32)
        self.joint_range = m.jnt_range[self.joint_ids].copy()
        self.actuator_ids = np.asarray(
            [object_id(m, obj.mjOBJ_ACTUATOR, n) for n in ROBOT_JOINT_NAMES], dtype=np.int32
        )

        robot_root = object_id(m, obj.mjOBJ_BODY, "base")
        self.robot_geoms = frozenset(
            g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == robot_root
        )

        def geoms_with_prefix(prefix: str) -> frozenset[int]:
            found = frozenset(
                g for g in range(m.ngeom)
                if (mujoco.mj_id2name(m, obj.mjOBJ_GEOM, g) or "").startswith(prefix)
            )
            if not found:
                raise ValueError(f"no geoms named {prefix}*")
            return found

        self.fixed_jaw_geoms = geoms_with_prefix("fixed_jaw_collision")
        self.moving_jaw_geoms = geoms_with_prefix("moving_jaw_collision")

    # ------------------------------------------------------------------ frames
    def base_rotation(self) -> np.ndarray:
        return np.asarray(self.data.site_xmat[self.base_site]).reshape(3, 3)

    def to_world(self, point_base: np.ndarray) -> np.ndarray:
        return self.data.site_xpos[self.base_site] + self.base_rotation() @ np.asarray(point_base)

    def to_base(self, point_world: np.ndarray) -> np.ndarray:
        return self.base_rotation().T @ (np.asarray(point_world) - self.data.site_xpos[self.base_site])

    def rotation_to_base(self, rotation_world: np.ndarray) -> np.ndarray:
        return self.base_rotation().T @ rotation_world

    # ------------------------------------------------------------------ robot
    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.qpos_addr].copy()

    def eef_position(self) -> np.ndarray:
        """`gripperframe` site (fixed-jaw tip region)."""
        return self.to_base(self.data.site_xpos[self.eef_site])

    def eef_rotation(self) -> np.ndarray:
        return self.rotation_to_base(np.asarray(self.data.site_xmat[self.eef_site]).reshape(3, 3))

    def set_robot(self, qpos: np.ndarray) -> None:
        self.data.qpos[self.qpos_addr] = qpos
        self.data.qvel[self.dof_addr] = 0.0
        self.data.ctrl[self.actuator_ids] = qpos

    # ------------------------------------------------------------------ cube
    def place_cube(self, xy: np.ndarray, yaw: float, lift: float = 0.0005) -> None:
        center = np.asarray([xy[0], xy[1], self.surface_z + self.cube_half[2] + lift])
        world = self.to_world(center)
        half_yaw = 0.5 * float(yaw)
        self.data.qpos[self.cube_qpos:self.cube_qpos + 7] = (
            world[0], world[1], world[2], np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)
        )
        self.data.qvel[self.cube_dof:self.cube_dof + 6] = 0.0

    def cube_position(self) -> np.ndarray:
        return self.to_base(self.data.xpos[self.cube_body])

    def cube_rotation(self) -> np.ndarray:
        return self.rotation_to_base(np.asarray(self.data.xmat[self.cube_body]).reshape(3, 3))

    def cube_yaw(self) -> float:
        """Yaw of the cube face closest to vertical-up framing, in [-pi, pi].

        Uses the cube axis that is most horizontal-aligned with base X/Y so the
        value stays meaningful even after the cube has been tipped onto a side.
        """
        rotation = self.cube_rotation()
        vertical_axis = int(np.argmax(np.abs(rotation[2, :])))
        horizontal_axis = (vertical_axis + 1) % 3
        axis = rotation[:, horizontal_axis]
        return float(np.arctan2(axis[1], axis[0]))

    def cube_linear_speed(self) -> float:
        return float(np.linalg.norm(self.data.qvel[self.cube_dof:self.cube_dof + 3]))

    def cube_corners(self) -> np.ndarray:
        """The 8 cube corners in base frame, shape (8, 3)."""
        center = self.cube_position()
        rotation = self.cube_rotation()
        signs = np.asarray(
            [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64
        )
        return center + (signs * self.cube_half) @ rotation.T

    # ------------------------------------------------------------------ contacts
    def contacts(self) -> ContactSummary:
        summary = ContactSummary()
        cube = self.cube_geom
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact[: self.data.ncon]):
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if cube in (g1, g2):
                other = g2 if g1 == cube else g1
                if other == self.floor_geom:
                    summary.cube_floor = True
                    mujoco.mj_contactForce(self.model, self.data, index, force)
                    summary.cube_floor_force += abs(float(force[0]))
                elif other in self.robot_geoms:
                    summary.cube_robot = True
                    if other in self.fixed_jaw_geoms:
                        summary.cube_fixed_jaw = True
                    elif other in self.moving_jaw_geoms:
                        summary.cube_moving_jaw = True
            elif self.floor_geom in (g1, g2):
                other = g2 if g1 == self.floor_geom else g1
                if other in self.robot_geoms:
                    summary.robot_floor = True
                    mujoco.mj_contactForce(self.model, self.data, index, force)
                    summary.robot_floor_force += abs(float(force[0]))
                    summary.robot_floor_depth = max(summary.robot_floor_depth, -float(contact.dist))
        return summary

    def cube_has_invalid_contact(self) -> bool:
        """At reset the cube may touch only the floor."""
        for contact in self.data.contact[: self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self.cube_geom in (g1, g2):
                other = g2 if g1 == self.cube_geom else g1
                if other != self.floor_geom:
                    return True
        return False
