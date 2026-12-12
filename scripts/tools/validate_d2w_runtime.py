#!/usr/bin/env python3
"""Validate and promote one generated D2W runtime package.

This validator is deliberately independent from Gym task registration.  It
checks the immutable source, generated USD/MJCF inventories, simulator parity,
and a deterministic 30 second MuJoCo standing/contact run before writing the
ready receipt consumed by training and deployment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml


JOINT_ORDER = ['FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint', 'FL_foot_joint', 'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint', 'FR_foot_joint', 'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint', 'RL_foot_joint', 'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint', 'RR_foot_joint']
LEG_JOINT_ORDER = ['FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint', 'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint', 'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint', 'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint']
FIXED_FOOT_JOINTS = []
STANDING_POSE = np.asarray([0., .8, -1.5, 0.] * 4, dtype=np.float64)
EXPECTED_LINK_MASSES = {'base_link': 5.0, 'FL_hip': 0.788, 'FL_thigh': 1.45, 'FL_calf': 0.3209922, 'FL_foot': 1.1503001, 'FR_hip': 0.788, 'FR_thigh': 1.45, 'FR_calf': 0.32100214, 'FR_foot': 1.1503001, 'RL_hip': 0.788, 'RL_thigh': 1.45, 'RL_calf': 0.32099219, 'RL_foot': 1.1503001, 'RR_hip': 0.788, 'RR_thigh': 1.45, 'RR_calf': 0.32100214, 'RR_foot': 1.1503001}
EXPECTED_TOTAL_MASS_KG = 19.83718907
EXPECTED_MASS_METHOD = "preserve_source_urdf_mass_com_inertia"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def rotation_from_rpy(rpy: list[float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rotation_from_wxyz(quaternion: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = map(float, quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0:
        raise RuntimeError(f"Invalid zero quaternion: {quaternion}")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def resolve(root: Path, item: dict[str, object], field: str, *, allow_source: bool = False) -> Path:
    relative = Path(str(item.get("path", "")))
    if relative.is_absolute() or (".." in relative.parts and not allow_source):
        raise RuntimeError(f"Unsafe path in {field}: {relative}")
    path = (root / relative).resolve()
    allowed = root.resolve().parent if allow_source else root.resolve()
    if not path.is_relative_to(allowed) or not path.is_file():
        raise RuntimeError(f"Missing or escaping file in {field}: {path}")
    actual = sha256_file(path)
    if actual != item.get("sha256"):
        raise RuntimeError(f"Hash mismatch in {field}: expected={item.get('sha256')}, actual={actual}")
    return path


def validate_manifest(runtime: Path, manifest: dict[str, object]) -> dict[str, Path]:
    if manifest.get("schema") != "robotlab.d2w.runtime.v1" or manifest.get("schema_version") != 1:
        raise RuntimeError("Unsupported D2W runtime manifest schema.")
    source = (runtime / str(manifest["source"]["root"])).resolve()
    if source != (runtime.parent / "d2w_description").resolve():
        raise RuntimeError("D2W source root must be resources/d2w_description.")
    inventory = manifest["source"]["files"]
    actual_source = sorted(path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file())
    if [item["path"] for item in inventory] != actual_source:
        raise RuntimeError("Source inventory differs from the complete description package.")
    for index, item in enumerate(inventory):
        resolve(source, item, f"source.files[{index}]")
    identity = canonical_digest({
        "schema": "robotlab.d2w.source.v2",
        "source_archive_sha256": manifest["source_archive_sha256"],
        "files": inventory, "mass_properties": manifest["mass_properties"],
        "topology": {key: value for key, value in manifest["topology"].items()
                     if key not in ("joint_order", "fixed_foot_joints")},
        "joint_order": JOINT_ORDER, "fixed_foot_joints": FIXED_FOOT_JOINTS,
    })
    if identity != manifest["asset_identity_sha256"] or identity != manifest["canonical_asset_sha256"]:
        raise RuntimeError("Canonical identity differs from the source inventory.")
    if manifest["topology"] != {
        "links": 17, "revolute_joints": 12, "fixed_joints": 0, "continuous_joints": 4, "collisions": 33,
        "joint_order": JOINT_ORDER, "fixed_foot_joints": FIXED_FOOT_JOINTS,
    }:
        raise RuntimeError("D2W topology contract differs from the accepted source package.")
    mass_properties = manifest.get("mass_properties", {})
    if mass_properties.get("schema") != "robotlab.d2w.measured-mass.v1":
        raise RuntimeError("D2W manifest has no supported measured-mass contract.")
    if mass_properties.get("method") != EXPECTED_MASS_METHOD:
        raise RuntimeError("D2W manifest mass/inertia derivation method differs.")
    if not math.isclose(float(mass_properties.get("total_mass_kg", math.nan)), EXPECTED_TOTAL_MASS_KG, abs_tol=1e-12):
        raise RuntimeError("D2W manifest total mass differs from the measured-mass contract.")
    outputs = manifest["outputs"]
    usd_path = resolve(runtime, outputs["isaac_usd"], "outputs.isaac_usd")
    model_path = resolve(runtime, outputs["mujoco_xml"], "outputs.mujoco_xml")
    scene_path = resolve(runtime, outputs["mujoco_scene"], "outputs.mujoco_scene")
    for label, root in (("isaac_usd", usd_path.parent), ("mujoco_scene", scene_path.parent)):
        files = outputs[label]["files"]
        for index, item in enumerate(files):
            resolve(root, item, f"outputs.{label}.files[{index}]")
        actual = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
        if actual != [item["path"] for item in files] or canonical_digest(files) != outputs[label]["tree_sha256"]:
            raise RuntimeError(f"{label} package inventory or tree hash differs.")
    return {"source": source, "urdf": source / "urdf/d2w_description.urdf", "usd": usd_path, "mjcf": model_path, "scene": scene_path}


def validate_urdf(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    links = root.findall("link")
    joints = root.findall("joint")
    revolute = [joint for joint in joints if joint.get("type") in ("revolute", "continuous")]
    fixed = [joint for joint in joints if joint.get("type") == "fixed"]
    if [joint.get("name") for joint in revolute] != JOINT_ORDER:
        raise RuntimeError("URDF revolute joint order differs.")
    if [joint.get("name") for joint in fixed] != FIXED_FOOT_JOINTS:
        raise RuntimeError("URDF fixed foot joints differ.")
    total_mass = 0.0
    link_properties = {}
    limits = {}
    for link in links:
        inertial = link.find("inertial")
        if inertial is None:
            raise RuntimeError(f"URDF link has no inertial: {link.get('name')}")
        mass = float(inertial.find("mass").get("value"))
        tensor = inertial.find("inertia")
        inertia = np.asarray([
            [float(tensor.get("ixx")), float(tensor.get("ixy")), float(tensor.get("ixz"))],
            [float(tensor.get("ixy")), float(tensor.get("iyy")), float(tensor.get("iyz"))],
            [float(tensor.get("ixz")), float(tensor.get("iyz")), float(tensor.get("izz"))],
        ])
        if not np.isfinite(inertia).all() or not math.isfinite(mass) or mass <= 0:
            raise RuntimeError(f"URDF mass/inertia is not positive for {link.get('name')}.")
        eigenvalues = np.linalg.eigvalsh(inertia)
        if np.min(eigenvalues) <= 0 or eigenvalues[0] + eigenvalues[1] < eigenvalues[2] - 1.0e-12:
            raise RuntimeError(f"URDF inertia is not physically valid for {link.get('name')}: {eigenvalues}")
        name = str(link.get("name"))
        expected_mass = EXPECTED_LINK_MASSES.get(name)
        if expected_mass is None or not math.isclose(mass, expected_mass, abs_tol=1.0e-12):
            raise RuntimeError(f"URDF measured mass differs for {name}: expected={expected_mass}, actual={mass}")
        origin = inertial.find("origin")
        com = [float(value) for value in origin.get("xyz", "0 0 0").split()]
        inertial_rpy = [float(value) for value in origin.get("rpy", "0 0 0").split()]
        rotation = rotation_from_rpy(inertial_rpy)
        link_inertia = rotation @ inertia @ rotation.T
        link_properties[name] = {
            "mass_kg": mass, "com_m": com, "inertial_frame_rpy_rad": inertial_rpy,
            "inertia_kg_m2": inertia.tolist(), "link_frame_inertia_kg_m2": link_inertia.tolist(),
        }
        total_mass += mass
    for joint in revolute:
        if joint.get("type") == "continuous":
            continue
        limit = joint.find("limit")
        lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise RuntimeError(f"Invalid joint limit for {joint.get('name')}.")
        limits[joint.get("name")] = [lower, upper]
    if not math.isclose(total_mass, EXPECTED_TOTAL_MASS_KG, abs_tol=1.0e-12):
        raise RuntimeError(f"URDF total mass differs: expected={EXPECTED_TOTAL_MASS_KG}, actual={total_mass}")
    return {
        "link_count": len(links), "collision_count": len(root.findall('.//collision')),
        "total_mass_kg": total_mass, "nominal_weight_n": total_mass * 9.81,
        "static_weight_per_foot_n": total_mass * 9.81 / 4.0,
        "joint_limits_rad": limits, "link_properties": link_properties,
    }


def validate_usd(path: Path, urdf_summary: dict[str, object]) -> dict[str, object]:
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Unable to open USD: {path}")
    names = {prim.GetName() for prim in stage.Traverse()}
    missing_feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR") if f"{leg}_foot" not in names]
    missing_joints = [name for name in JOINT_ORDER if name not in names]
    if missing_feet or missing_joints:
        raise RuntimeError(f"USD lost fixed feet or joints: feet={missing_feet}, joints={missing_joints}")
    prims = {prim.GetName(): prim for prim in stage.Traverse() if prim.GetName() in EXPECTED_LINK_MASSES}
    if set(prims) != set(EXPECTED_LINK_MASSES):
        raise RuntimeError(f"USD link inventory differs: {set(prims) ^ set(EXPECTED_LINK_MASSES)}")
    usd_masses = {}
    usd_coms = {}
    for name, expected in urdf_summary["link_properties"].items():
        mass_api = UsdPhysics.MassAPI(prims[name])
        actual = mass_api.GetMassAttr().Get()
        if actual is None or not math.isclose(float(actual), float(expected["mass_kg"]), abs_tol=1.0e-6):
            raise RuntimeError(f"USD mass differs for {name}: expected={expected['mass_kg']}, actual={actual}")
        com = mass_api.GetCenterOfMassAttr().Get()
        diagonal = mass_api.GetDiagonalInertiaAttr().Get()
        axes = mass_api.GetPrincipalAxesAttr().Get()
        if com is None or diagonal is None or axes is None:
            raise RuntimeError(f"USD mass properties are incomplete for {name}.")
        actual_com = np.asarray(tuple(com), dtype=np.float64)
        imaginary = axes.GetImaginary()
        rotation = rotation_from_wxyz([axes.GetReal(), imaginary[0], imaginary[1], imaginary[2]])
        actual_inertia = rotation @ np.diag(np.asarray(tuple(diagonal), dtype=np.float64)) @ rotation.T
        expected_com = np.asarray(expected["com_m"], dtype=np.float64)
        expected_inertia = np.asarray(expected["link_frame_inertia_kg_m2"], dtype=np.float64)
        if not np.allclose(actual_com, expected_com, atol=1.0e-6, rtol=0):
            raise RuntimeError(f"USD center of mass differs for {name}: expected={expected_com}, actual={actual_com}")
        if not np.allclose(actual_inertia, expected_inertia, atol=1.0e-8, rtol=1.0e-4):
            raise RuntimeError(f"USD inertia differs for {name}: expected={expected_inertia}, actual={actual_inertia}")
        usd_masses[name] = float(actual)
        usd_coms[name] = actual_com.tolist()
    usd_limits = {}
    for name, expected in urdf_summary["joint_limits_rad"].items():
        joint_prims = [prim for prim in stage.Traverse() if prim.GetName() == name]
        if len(joint_prims) != 1:
            raise RuntimeError(f"USD joint prim differs for {name}: {len(joint_prims)} matches")
        joint = UsdPhysics.RevoluteJoint(joint_prims[0])
        actual = np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
        if not np.allclose(actual, expected, atol=1.0e-5, rtol=0):
            raise RuntimeError(f"USD joint limits differ for {name}: expected={expected}, actual={actual}")
        usd_limits[name] = actual.tolist()
    # Collision shapes live below instanceable collision Xforms, so include
    # instance proxies rather than counting only ordinary composed prims.
    collision_prims = Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
    collision_count = sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in collision_prims)
    if collision_count != 33:
        raise RuntimeError(f"USD collision count differs: expected=33, actual={collision_count}")
    return {
        "prim_count": len(names), "fixed_feet_preserved": True, "joint_order_preserved": True,
        "link_mass_com_inertia_parity": True, "link_masses_kg": usd_masses, "link_coms_m": usd_coms,
        "joint_limit_parity": True, "joint_limits_rad": usd_limits, "collision_count": collision_count,
    }


def validate_mujoco(path: Path, urdf_summary: dict[str, object], duration_s: float, wheel_kd: float) -> dict[str, object]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in range(model.njnt)]
    hinge_names = [name for index, name in enumerate(names) if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE]
    if hinge_names != JOINT_ORDER:
        raise RuntimeError(f"MuJoCo joint order differs: {hinge_names}")
    ranges = {name: list(map(float, model.jnt_range[index])) for index, name in enumerate(names) if name in JOINT_ORDER}
    for name, expected in urdf_summary["joint_limits_rad"].items():
        if not np.allclose(ranges[name], expected, atol=1e-9, rtol=0):
            raise RuntimeError(f"MuJoCo joint limits differ for {name}: {ranges[name]} != {expected}")
    if not np.isclose(float(np.sum(model.body_mass)), urdf_summary["total_mass_kg"], atol=1e-6, rtol=0):
        raise RuntimeError("MuJoCo total mass differs from URDF.")
    body_masses = {}
    body_coms = {}
    for name, expected in urdf_summary["link_properties"].items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise RuntimeError(f"MuJoCo body is missing: {name}")
        actual = float(model.body_mass[body_id])
        if not math.isclose(actual, float(expected["mass_kg"]), abs_tol=1.0e-6):
            raise RuntimeError(f"MuJoCo mass differs for {name}: expected={expected['mass_kg']}, actual={actual}")
        actual_com = np.asarray(model.body_ipos[body_id], dtype=np.float64)
        actual_rotation = rotation_from_wxyz(model.body_iquat[body_id])
        actual_inertia = actual_rotation @ np.diag(np.asarray(model.body_inertia[body_id], dtype=np.float64)) @ actual_rotation.T
        expected_com = np.asarray(expected["com_m"], dtype=np.float64)
        expected_inertia = np.asarray(expected["link_frame_inertia_kg_m2"], dtype=np.float64)
        # The MJCF writer serializes these values with fewer decimal places than
        # the source URDF, so compare within its sub-micrometre text precision.
        if not np.allclose(actual_com, expected_com, atol=1.0e-7, rtol=0):
            raise RuntimeError(f"MuJoCo center of mass differs for {name}: expected={expected_com}, actual={actual_com}")
        # MuJoCo diagonalizes fullinertia internally and exposes the result as
        # principal moments plus a quaternion; reconstruction has small
        # eigendecomposition round-off, especially in off-diagonal terms.
        if not np.allclose(actual_inertia, expected_inertia, atol=1.0e-8, rtol=1.0e-4):
            raise RuntimeError(f"MuJoCo inertia differs for {name}: expected={expected_inertia}, actual={actual_inertia}")
        body_masses[name] = actual
        body_coms[name] = actual_com.tolist()
    if int(model.ngeom) - 1 != int(urdf_summary["collision_count"]):
        raise RuntimeError(f"MuJoCo collision count differs: expected={urdf_summary['collision_count']}, actual={int(model.ngeom) - 1}")

    data = mujoco.MjData(model)
    if not math.isclose(float(model.opt.timestep), 0.005, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"MuJoCo timestep differs from the 200 Hz contract: {model.opt.timestep}")
    free = [index for index in range(model.njnt) if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise RuntimeError(f"MuJoCo model must have exactly one floating base, found {len(free)}.")
    free_qpos = int(model.jnt_qposadr[free[0]])
    data.qpos[free_qpos + 2] = 0.42
    data.qpos[free_qpos + 3] = 1.0
    hinges = [names.index(name) for name in JOINT_ORDER]
    for joint_id, target in zip(hinges, STANDING_POSE, strict=True):
        data.qpos[int(model.jnt_qposadr[joint_id])] = target
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    steps = int(round(duration_s / dt))
    settled_heights: list[float] = []
    max_joint_speed = 0.0
    contacts = 0
    foot_contacts: set[str] = set()
    settled_contact_geoms: set[str] = set()
    max_contact_force = 0.0
    minimum_joint_limit_margin = math.inf
    settled_total_normal_forces: list[float] = []
    for step in range(steps):
        data.qfrc_applied[:] = 0.0
        for joint_id, target in zip(hinges, STANDING_POSE, strict=True):
            qadr, dadr = int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])
            column = hinges.index(joint_id) % 4
            kp = (60., 80., 80., 0.)[column]
            kd = (5., 4., 4., wheel_kd)[column]
            torque = np.clip(kp * (target - data.qpos[qadr]) - kd * data.qvel[dadr], -17.0, 17.0)
            data.qfrc_applied[dadr] = torque
            max_joint_speed = max(max_joint_speed, abs(float(data.qvel[dadr])))
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f"MuJoCo produced non-finite state at step {step}.")
        if data.ncon:
            contacts += 1
        total_ground_normal_force = 0.0
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            pair = {
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
            }
            for name in pair:
                if isinstance(name, str) and name.endswith("_foot_collision"):
                    foot_contacts.add(name)
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, contact_index, force)
            max_contact_force = max(max_contact_force, float(np.linalg.norm(force[:3])))
            if "ground" in pair:
                total_ground_normal_force += abs(float(force[0]))
            if "ground" in pair and step >= max(0, steps - int(round(10.0 / dt))):
                settled_contact_geoms.update(name for name in pair if isinstance(name, str) and name != "ground")
        for joint_id in hinges:
            if not model.jnt_limited[joint_id]:
                continue
            q = float(data.qpos[int(model.jnt_qposadr[joint_id])])
            lower, upper = map(float, model.jnt_range[joint_id])
            minimum_joint_limit_margin = min(minimum_joint_limit_margin, q - lower, upper - q)
        if step >= max(0, steps - int(round(10.0 / dt))):
            settled_heights.append(float(data.qpos[free_qpos + 2]))
            settled_total_normal_forces.append(total_ground_normal_force)
    median_height = float(np.median(settled_heights))
    height_span = float(np.ptp(settled_heights))
    if not 0.15 <= median_height <= 0.60:
        raise RuntimeError(f"MuJoCo standing height is implausible: {median_height}")
    if height_span > 0.08:
        raise RuntimeError(f"MuJoCo settled standing height is unstable: span={height_span}")
    if contacts == 0:
        raise RuntimeError("MuJoCo 30 s validation observed no contacts.")
    expected_feet = {f"{leg}_foot_collision" for leg in ("FL", "FR", "RL", "RR")}
    if foot_contacts != expected_feet:
        raise RuntimeError(f"MuJoCo validation did not observe all four feet: {foot_contacts}")
    settled_nonfoot = settled_contact_geoms - expected_feet
    if settled_nonfoot:
        raise RuntimeError(f"MuJoCo settled with non-foot ground contacts: {sorted(settled_nonfoot)}")
    if minimum_joint_limit_margin < -1e-6:
        raise RuntimeError(f"MuJoCo joint limit violation: margin={minimum_joint_limit_margin}")
    median_normal_force = float(np.median(settled_total_normal_forces))
    expected_weight = float(urdf_summary["nominal_weight_n"])
    if not math.isclose(median_normal_force, expected_weight, rel_tol=0.05, abs_tol=1.0):
        raise RuntimeError(
            f"MuJoCo settled normal force differs from body weight: expected={expected_weight}, actual={median_normal_force}"
        )
    return {
        "duration_s": duration_s, "steps": steps, "median_base_height_m": median_height,
        "settled_height_span_m": height_span, "contact_step_count": contacts,
        "max_joint_speed_rad_s": max_joint_speed, "finite": True,
        "max_contact_force_n": max_contact_force,
        "foot_contacts_seen": sorted(foot_contacts),
        "settled_contact_geoms": sorted(settled_contact_geoms),
        "minimum_joint_limit_margin_rad": minimum_joint_limit_margin,
        "expected_weight_n": expected_weight, "settled_total_normal_force_median_n": median_normal_force,
        "link_mass_com_inertia_parity": True, "link_masses_kg": body_masses, "link_coms_m": body_coms,
        "joint_limit_parity": True, "joint_order": hinge_names,
        "collision_count": int(model.ngeom) - 1, "scene_geom_count_including_ground": int(model.ngeom),
    }


def negative_manifest_tests(runtime: Path, manifest: dict[str, object]) -> dict[str, bool]:
    tests = {}
    tampered = json.loads(json.dumps(manifest))
    tampered["outputs"]["isaac_usd"]["sha256"] = "0" * 64
    try:
        validate_manifest(runtime, tampered)
    except RuntimeError:
        tests["tampered_hash_rejected"] = True
    missing = json.loads(json.dumps(manifest))
    missing["outputs"]["mujoco_xml"]["path"] = "missing/d2w.xml"
    try:
        validate_manifest(runtime, missing)
    except RuntimeError:
        tests["missing_dependency_rejected"] = True
    if tests != {"tampered_hash_rejected": True, "missing_dependency_rejected": True}:
        raise RuntimeError(f"Negative manifest tests did not fail closed: {tests}")
    return tests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    if args.promote and (not math.isfinite(args.duration) or args.duration < 30.):
        parser.error("Promotion requires at least the D2 30-second standing validation")
    repo = args.repo.resolve()
    runtime = repo / "resources/d2w_runtime"
    manifest_path = runtime / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = validate_manifest(runtime, manifest)
    urdf = validate_urdf(paths["urdf"])
    usd = validate_usd(paths["usd"], urdf)
    wheel_spec = yaml.safe_load((paths["source"] / "config/robstride02_motor.yaml").read_text())
    mujoco = validate_mujoco(paths["scene"], urdf, args.duration, float(wheel_spec["output_limits"]["kd_sim_initial"]))
    negative = negative_manifest_tests(runtime, manifest)
    package = runtime / manifest["outputs"]["isaac_usd"]["path"].split("/", 1)[0]
    receipt_path = package / "validation/ready_receipt.json"
    receipt = {
        "schema": "robotlab.d2w.runtime-validation.v1", "schema_version": 1,
        "status": "passed", "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_identity_sha256": manifest["asset_identity_sha256"],
        "source_archive_sha256": manifest["source_archive_sha256"],
        "outputs": {
            "isaac_usd_sha256": manifest["outputs"]["isaac_usd"]["sha256"],
            "isaac_usd_tree_sha256": manifest["outputs"]["isaac_usd"]["tree_sha256"],
            "mujoco_xml_sha256": manifest["outputs"]["mujoco_xml"]["sha256"],
            "mujoco_scene_sha256": manifest["outputs"]["mujoco_scene"]["sha256"],
        },
        "checks": {"source_and_manifest": "passed", "urdf_static": "passed", "usd_static": "passed", "mujoco_30s": "passed", "negative_identity": "passed"},
        "urdf": urdf, "usd": usd, "mujoco": mujoco, "negative_tests": negative,
        "validator": {"path": "scripts/tools/validate_d2w_runtime.py", "sha256": sha256_file(Path(__file__))},
    }
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if args.promote:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        relative = receipt_path.relative_to(runtime).as_posix()
        reference = {"path": relative, "sha256": sha256_file(receipt_path)}
        manifest["validation"] = {"status": "ready", "receipt": reference}
        manifest["calibration"] = {
            "status": "ready", "method": "deterministic_d2_fixstand_pd_30s_median", "duration_s": args.duration,
            "settled_window_s": 10.0, "standing_base_height_m": mujoco["median_base_height_m"],
            "standing_joint_positions_rad": dict(zip(JOINT_ORDER, map(float, STANDING_POSE), strict=True)),
            "canonical_asset_sha256": manifest["asset_identity_sha256"], "gate_receipt": reference,
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(f"Promoted: {manifest_path}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
