"""
Phase 2 - Module 2A: Reusable 1.0x Sim2Real MuJoCo Environment
(Gravity-aligned table + 18-part CoACD 1.0x YCB Power Drill + 6-DoF Wrist Impedance + 16-DoF Left LEAP Hand).
Shared across Phase 2.2 (Trajectory Eval), Phase 2.3 (Object-Centric Augmentation), and Phase 3 (Diffusion Policy).
"""

import glob
import os

# MUST be set BEFORE importing mujoco on headless GPU servers
os.environ.setdefault("MUJOCO_GL", "egl")

import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to 3x3 rotation matrix."""
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo quaternion [w, x, y, z]."""
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def rot6d_to_quat_wxyz(r6: np.ndarray) -> np.ndarray:
    """Convert continuous 6D rotation representation to MuJoCo quaternion [w, x, y, z]."""
    a1, a2 = r6[:3], r6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-9)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-9)
    b3 = np.cross(b1, b2)
    return mat_to_quat_wxyz(np.stack([b1, b2, b3], axis=1))


def quat_wxyz_to_rot6d(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to 6D continuous rotation [col0, col1]."""
    R = quat_wxyz_to_mat(q)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0)


def build_leap_drill_scene_xml(
    out_xml_path: str,
    drill_init_pos: np.ndarray,
    drill_init_quat: np.ndarray,
    leap_xml_path: str = "assets/leap_hand/left_hand.xml",
    drill_dir: str = "assets/drill_mesh_only/models/035_power_drill",
    coacd_dir: str = "assets/drill_coacd",
    drill_mass_kg: float = 0.895,
) -> tuple[str, float]:
    """
    Dynamically assemble a self-contained 1.0x MuJoCo MJCF scene combining:
      - Official Left LEAP Hand wrapped in a 6-DoF gravity-compensated impedance wrist
      - 1.0x YCB 035_power_drill (textured visual mesh + 18 CoACD convex collision parts)
      - Table plane placed precisely at the lowest resting vertex of the F00 drill (0 mm initial penetration)
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
    leap_mesh_dir = os.path.abspath(os.path.join(os.path.dirname(leap_xml_path), "assets"))
    coacd_files = sorted(glob.glob(os.path.join(coacd_dir, "part_*.obj")))
    assert len(coacd_files) > 0, f"No CoACD convex parts found in {coacd_dir}"

    # Compute exact F00 table Z plane and convex-hull total volume matching MuJoCo inertia computation
    R_d0 = quat_wxyz_to_mat(drill_init_quat)
    total_vol = 0.0
    min_world_z = float("inf")
    for cf in coacd_files:
        pm = trimesh.load(cf, force="mesh")
        total_vol += float(pm.convex_hull.volume)
        verts_w = pm.vertices @ R_d0.T + drill_init_pos
        min_world_z = min(min_world_z, float(verts_w[:, 2].min()))
    table_z = min_world_z
    drill_density = drill_mass_kg / max(total_vol, 1e-6)

    # Parse official left_hand.xml and rewrite asset paths to absolute paths
    tree = ET.parse(leap_xml_path)
    root = tree.getroot()
    root.set("model", "leap_hand_power_drill_1x")

    compiler = root.find("compiler")
    if compiler is not None and "meshdir" in compiler.attrib:
        del compiler.attrib["meshdir"]

    option = root.find("option")
    option.set("timestep", "0.002")
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    option.set("impratio", "50")
    option.set("gravity", "0 0 -9.81")

    # Configure offscreen rendering buffer & studio lighting
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "720"})
    ET.SubElement(
        visual,
        "headlight",
        {"diffuse": "0.65 0.65 0.65", "ambient": "0.35 0.35 0.35", "specular": "0.15 0.15 0.15"},
    )

    # Tune contact compliance, actuator torque limits, and silicone/rubber friction
    default = root.find("default")
    for elem in list(default):
        if elem.tag == "geom":
            elem.set("solref", "0.005 1")
            elem.set("solimp", "0.95 0.99 0.001 0.5 2")
            elem.set("friction", "0.9 0.008 0.0005")
            elem.set("condim", "4")
        elif elem.tag == "position":
            elem.set("kp", "6.0")
            elem.set("kv", "0.15")
            elem.set("forcelimited", "true")
            elem.set("forcerange", "-1.5 1.5")
        elif elem.tag == "default":
            cls = elem.attrib.get("class", "")
            g = elem.find("geom")
            if g is not None and cls in ("tip", "thumb_tip"):
                g.set("friction", "1.3 0.015 0.001")
                g.set("condim", "4")
            elif g is not None and cls == "collision":
                g.set("friction", "1.1 0.01 0.0008")
                g.set("condim", "4")

    # Rewrite LEAP mesh files to absolute paths and register studio + drill assets
    asset = root.find("asset")
    for m in asset.findall("mesh"):
        m.set("file", os.path.abspath(os.path.join(leap_mesh_dir, m.attrib["file"])))

    ET.SubElement(
        asset,
        "texture",
        {"type": "skybox", "builtin": "gradient", "rgb1": "0.92 0.94 0.97", "rgb2": "0.78 0.82 0.88", "width": "256", "height": "256"},
    )
    ET.SubElement(
        asset,
        "texture",
        {"name": "texplane", "type": "2d", "builtin": "checker", "rgb1": "0.84 0.86 0.89", "rgb2": "0.76 0.79 0.83", "width": "512", "height": "512"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "matplane", "texture": "texplane", "texrepeat": "8 8", "reflectance": "0.08", "specular": "0.1"},
    )
    ET.SubElement(
        asset,
        "texture",
        {"name": "drill_tex", "type": "2d", "file": os.path.abspath(os.path.join(drill_dir, "texture_map.png"))},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "drill_mat", "texture": "drill_tex", "specular": "0.25", "shininess": "0.25"},
    )
    ET.SubElement(asset, "material", {"name": "drill_col_mat", "rgba": "0.9 0.2 0.2 0.35"})
    ET.SubElement(
        asset,
        "mesh",
        {"name": "drill_vis_mesh", "file": os.path.abspath(os.path.join(drill_dir, "textured_simple.obj"))},
    )
    for i, cf in enumerate(coacd_files):
        ET.SubElement(asset, "mesh", {"name": f"drill_col_{i:02d}", "file": os.path.abspath(cf)})

    # Rebuild worldbody: lights + table + 6-DoF mocap target + gravity-compensated LEAP hand + 1.0x drill
    worldbody = root.find("worldbody")
    palm = worldbody.find("body")
    assert palm is not None and palm.attrib.get("name") == "palm"
    worldbody.remove(palm)

    # Enable gravity compensation on all robot hand bodies (simulating a gravity-compensated robot arm)
    for b in palm.iter("body"):
        b.set("gravcomp", "1")

    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0.5 0.0 1.4", "dir": "0.1 0.1 -1", "diffuse": "0.85 0.85 0.85", "castshadow": "true"},
    )
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0.9 0.6 0.9", "dir": "-0.4 -0.5 -0.8", "diffuse": "0.45 0.45 0.45", "castshadow": "false"},
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "table",
            "type": "plane",
            "pos": f"0 0 {table_z:.6f}",
            "size": "2.0 2.0 0.05",
            "material": "matplane",
            "friction": "0.75 0.008 0.0005",
            "condim": "4",
            "solref": "0.005 1",
            "solimp": "0.95 0.99 0.001 0.5 2",
        },
    )

    # 6-DoF Mocap wrist target + dynamic hand_mount linked by compliant impedance weld
    ET.SubElement(worldbody, "body", {"name": "hand_target", "mocap": "true", "pos": "0 0 0", "quat": "1 0 0 0"})
    hand_mount = ET.SubElement(
        worldbody, "body", {"name": "hand_mount", "pos": "0 0 0", "quat": "1 0 0 0", "gravcomp": "1"}
    )
    ET.SubElement(hand_mount, "freejoint", {"name": "hand_freejoint"})
    ET.SubElement(
        hand_mount, "inertial", {"pos": "0 0 0.1", "mass": "0.25", "diaginertia": "0.001 0.001 0.001"}
    )
    hand_mount.append(palm)

    # 1.0x YCB Power Drill (full real gravity, 18-part CoACD collision, textured visual)
    p0_str = " ".join(f"{v:.6f}" for v in drill_init_pos)
    q0_str = " ".join(f"{v:.6f}" for v in drill_init_quat)
    drill_body = ET.SubElement(worldbody, "body", {"name": "power_drill", "pos": p0_str, "quat": q0_str})
    ET.SubElement(drill_body, "freejoint", {"name": "drill_freejoint"})
    ET.SubElement(
        drill_body,
        "geom",
        {
            "name": "drill_vis",
            "type": "mesh",
            "mesh": "drill_vis_mesh",
            "material": "drill_mat",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "group": "1",
        },
    )
    for i in range(len(coacd_files)):
        ET.SubElement(
            drill_body,
            "geom",
            {
                "name": f"drill_col_{i:02d}",
                "type": "mesh",
                "mesh": f"drill_col_{i:02d}",
                "material": "drill_col_mat",
                "density": f"{drill_density:.2f}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "condim": "4",
                "friction": "1.2 0.015 0.001",
                "solref": "0.005 1",
                "solimp": "0.95 0.99 0.001 0.5 2",
            },
        )

    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "weld",
        {
            "name": "wrist_weld",
            "body1": "hand_target",
            "body2": "hand_mount",
            "relpose": "0 0 0 1 0 0 0",
            "solref": "0.012 1",
            "solimp": "0.95 0.99 0.001 0.5 2",
        },
    )

    ET.indent(tree, space="  ")
    tree.write(out_xml_path, encoding="utf-8", xml_declaration=True)
    return out_xml_path, table_z


class LeapDrillSimEnv:
    """Reusable 1.0x Sim2Real MuJoCo physics environment for LEAP Hand + YCB Power Drill."""

    def __init__(self, scene_xml_path: str, render_width: int = 480, render_height: int = 420):
        self.xml_path = scene_xml_path
        self.model = mujoco.MjModel.from_xml_path(scene_xml_path)
        self.data = mujoco.MjData(self.model)
        assert self.model.nu == 16, f"Expected 16 LEAP Hand actuators, got nu={self.model.nu}"

        self.hand_qadr = int(self.model.joint("hand_freejoint").qposadr[0])
        self.drill_qadr = int(self.model.joint("drill_freejoint").qposadr[0])
        self.mocap_id = int(self.model.body("hand_target").mocapid[0])
        self.drill_bid = int(self.model.body("power_drill").id)
        self.hand_mount_bid = int(self.model.body("hand_mount").id)
        self.actual_drill_mass_kg = float(self.model.body_mass[self.drill_bid])

        # Map the 16 actuator joint addresses and exact motor limits dynamically
        self.act_jnt_ids = self.model.actuator_trnid[:, 0].astype(int)
        self.act_qadr = np.array([int(self.model.jnt_qposadr[j]) for j in self.act_jnt_ids], dtype=int)
        self.q_lb = self.model.jnt_range[self.act_jnt_ids, 0].astype(np.float64)
        self.q_ub = self.model.jnt_range[self.act_jnt_ids, 1].astype(np.float64)

        # Build geom lookup tables for real contact force telemetry
        self.drill_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.drill_bid}
        self.hand_geom_part = {}
        for g in range(self.model.ngeom):
            bname = self.model.body(self.model.geom_bodyid[g]).name
            if bname == "palm":
                self.hand_geom_part[g] = "palm"
            elif bname.startswith(("if_", "mf_", "rf_", "th_")):
                self.hand_geom_part[g] = bname[:2]

        self.render_width = render_width
        self.render_height = render_height
        self._renderer = None

    def reset(
        self,
        drill_pos: np.ndarray,
        drill_quat: np.ndarray,
        hand_pos: np.ndarray,
        hand_quat: np.ndarray,
        hand_qpos: np.ndarray,
    ):
        """Reset drill and hand to exact initial 1.0x world poses with zero velocity."""
        mujoco.mj_resetData(self.model, self.data)
        dq = np.asarray(drill_quat, dtype=np.float64)
        dq = dq / (np.linalg.norm(dq) + 1e-9)
        hq = np.asarray(hand_quat, dtype=np.float64)
        hq = hq / (np.linalg.norm(hq) + 1e-9)

        self.data.qpos[self.drill_qadr : self.drill_qadr + 3] = drill_pos
        self.data.qpos[self.drill_qadr + 3 : self.drill_qadr + 7] = dq
        self.data.qpos[self.hand_qadr : self.hand_qadr + 3] = hand_pos
        self.data.qpos[self.hand_qadr + 3 : self.hand_qadr + 7] = hq
        q_clamped = np.clip(hand_qpos, self.q_lb, self.q_ub)
        self.data.qpos[self.act_qadr] = q_clamped

        self.data.mocap_pos[self.mocap_id] = hand_pos
        self.data.mocap_quat[self.mocap_id] = hq
        self.data.ctrl[:] = q_clamped
        mujoco.mj_forward(self.model, self.data)

    def step_control(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        target_qpos: np.ndarray,
        n_substeps: int = 25,
    ):
        """Apply 22-DoF position command smoothly across n_substeps (default 25 * 2ms = 50ms = 20Hz)."""
        p_start = self.data.mocap_pos[self.mocap_id].copy()
        q_start = self.data.mocap_quat[self.mocap_id].copy()
        q_end = np.asarray(target_quat, dtype=np.float64)
        q_end = q_end / (np.linalg.norm(q_end) + 1e-9)
        if np.dot(q_start, q_end) < 0.0:
            q_end = -q_end
        j_start = self.data.ctrl.copy()
        j_end = np.clip(target_qpos, self.q_lb, self.q_ub)

        for s in range(1, n_substeps + 1):
            alpha = s / float(n_substeps)
            self.data.mocap_pos[self.mocap_id] = (1.0 - alpha) * p_start + alpha * target_pos
            q_interp = (1.0 - alpha) * q_start + alpha * q_end
            self.data.mocap_quat[self.mocap_id] = q_interp / (np.linalg.norm(q_interp) + 1e-9)
            self.data.ctrl[:] = (1.0 - alpha) * j_start + alpha * j_end
            mujoco.mj_step(self.model, self.data)

    def step_action_25d(self, action_25d: np.ndarray, n_substeps: int = 25):
        """Step environment using Diffusion Policy 25D action [pos(3), rot6d(6), qpos(16)]."""
        target_pos = action_25d[:3]
        target_quat = rot6d_to_quat_wxyz(action_25d[3:9])
        target_qpos = action_25d[9:25]
        self.step_control(target_pos, target_quat, target_qpos, n_substeps=n_substeps)

    def get_state_obs(self) -> np.ndarray:
        """
        Return 34-D proprioceptive + object-pose state observation for State-Based Diffusion Policy:
          [hand_pos(3), hand_rot6d(6), hand_qpos(16), drill_pos(3), drill_rot6d(6)] = 34D
        """
        hp = self.data.xpos[self.hand_mount_bid].copy()
        hq = self.data.xquat[self.hand_mount_bid].copy()
        jq = self.data.qpos[self.act_qadr].copy()
        dp = self.data.xpos[self.drill_bid].copy()
        dq = self.data.xquat[self.drill_bid].copy()
        return np.concatenate(
            [hp, quat_wxyz_to_rot6d(hq), jq, dp, quat_wxyz_to_rot6d(dq)], axis=0
        ).astype(np.float32)

    def get_drill_pose(self):
        """Return current drill world position (3,) and quaternion [w,x,y,z] (4,)."""
        return self.data.xpos[self.drill_bid].copy(), self.data.xquat[self.drill_bid].copy()

    def get_contact_telemetry(self) -> dict:
        """Compute real MuJoCo contact force (N), active fingers, and max penetration (mm) with drill."""
        normal_force = 0.0
        parts = set()
        max_pen_mm = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            part = None
            if g1 in self.drill_gids and g2 in self.hand_geom_part:
                part = self.hand_geom_part[g2]
            elif g2 in self.drill_gids and g1 in self.hand_geom_part:
                part = self.hand_geom_part[g1]
            if part is not None:
                parts.add(part)
                mujoco.mj_contactForce(self.model, self.data, ci, cf)
                normal_force += float(abs(cf[0]))
                if con.dist < 0:
                    max_pen_mm = max(max_pen_mm, float(-con.dist * 1000.0))
        return {
            "normal_force_n": normal_force,
            "contact_parts": sorted(parts),
            "n_fingers_contact": len([p for p in parts if p != "palm"]),
            "has_palm_contact": "palm" in parts,
            "max_pen_mm": max_pen_mm,
        }

    def render(self, lookat=None, azimuth: float = 135.0, elevation: float = -22.0, distance: float = 0.55) -> np.ndarray:
        """Render an RGB frame with MuJoCo EGL offscreen renderer."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.60, 0.15, 0.12] if lookat is None else lookat
        cam.azimuth = azimuth
        cam.elevation = elevation
        cam.distance = distance
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def close(self):
        """Explicitly free EGL context to avoid harmless destructor tracebacks."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None