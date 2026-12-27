import math
import os
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler


# ==============================================================================
# 1. CONFIGURATION & COLOR PALETTE (FROM SPEC: tomtic.md)
# ==============================================================================

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "tomtit.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "tomtit.glb")
PREVIEW_PATH = os.path.join(OUTPUT_DIR, "tomtit_preview.png")

COLORS_SRGB = {
    "Mat_Red":          (229, 57,  53,  0.58),  # #E53935 - Head, Eyestalks, Lateral Plates, Seg 1
    "Mat_DeepRed":      (158, 27,  38,  0.58),  # #9E1B26 - Claws, Legs, Rear Underside
    "Mat_Orange":       (251, 140, 0,   0.58),  # #FB8C00 - Antennae & Seg 2
    "Mat_Yellow":       (253, 216, 53,  0.58),  # #FDD835 - Seg 3
    "Mat_Green":        (76,  175, 80,  0.58),  # #4CAF50 - Seg 4
    "Mat_CyanBlue":     (3,   169, 244, 0.58),  # #03A9F4 - Seg 5
    "Mat_IndigoBlue":   (63,  81,  181, 0.58),  # #3F51B5 - Seg 6
    "Mat_Violet":       (142, 36,  170, 0.58),  # #8E24AA - Seg 7 & Tail Fan
    "Mat_White":        (255, 255, 255, 0.58),  # #FFFFFF - Eye Sclera
    "Mat_Black":        (24,  25,  27,  0.30),  # #18191B - Eye Pupil
}


def srgb_to_linear(c: float) -> float:
    """Convert a single sRGB channel [0..1] to linear RGB [0..1]."""
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def create_material(name: str, rgb_255: tuple, roughness: float) -> bpy.types.Material:
    """Create a Principled BSDF soft-matte vinyl toy material."""
    mat = bpy.data.materials.new(name=name)
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    r, g, b = (srgb_to_linear(v / 255.0) for v in rgb_255)
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45
    return mat


def clear_scene():
    """Reset scene to empty."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_smooth(obj: bpy.types.Object):
    """Enable smooth shading on all faces of a mesh object."""
    if obj.type != "MESH":
        return
    for poly in obj.data.polygons:
        poly.use_smooth = True


# ==============================================================================
# 2. GEOMETRY BUILDERS
# ==============================================================================
# Blender coordinate convention (exports to glTF Y-Up with +Z forward):
#   X = Left / Right (symmetric across X = 0)
#   Y = Back (+Y) / Forward (-Y)  -> glTF Z = -Y
#   Z = Up (+Z) / Down (-Z)       -> glTF Y = +Z (Floor at Z = 0)
# ==============================================================================

def loft_tube(
    bm: bmesh.types.BMesh,
    path_points: list,
    radii: list,
    n_seg: int = 12,
    mat_idx: int = 0,
    cap_start: bool = True,
    cap_end: bool = True,
    aspect_xz: tuple = (1.0, 1.0),
):
    """Loft a smooth rounded tube with hemispherical caps along path_points."""
    rings = []
    n_pts = len(path_points)
    ax, az = aspect_xz

    for i, (pt, rad) in enumerate(zip(path_points, radii)):
        p = Vector(pt)
        if i == 0:
            tangent = (Vector(path_points[1]) - p).normalized()
        elif i == n_pts - 1:
            tangent = (p - Vector(path_points[-2])).normalized()
        else:
            tangent = (Vector(path_points[i + 1]) - Vector(path_points[i - 1])).normalized()

        # Construct orthonormal frame (normal, binormal)
        ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        binorm = tangent.cross(ref).normalized()
        norm = binorm.cross(tangent).normalized()

        ring = []
        for s in range(n_seg):
            ang = (2.0 * math.pi * s) / n_seg
            offset = (binorm * (math.cos(ang) * rad * ax)) + (norm * (math.sin(ang) * rad * az))
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    # Side quads
    for i in range(n_pts - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
            f.material_index = mat_idx

    # Rounded hemispherical caps
    if cap_start:
        p0 = Vector(path_points[0])
        t0 = (Vector(path_points[1]) - p0).normalized()
        v_cap = bm.verts.new(p0 - t0 * (radii[0] * 0.75))
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            f = bm.faces.new((v_cap, rings[0][s_next], rings[0][s]))
            f.material_index = mat_idx

    if cap_end:
        p_end = Vector(path_points[-1])
        t_end = (p_end - Vector(path_points[-2])).normalized()
        v_cap = bm.verts.new(p_end + t_end * (radii[-1] * 0.75))
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            f = bm.faces.new((rings[-1][s], rings[-1][s_next], v_cap))
            f.material_index = mat_idx


def create_head_and_carapace(materials: dict) -> bpy.types.Object:
    """
    Create the plump red head/carapace and symmetric lateral side plates.
    """
    mesh = bpy.data.meshes.new("tomtit_head_mesh")
    obj = bpy.data.objects.new("tomtit_head", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials["Mat_Red"])

    bm = bmesh.new()

    # 1. Main carapace ovoid body (y from -0.88 front to -0.04 rear, overlapping Seg 2)
    t_vals = [0.0, 0.06, 0.16, 0.30, 0.46, 0.64, 0.80, 0.92, 1.0]
    n_seg = 24
    y_start, y_len = -0.88, 0.84
    rings = []

    for idx, t in enumerate(t_vals):
        y = y_start + t * y_len
        z_c = 0.46 + 0.06 * math.sin(t * math.pi * 0.85)
        if idx == 0:
            rings.append([bm.verts.new((0.0, y, z_c - 0.04))])
            continue
        if idx == len(t_vals) - 1:
            rings.append([bm.verts.new((0.0, y, z_c))])
            continue

        # Smooth ovoid radii (stay fuller at rear to nestle into Seg 2)
        prof = math.sin(min(t * 0.82, 0.85) * math.pi) ** 0.48
        rx = 0.310 * (0.55 + 0.45 * math.sin(min(t * 0.82, 0.78) * math.pi)) * (math.sin(min(t * 0.85, 0.88) * math.pi) ** 0.38)
        rz_top = 0.255 * prof
        rz_bot = 0.210 * prof
        ring = []
        for s in range(n_seg):
            ang = (2.0 * math.pi * s) / n_seg
            sin_a, cos_a = math.sin(ang), math.cos(ang)
            x = rx * sin_a
            z = z_c + (rz_top if cos_a >= 0 else rz_bot) * cos_a
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(len(t_vals) - 1):
        r0, r1 = rings[i], rings[i + 1]
        if len(r0) == 1:
            for s in range(n_seg):
                f = bm.faces.new((r0[0], r1[(s + 1) % n_seg], r1[s]))
                f.material_index = 0
        elif len(r1) == 1:
            for s in range(n_seg):
                f = bm.faces.new((r0[s], r0[(s + 1) % n_seg], r1[0]))
                f.material_index = 0
        else:
            for s in range(n_seg):
                s_next = (s + 1) % n_seg
                f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
                f.material_index = 0

    # 2. Two lateral carapace plates (rounded paddle flaps on sides of head)
    for sign in (1.0, -1.0):
        plate_mat = (
            Matrix.Translation((sign * 0.33, -0.58, 0.38))
            @ Euler((math.radians(28.0), sign * math.radians(18.0), sign * math.radians(-26.0)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Scale(0.058, 4, (1, 0, 0))
            @ Matrix.Scale(0.215, 4, (0, 1, 0))
            @ Matrix.Scale(0.115, 4, (0, 0, 1))
        )
        res = bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=10, radius=1.0, matrix=plate_mat)
        for v in res["verts"]:
            for f in v.link_faces:
                f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_eyestalk(side: str, materials: dict) -> bpy.types.Object:
    """Create symmetric eye stalk + red bulb + white sclera + black pupil."""
    sign = 1.0 if side == "L" else -1.0
    name = f"tomtit_eyestalk_{side}"
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    obj.data.materials.append(materials["Mat_Red"])
    obj.data.materials.append(materials["Mat_White"])
    obj.data.materials.append(materials["Mat_Black"])

    bm = bmesh.new()

    # 1. Stalk (red)
    stalk_pts = [
        (sign * 0.095, -0.71, 0.60),
        (sign * 0.120, -0.73, 0.71),
        (sign * 0.135, -0.74, 0.81),
    ]
    loft_tube(bm, stalk_pts, [0.056, 0.050, 0.052], n_seg=14, mat_idx=0)

    # 2. Eye bulb (red sphere)
    bulb_center = Vector((sign * 0.14, -0.74, 0.86))
    mat_bulb = Matrix.Translation(bulb_center) @ Matrix.Scale(0.108, 4)
    res_bulb = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0, matrix=mat_bulb)
    for v in res_bulb["verts"]:
        for f in v.link_faces:
            f.material_index = 0

    # Eye orientation facing forward (-Y) and slightly outward (sign * X)
    eye_rot = Euler((0.0, 0.0, sign * math.radians(-12.0)), "XYZ").to_matrix().to_4x4()

    # 3. White sclera disc hugging front of red bulb
    mat_white = (
        Matrix.Translation(bulb_center + Vector((sign * 0.016, -0.078, 0.0)))
        @ eye_rot
        @ Matrix.Scale(0.074, 4, (1, 0, 0))
        @ Matrix.Scale(0.038, 4, (0, 1, 0))
        @ Matrix.Scale(0.074, 4, (0, 0, 1))
    )
    res_w = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=1.0, matrix=mat_white)
    for v in res_w["verts"]:
        for f in v.link_faces:
            f.material_index = 1

    # 4. Black pupil dome protruding cleanly (+0.005+ beyond white sclera to avoid Z-fighting)
    mat_black = (
        Matrix.Translation(bulb_center + Vector((sign * 0.022, -0.102, 0.0)))
        @ eye_rot
        @ Matrix.Scale(0.044, 4, (1, 0, 0))
        @ Matrix.Scale(0.028, 4, (0, 1, 0))
        @ Matrix.Scale(0.044, 4, (0, 0, 1))
    )
    res_b = bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=10, radius=1.0, matrix=mat_black)
    for v in res_b["verts"]:
        for f in v.link_faces:
            f.material_index = 2

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_antenna(side: str, materials: dict) -> bpy.types.Object:
    """Create symmetric orange curved antenna with rounded thickness."""
    sign = 1.0 if side == "L" else -1.0
    name = f"tomtit_antenna_{side}"
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials["Mat_Orange"])

    bm = bmesh.new()
    pts = [
        (sign * 0.08, -0.80, 0.56),
        (sign * 0.14, -0.90, 0.57),
        (sign * 0.22, -1.02, 0.55),
        (sign * 0.30, -1.14, 0.50),
        (sign * 0.38, -1.25, 0.43),
        (sign * 0.45, -1.35, 0.35),
        (sign * 0.51, -1.43, 0.28),
    ]
    radii = [0.034, 0.031, 0.028, 0.024, 0.020, 0.016, 0.012]
    loft_tube(bm, pts, radii, n_seg=12, mat_idx=0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_claw(side: str, materials: dict) -> bpy.types.Object:
    """
    Create symmetric plump raptorial claw (Deep Red) folded in front,
    resting cleanly on floor Z = 0.
    """
    sign = 1.0 if side == "L" else -1.0
    name = f"tomtit_claw_{side}"
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials["Mat_DeepRed"])

    bm = bmesh.new()
    # Smoothly sampled rounded raptorial claw resting cleanly on Z = 0
    pts = [
        (sign * 0.17, -0.62, 0.35),
        (sign * 0.20, -0.72, 0.28),
        (sign * 0.21, -0.81, 0.21),
        (sign * 0.21, -0.85, 0.145),
        (sign * 0.21, -0.81, 0.130),
        (sign * 0.20, -0.73, 0.128),
        (sign * 0.20, -0.64, 0.155),
        (sign * 0.19, -0.58, 0.205),
        (sign * 0.18, -0.56, 0.265),
    ]
    radii = [0.080, 0.102, 0.122, 0.130, 0.130, 0.125, 0.105, 0.078, 0.048]
    loft_tube(bm, pts, radii, n_seg=18, mat_idx=0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_body_segments(materials: dict) -> bpy.types.Object:
    """
    Create the 5 rainbow abdominal segments (Orange, Yellow, Green, Cyan, Indigo)
    with a Deep Red underside belly core, tapering smoothly toward the tail.
    """
    mesh = bpy.data.meshes.new("tomtit_body_segments_mesh")
    obj = bpy.data.objects.new("tomtit_body_segments", mesh)
    bpy.context.collection.objects.link(obj)

    mat_order = [
        "Mat_Orange",      # 0 - Seg 2
        "Mat_Yellow",      # 1 - Seg 3
        "Mat_Green",       # 2 - Seg 4
        "Mat_CyanBlue",    # 3 - Seg 5
        "Mat_IndigoBlue",  # 4 - Seg 6
        "Mat_DeepRed",     # 5 - Belly underside
    ]
    for m in mat_order:
        obj.data.materials.append(materials[m])

    bm = bmesh.new()

    # Segment centers along Y and Z (gentle downward arch toward tail)
    seg_specs = [
        # (mat_idx, y_start, y_end, z_center, rx, rz_top, rz_bot)
        (0, -0.18,  0.02, 0.45, 0.295, 0.245, 0.195),  # Seg 2: Orange
        (1,  0.00,  0.21, 0.43, 0.285, 0.235, 0.185),  # Seg 3: Yellow
        (2,  0.19,  0.40, 0.40, 0.270, 0.220, 0.175),  # Seg 4: Green
        (3,  0.38,  0.59, 0.36, 0.250, 0.205, 0.165),  # Seg 5: Cyan Blue
        (4,  0.57,  0.77, 0.31, 0.225, 0.185, 0.150),  # Seg 6: Indigo Blue
    ]

    n_seg = 24
    # 5 rings per segment so each segment bulges smoothly and tucks at joints
    u_vals = [0.0, 0.20, 0.50, 0.80, 1.0]
    u_bulge = [0.86, 0.98, 1.02, 0.98, 0.86]

    for mat_idx, y0, y1, zc, rx, rz_t, rz_b in seg_specs:
        rings = []
        for u, b in zip(u_vals, u_bulge):
            y = y0 + u * (y1 - y0)
            ring = []
            for s in range(n_seg):
                ang = (2.0 * math.pi * s) / n_seg
                sin_a, cos_a = math.sin(ang), math.cos(ang)
                x = rx * b * sin_a
                z = zc + (rz_t if cos_a >= 0 else rz_b) * b * cos_a
                ring.append(bm.verts.new((x, y, z)))
            rings.append(ring)

        # Side quads: upper/lateral shell gets rainbow mat_idx, bottom belly gets DeepRed (5)
        for i in range(len(u_vals) - 1):
            r0, r1 = rings[i], rings[i + 1]
            for s in range(n_seg):
                s_next = (s + 1) % n_seg
                ang_mid = (2.0 * math.pi * (s + 0.5)) / n_seg
                # Bottom ~100 degrees (cos < -0.62) is Deep Red underside
                face_mat = 5 if math.cos(ang_mid) < -0.62 else mat_idx
                f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
                f.material_index = face_mat

        # End caps to keep each segment watertight
        c0 = bm.verts.new((0.0, y0 + 0.02, zc))
        c1 = bm.verts.new((0.0, y1 - 0.02, zc))
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            f0 = bm.faces.new((c0, rings[0][s_next], rings[0][s]))
            f0.material_index = 5
            f1 = bm.faces.new((rings[-1][s], rings[-1][s_next], c1))
            f1.material_index = 5

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_legs(side: str, materials: dict) -> bpy.types.Object:
    """Create 5 symmetric walking legs (Deep Red) touching floor Z = 0."""
    sign = 1.0 if side == "L" else -1.0
    name = f"tomtit_legs_{side}"
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials["Mat_DeepRed"])

    bm = bmesh.new()

    # 5 leg anchor positions along Y, with foot tips resting at Z = 0.032 (rad=0.032 -> bottom=0.000)
    leg_anchors = [
        (-0.14, 0.29, 0.23, 0.34),  # (y_root, z_root, x_root, x_foot)
        ( 0.05, 0.28, 0.22, 0.33),
        ( 0.24, 0.26, 0.21, 0.31),
        ( 0.43, 0.23, 0.19, 0.28),
        ( 0.62, 0.19, 0.17, 0.25),
    ]

    for y_r, z_r, x_r, x_f in leg_anchors:
        pts = [
            (sign * x_r,          y_r,        z_r),
            (sign * (x_f + 0.03), y_r + 0.03, z_r * 0.55),
            (sign * x_f,          y_r + 0.08, 0.032),
        ]
        loft_tube(bm, pts, [0.038, 0.034, 0.030], n_seg=10, mat_idx=0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


def create_tail(materials: dict) -> bpy.types.Object:
    """
    Create Seg 7 (Violet) + 5-lobed thick rounded Tail Fan (Telson & Uropods).
    """
    mesh = bpy.data.meshes.new("tomtit_tail_mesh")
    obj = bpy.data.objects.new("tomtit_tail", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(materials["Mat_Violet"])

    bm = bmesh.new()

    # 1. Segment 7 base (Violet)
    n_seg = 22
    u_vals = [0.0, 0.25, 0.55, 0.82, 1.0]
    u_bulge = [0.88, 1.0, 1.02, 0.96, 0.84]
    y0, y1, zc = 0.74, 0.93, 0.26
    rx, rz_t, rz_b = 0.195, 0.160, 0.135

    rings = []
    for u, b in zip(u_vals, u_bulge):
        y = y0 + u * (y1 - y0)
        ring = []
        for s in range(n_seg):
            ang = (2.0 * math.pi * s) / n_seg
            sin_a, cos_a = math.sin(ang), math.cos(ang)
            x = rx * b * sin_a
            z = zc + (rz_t if cos_a >= 0 else rz_b) * b * cos_a
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(len(u_vals) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
            f.material_index = 0

    c0 = bm.verts.new((0.0, y0 + 0.02, zc))
    c1 = bm.verts.new((0.0, y1 - 0.02, zc))
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        bm.faces.new((c0, rings[0][s_next], rings[0][s])).material_index = 0
        bm.faces.new((rings[-1][s], rings[-1][s_next], c1)).material_index = 0

    # 2. 5-lobed Tail Fan (1 center telson + 2 inner + 2 outer uropods)
    # Each lobe is a plump flattened ellipsoid petal with real thickness
    lobe_specs = [
        # (yaw_deg, pitch_deg, len_y, width_x, thick_z, offset_x, offset_y, offset_z)
        (  0.0, -24.0, 0.24, 0.095, 0.052,  0.00, 1.07, 0.19),  # Center telson
        ( 26.0, -22.0, 0.25, 0.100, 0.050,  0.14, 1.06, 0.19),  # Inner L
        (-26.0, -22.0, 0.25, 0.100, 0.050, -0.14, 1.06, 0.19),  # Inner R
        ( 52.0, -18.0, 0.24, 0.095, 0.048,  0.27, 1.01, 0.19),  # Outer L
        (-52.0, -18.0, 0.24, 0.095, 0.048, -0.27, 1.01, 0.19),  # Outer R
    ]

    for yaw, pitch, ly, wx, tz, ox, oy, oz in lobe_specs:
        mat_lobe = (
            Matrix.Translation((ox, oy, oz))
            @ Euler((math.radians(pitch), 0.0, math.radians(-yaw)), "XYZ").to_matrix().to_4x4()
            @ Matrix.Scale(wx, 4, (1, 0, 0))
            @ Matrix.Scale(ly, 4, (0, 1, 0))
            @ Matrix.Scale(tz, 4, (0, 0, 1))
        )
        res = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0, matrix=mat_lobe)
        for v in res["verts"]:
            for f in v.link_faces:
                f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(obj)
    return obj


# ==============================================================================
# 3. ASSEMBLY, STUDIO LIGHTING & EXPORT
# ==============================================================================

def build_tomtit_model() -> tuple:
    """Build complete tomtit hierarchy and return (root, parts)."""
    materials = {
        name: create_material(name, (r, g, b), rough)
        for name, (r, g, b, rough) in COLORS_SRGB.items()
    }

    root = bpy.data.objects.new("tomtit_root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.35
    bpy.context.collection.objects.link(root)

    parts = [
        create_head_and_carapace(materials),
        create_eyestalk("L", materials),
        create_eyestalk("R", materials),
        create_antenna("L", materials),
        create_antenna("R", materials),
        create_claw("L", materials),
        create_claw("R", materials),
        create_body_segments(materials),
        create_legs("L", materials),
        create_legs("R", materials),
        create_tail(materials),
    ]

    for p in parts:
        p.parent = root

    return root, parts


def setup_preview_studio():
    """Add soft studio lighting, ground shadow catcher/plane, and 3/4 camera."""
    world = bpy.data.worlds.new("PreviewWorld")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.93, 0.94, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.energy = 175.0
    key_data.size = 3.0
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    key_obj.location = (-2.6, -2.8, 3.2)
    bpy.context.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 85.0
    fill_data.size = 4.0
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = (3.0, -1.6, 1.6)
    bpy.context.collection.objects.link(fill_obj)

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 90.0
    rim_data.size = 2.5
    rim_obj = bpy.data.objects.new("RimLight", rim_data)
    rim_obj.location = (1.6, 3.2, 2.2)
    bpy.context.collection.objects.link(rim_obj)

    target = bpy.data.objects.new("LightTarget", None)
    target.location = (0.0, 0.0, 0.42)
    bpy.context.collection.objects.link(target)
    for l_obj in (key_obj, fill_obj, rim_obj):
        c = l_obj.constraints.new(type="TRACK_TO")
        c.target = target
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"

    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("PreviewCamera", cam_data)
    cam_obj.location = (-3.15, -3.05, 1.48)
    bpy.context.collection.objects.link(cam_obj)
    c_cam = cam_obj.constraints.new(type="TRACK_TO")
    c_cam.target = target
    c_cam.track_axis = "TRACK_NEGATIVE_Z"
    c_cam.up_axis = "UP_Y"

    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = PREVIEW_PATH

    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            scene.render.engine = engine
            break
        except Exception:
            continue

    scene.view_settings.view_transform = "Standard"


def compute_stats(parts: list):
    """Print triangle count and Y-up bounding box dimensions."""
    total_tris = 0
    min_x = min_y = min_z = 1e9
    max_x = max_y = max_z = -1e9

    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in parts:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        me.calc_loop_triangles()
        total_tris += len(me.loop_triangles)
        mw = obj.matrix_world
        for v in me.vertices:
            co = mw @ v.co
            min_x, max_x = min(min_x, co.x), max(max_x, co.x)
            min_y, max_y = min(min_y, co.y), max(max_y, co.y)
            min_z, max_z = min(min_z, co.z), max(max_z, co.z)
        eval_obj.to_mesh_clear()

    len_z_yup = max_y - min_y
    len_x_yup = max_x - min_x
    len_y_yup = max_z - min_z
    print(f"[STATS] Total triangles: {total_tris}")
    print(f"[STATS] Floor Z_min (should be ~0.0): {min_z:.4f}")
    print(f"[STATS] Y-Up BBox (Z_len, X_width, Y_height): ({len_z_yup:.3f}, {len_x_yup:.3f}, {len_y_yup:.3f})")


def main():
    clear_scene()
    root, parts = build_tomtit_model()
    compute_stats(parts)

    # Export GLB (selected hierarchy only, Y-Up)
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    for p in parts:
        p.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
    )
    print(f"[EXPORT] Saved GLB: {GLB_PATH}")

    # Render preview PNG & save .blend
    setup_preview_studio()
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER] Saved Preview: {PREVIEW_PATH}")

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[SAVE] Saved Blend: {BLEND_PATH}")


if __name__ == "__main__":
    main()
