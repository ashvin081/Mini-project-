"""
MODERN LUXURY VILLA - procedural architectural asset for Blender 4.x / 5.x

Run: Blender > File > New > General > Scripting workspace > Open this file > Run Script.
No add-ons, internet or shell access needed. Units are metres. Front faces -Y, up is +Z.
"""
import bpy
import math
import os
import traceback
import numpy as np

# =====================================================================
# CONFIGURATION
# =====================================================================
WIDTH, DEPTH = 18.0, 15.0            # plan size (supported: 0.9x to 1.2x of default)
FOUNDATION_H = 0.30
GF_SLAB = 0.15                       # ground slab above foundation
GF_HEIGHT, FF_HEIGHT = 3.60, 3.30    # floor to floor / floor to roof top
SLAB_T = 0.25                        # first floor slab
ROOF_T = 0.30
EXT_T, INT_T = 0.20, 0.12            # wall thicknesses
DOOR_W, DOOR_H = 1.50, 2.40          # main entrance
PARAPET_H, RAIL_H = 1.05, 1.10

OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Modern_Luxury_Villa_export")
TEXTURE_SIZE = 1024
EXPORT_BLEND = EXPORT_FBX = EXPORT_GLB = EXPORT_OBJ = True
EXPORT_LOD1 = True                   # merged, no small details, separate GLB
EXPORT_COLLISION = True              # UCX_ boxes, separate FBX
BEVEL = 0.006
PROJECT = "Modern_Luxury_Villa"

# ---- derived levels ----
FFL0 = FOUNDATION_H + GF_SLAB        # ground finished floor
FFL1 = FFL0 + GF_HEIGHT              # first finished floor
ROOF_TOP = FFL1 + FF_HEIGHT
CEIL0, CEIL1 = FFL1 - SLAB_T, ROOF_TOP - ROOF_T
GARAGE_Z = FOUNDATION_H


def X(v):
    return v * WIDTH / 18.0


def Y(v):
    return v * DEPTH / 15.0


E, I = EXT_T / 2, INT_T / 2

# Stair (U-shaped, against the back wall)
N_RISERS = 2 * math.ceil(GF_HEIGHT / 0.36)
RISE = GF_HEIGHT / N_RISERS
GOING = 0.28
TREADS = N_RISERS // 2 - 1
LANDING = 1.20
ST_X0, ST_X1 = X(-1.0), X(1.5)
ST_BACK = Y(7.5) - EXT_T
ST_LAND = ST_BACK - LANDING
ST_FRONT = ST_LAND - TREADS * GOING
FLIGHT_W = (ST_X1 - ST_X0 - 0.10) / 2

REGISTRY = []       # one record per mesh object
COLLECTIONS = {}
MATS = {}
TILE = {}           # texture repeat in metres per material
SCENE = None

COLLECTION_NAMES = [
    "01_FOUNDATION", "02_GROUND_FLOOR", "03_FIRST_FLOOR", "04_EXTERIOR_WALLS",
    "05_INTERIOR_WALLS", "06_COLUMNS_AND_BEAMS", "07_ROOF_AND_TERRACE",
    "08_DOORS_AND_WINDOWS", "09_STAIRCASE", "10_BALCONY", "11_GARAGE",
    "12_FACADE_DETAILS", "13_ARCHITECTURAL_MATERIALS"]


# =====================================================================
# SCENE SETUP
# =====================================================================
def prepare_scene():
    """Never deletes user work: only the startup cube/camera/light or a previous villa."""
    global SCENE
    SCENE = bpy.context.scene
    ours = [o for o in SCENE.objects if o.get("mlv")]
    startup = [o for o in SCENE.objects if o.name in ("Cube", "Camera", "Light")
               and not bpy.data.filepath]
    foreign = [o for o in SCENE.objects if o not in ours and o not in startup]
    if foreign:
        raise RuntimeError("Scene has other objects. Use File > New > General and run again.")
    for o in ours + startup:
        bpy.data.objects.remove(o, do_unlink=True)
    SCENE.unit_settings.system = 'METRIC'
    SCENE.unit_settings.scale_length = 1.0
    for name in COLLECTION_NAMES:
        col = bpy.data.collections.get(name) or bpy.data.collections.new(name)
        if col.name not in SCENE.collection.children:
            SCENE.collection.children.link(col)
        COLLECTIONS[name[:2]] = col


# =====================================================================
# TEXTURES AND PBR MATERIALS (image based, so they survive FBX/GLB export)
# =====================================================================
def noise(n, scale_x, scale_y, seed):
    """Tileable noise: low-pass filtered white noise in frequency space."""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.standard_normal((n, n)))
    fx = np.fft.fftfreq(n) * n
    gx, gy = np.meshgrid(fx, fx)
    f *= np.exp(-((gx / scale_x) ** 2 + (gy / scale_y) ** 2))
    f[0, 0] = 0
    a = np.real(np.fft.ifft2(f))
    return a / (np.abs(a).max() + 1e-9)


def make_image(name, rgb, data, folder):
    n = rgb.shape[0]
    img = bpy.data.images.new(name, n, n, alpha=True)
    if data:
        img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((n, n, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(folder, name + ".png")
    img.file_format = 'PNG'
    img.save()
    img.pack()
    return img


def enable_nodes(block):
    """use_nodes is deprecated in Blender 5.x, where node trees always exist."""
    if block.node_tree is None:
        block.use_nodes = True


def safe_op(op, **kw):
    """Call an exporter, dropping options this Blender version does not know."""
    try:
        known = {p.identifier for p in op.get_rna_type().properties}
    except Exception:
        known = set()
    if known:
        dropped = sorted(set(kw) - known)
        if dropped:
            print("Exporter options not supported here, skipped:", dropped)
        kw = {k: v for k, v in kw.items() if k in known}
    return op(**kw)


def set_input(bsdf, names, value):
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = value
            return


def make_material(key, label, color, rough, metal=0.0, pattern="noise",
                  variation=0.05, bump=1.0, tile=2.0, folder=None):
    mat = bpy.data.materials.new("MLV_" + label)
    enable_nodes(mat)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    set_input(bsdf, ["Base Color"], (*color, 1.0))
    set_input(bsdf, ["Metallic"], metal)
    set_input(bsdf, ["Roughness"], rough)
    set_input(bsdf, ["IOR"], 1.5)
    MATS[key], TILE[key] = mat, tile
    if pattern == "glass":
        set_input(bsdf, ["Transmission Weight", "Transmission"], 0.95)
        return
    n = TEXTURE_SIZE
    fine = noise(n, n / 6, n / 6, len(MATS))
    broad = noise(n, 6, 6, len(MATS) + 50)
    height = 0.6 * fine + 0.4 * broad
    if pattern == "wood":
        height = noise(n, 90, 3, 7) * 0.8 + noise(n, 12, 2, 8) * 0.6
    elif pattern == "brushed":
        height = noise(n, 300, 2, 9)
    elif pattern == "tile":                 # 2 x 2 tiles per repeat
        yy, xx = np.mgrid[0:n, 0:n]
        grout = ((xx % (n // 2)) < 3) | ((yy % (n // 2)) < 3)
        height = np.where(grout, -1.0, 0.15 * fine + 0.3 * broad)
    base = np.array(color)[None, None, :] * (1 + variation * height[..., None] * 2)
    ro = np.clip(rough + 0.08 * broad, 0.03, 1.0)[..., None].repeat(3, axis=2)
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * bump
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * bump
    nrm = np.dstack((-dx, -dy, np.ones_like(dx)))
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    # colour arrays are authored as sRGB values
    maps = [("basecolor", base, False), ("roughness", ro, True), ("normal", nrm * 0.5 + 0.5, True)]
    for suffix, arr, is_data in maps:
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = make_image(f"MLV_{label}_{suffix}", arr, is_data, folder)
        if suffix == "normal":
            nm = nt.nodes.new('ShaderNodeNormalMap')
            nt.links.new(node.outputs['Color'], nm.inputs['Color'])
            nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
        else:
            target = 'Base Color' if suffix == "basecolor" else 'Roughness'
            nt.links.new(node.outputs['Color'], bsdf.inputs[target])


def create_materials(folder):
    f = folder
    make_material("white", "White_Concrete", (0.87, 0.86, 0.83), 0.75, bump=0.8, folder=f)
    make_material("char", "Charcoal_Concrete", (0.20, 0.21, 0.22), 0.70, bump=0.8, folder=f)
    make_material("stone", "Beige_Stone", (0.72, 0.63, 0.50), 0.82, variation=0.12, bump=2.5, folder=f)
    make_material("wood", "Teak_Wood", (0.48, 0.29, 0.15), 0.48, pattern="wood",
                  variation=0.22, folder=f)
    make_material("alu", "Black_Anodized_Alu", (0.07, 0.07, 0.08), 0.35, 0.9,
                  variation=0.02, bump=0.2, folder=f)
    make_material("glass", "Architectural_Glass", (0.82, 0.92, 0.93), 0.03, pattern="glass")
    make_material("tile", "Ceramic_Floor", (0.73, 0.71, 0.67), 0.25, pattern="tile",
                  variation=0.05, tile=2.4, folder=f)
    make_material("plaster", "Interior_Plaster", (0.91, 0.89, 0.85), 0.90, variation=0.02,
                  bump=0.4, folder=f)
    make_material("metal", "Brushed_Metal", (0.70, 0.70, 0.71), 0.30, 1.0, pattern="brushed",
                  variation=0.06, bump=0.3, tile=1.0, folder=f)
    make_material("roof", "Roof_Membrane", (0.30, 0.30, 0.29), 0.92, bump=1.5, folder=f)


# =====================================================================
# MESH HELPERS
# =====================================================================
def box_uv(p, n, s):
    ax = max(range(3), key=lambda i: abs(n[i]))
    u, v = [(p[1], p[2]), (p[0], p[2]), (p[0], p[1])][ax]
    return (u / s, v / s)


def face_normal(pts):
    nx = ny = nz = 0.0
    for a, b in zip(pts, pts[1:] + pts[:1]):
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return (nx, ny, nz)


def new_obj(name, verts, faces, mat, col, boxes=None, detail=False, origin=None,
            parent=None, top_mat=None, collide=False):
    """Create a mesh object with world-scaled box UVs. verts are world coordinates."""
    o = origin or (0.0, 0.0, 0.0)
    me = bpy.data.meshes.new(name)
    me.from_pydata([(v[0] - o[0], v[1] - o[1], v[2] - o[2]) for v in verts], [], faces)
    me.update()
    me.materials.append(MATS.get(mat))
    if top_mat:
        me.materials.append(MATS.get(top_mat))
    uv = me.uv_layers.new(name="UVMap")
    li = 0
    for fi, f in enumerate(faces):
        pts = [verts[i] for i in f]
        n = face_normal(pts)
        m = mat
        if top_mat and n[2] > 0 and abs(n[0]) + abs(n[1]) < 1e-9:
            me.polygons[fi].material_index = 1
            m = top_mat
        for p in pts:
            uv.data[li].uv = box_uv(p, n, TILE.get(m, 2.0))
            li += 1
    ob = bpy.data.objects.new(name, me)
    ob.location = o
    ob["mlv"] = True
    COLLECTIONS[col].objects.link(ob)
    if parent is not None:
        ob.parent = parent[0]
        ob.location = (o[0] - parent[1][0], o[1] - parent[1][1], o[2] - parent[1][2])
    if BEVEL > 0 and not detail and mat != "glass":
        bev = ob.modifiers.new("Bevel", 'BEVEL')
        bev.width, bev.segments, bev.limit_method = BEVEL, 2, 'ANGLE'
        bev.angle_limit = math.radians(40)
        bev.harden_normals = False
        wn = ob.modifiers.new("WeightedNormal", 'WEIGHTED_NORMAL')
        wn.keep_sharp = True
    REGISTRY.append(dict(name=name, verts=verts, faces=faces, mat=mat, obj=ob,
                         boxes=boxes or [], detail=detail, collide=collide))
    return ob


BOX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def boxes_obj(name, boxes, mat, col, **kw):
    """One object made of one or more axis aligned boxes (x0,y0,z0,x1,y1,z1)."""
    verts, faces = [], []
    for x0, y0, z0, x1, y1, z1 in boxes:
        k = len(verts)
        verts += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces += [tuple(i + k for i in f) for f in BOX_FACES]
    return new_obj(name, verts, faces, mat, col, boxes=list(boxes), **kw)


def box(name, x0, x1, y0, y1, z0, z1, mat, col, **kw):
    return boxes_obj(name, [(x0, y0, z0, x1, y1, z1)], mat, col, **kw)


def grid_solid(name, axes, us, vs, filled, w0, w1, mat, col, **kw):
    """Manifold solid from a 2D cell grid extruded between w0 and w1.
    axes: world axis index for (u, v, w). Gives clean openings with no booleans."""
    us = sorted(set(round(a, 4) for a in us))
    vs = sorted(set(round(a, 4) for a in vs))
    nu, nv = len(us) - 1, len(vs) - 1
    grid = [[filled((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2)
             for j in range(nv)] for i in range(nu)]
    verts, index, faces = [], {}, []
    # an odd axis permutation mirrors the solid, so the winding must flip
    flip = tuple(axes) in ((0, 2, 1), (1, 0, 2), (2, 1, 0))

    def vid(u, v, w):
        key = (u, v, w)
        if key not in index:
            p = [0.0, 0.0, 0.0]
            p[axes[0]], p[axes[1]], p[axes[2]] = u, v, w
            index[key] = len(verts)
            verts.append(tuple(p))
        return index[key]

    def quad(*c):
        ids = [vid(*p) for p in c]
        faces.append(tuple(reversed(ids)) if flip else tuple(ids))

    def has(i, j):
        return 0 <= i < nu and 0 <= j < nv and grid[i][j]

    boxes = []
    for i in range(nu):
        for j in range(nv):
            if not grid[i][j]:
                continue
            a, b, c, d = us[i], us[i + 1], vs[j], vs[j + 1]
            quad((a, c, w1), (b, c, w1), (b, d, w1), (a, d, w1))
            quad((a, c, w0), (a, d, w0), (b, d, w0), (b, c, w0))
            if not has(i - 1, j):
                quad((a, c, w0), (a, c, w1), (a, d, w1), (a, d, w0))
            if not has(i + 1, j):
                quad((b, c, w0), (b, d, w0), (b, d, w1), (b, c, w1))
            if not has(i, j - 1):
                quad((a, c, w0), (b, c, w0), (b, c, w1), (a, c, w1))
            if not has(i, j + 1):
                quad((a, d, w0), (a, d, w1), (b, d, w1), (b, d, w0))
            p, q = [0, 0, 0], [0, 0, 0]
            p[axes[0]], p[axes[1]], p[axes[2]] = a, c, w0
            q[axes[0]], q[axes[1]], q[axes[2]] = b, d, w1
            boxes.append((*p, *q))
    return new_obj(name, verts, faces, mat, col, boxes=boxes, **kw)


def region_solid(name, rects, holes, z0, z1, mat, col, **kw):
    """Horizontal slab from rectangles (x0,x1,y0,y1) minus holes."""
    def inside(r, x, y):
        return r[0] < x < r[1] and r[2] < y < r[3]
    xs = [v for r in rects + holes for v in r[:2]]
    ys = [v for r in rects + holes for v in r[2:]]
    return grid_solid(name, (0, 1, 2), xs, ys,
                      lambda x, y: any(inside(r, x, y) for r in rects)
                      and not any(inside(h, x, y) for h in holes),
                      z0, z1, mat, col, **kw)


def ring(name, rects, t, z0, z1, mat, col, grow=0.0, **kw):
    """Parapet / coping following the outline of a union of rectangles."""
    def inside(x, y):
        return any(r[0] < x < r[1] and r[2] < y < r[3] for r in rects)
    offs = (-grow, 0, t)
    xs = [v for r in rects for e in r[:2] for d in offs for v in (e - d, e + d)]
    ys = [v for r in rects for e in r[2:] for d in offs for v in (e - d, e + d)]
    around = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]

    def filled(x, y):
        near_in = any(inside(x + a * grow, y + b * grow) for a, b in around)
        deep = all(inside(x + a * t, y + b * t) for a, b in around)
        return near_in and not deep
    return grid_solid(name, (0, 1, 2), xs, ys, filled, z0, z1, mat, col, **kw)


def bar(name, p0, p1, w, h, mat, col, **kw):
    """Rectangular bar between two points (handrails, sloped members)."""
    d = [p1[i] - p0[i] for i in range(3)]
    ln = math.sqrt(sum(a * a for a in d))
    d = [a / ln for a in d]
    ref = (0, 0, 1) if abs(d[2]) < 0.99 else (0, 1, 0)

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    s = cross(d, ref)
    sl = math.sqrt(sum(a * a for a in s))
    s = [a / sl for a in s]
    t = cross(s, d)
    verts = []
    for p in (p0, p1):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            verts.append(tuple(p[i] + s[i] * a * w / 2 + t[i] * b * h / 2 for i in range(3)))
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return new_obj(name, verts, [tuple(reversed(f)) for f in faces], mat, col, **kw)


def disc(name, cx, cy, z0, z1, r, mat, col, seg=16, detail=True):
    verts = [(cx + r * math.cos(2 * math.pi * i / seg), cy + r * math.sin(2 * math.pi * i / seg), z)
             for z in (z0, z1) for i in range(seg)]
    faces = [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))]
    faces += [(i, (i + 1) % seg, (i + 1) % seg + seg, i + seg) for i in range(seg)]
    return new_obj(name, verts, faces, mat, col, detail=detail)


def empty(name, col, loc):
    ob = bpy.data.objects.new(name, None)
    ob.location = loc
    ob.empty_display_size = 0.2
    ob["mlv"] = True
    COLLECTIONS[col].objects.link(ob)
    return (ob, loc)


# =====================================================================
# DOORS AND WINDOWS
# =====================================================================
def ubox(axis, c, u0, u1, n0, n1, z0, z1):
    """Box in wall-local coordinates: u along wall, n across it (offset from centreline c)."""
    if axis == 'x':
        return (u0, c + n0, z0, u1, c + n1, z1)
    return (c + n0, u0, z0, c + n1, u1, z1)


def window(name, axis, c, u0, u1, z0, z1, door=False):
    """Frame, sliding sashes on two tracks, glass, handles and mullions."""
    root = empty(name, "08", ((u0 + u1) / 2, c, z0) if axis == 'x' else (c, (u0 + u1) / 2, z0))
    f, col = 0.06, "08"

    def part(suffix, boxes, mat, **kw):
        boxes_obj(f"{name}_{suffix}", boxes, mat, col, parent=root, **kw)

    axes = (0, 2, 1) if axis == 'x' else (1, 2, 0)
    grid_solid(f"{name}_Frame", axes, [u0, u0 + f, u1 - f, u1], [z0, z0 + f, z1 - f, z1],
               lambda u, z: not (u0 + f < u < u1 - f and z0 + f < z < z1 - f),
               c - 0.07, c + 0.07, "alu", col, parent=root)
    panels = max(2 if door else 1, round((u1 - u0) / 1.4))
    pw = (u1 - u0 - 2 * f) / panels
    s = 0.045
    for k in range(panels):
        a, b = u0 + f + k * pw, u0 + f + (k + 1) * pw
        track = -0.028 if k % 2 == 0 else 0.028
        za, zb = z0 + f, z1 - f
        n0, n1 = track - 0.022, track + 0.022
        part(f"Sash{k + 1}", [ubox(axis, c, a, a + s, n0, n1, za, zb),
                              ubox(axis, c, b - s, b, n0, n1, za, zb),
                              ubox(axis, c, a + s, b - s, n0, n1, za, za + s),
                              ubox(axis, c, a + s, b - s, n0, n1, zb - s, zb)], "alu", detail=True)
        part(f"Glass{k + 1}", [ubox(axis, c, a + s, b - s, track - 0.006, track + 0.006,
                                    za + s, zb - s)], "glass")
        if door and z0 + 1.2 < z1:
            hu = b - s / 2
            part(f"Handle{k + 1}", [ubox(axis, c, hu - 0.012, hu + 0.012, n1, n1 + 0.035,
                                         z0 + 0.90, z0 + 1.20)], "metal", detail=True)


def door(name, axis, c, u0, u1, z0, z1, mat="wood"):
    """Frame plus leaf with its origin on the hinge so it can be rotated open."""
    f = 0.05
    axes = (0, 2, 1) if axis == 'x' else (1, 2, 0)
    grid_solid(f"{name}_Frame", axes, [u0, u0 + f, u1 - f, u1], [z0, z1 - f, z1],
               lambda u, z: not (u0 + f < u < u1 - f and z < z1 - f),
               c - 0.08, c + 0.08, "alu", "08")
    hinge = (u0 + f, c, z0) if axis == 'x' else (c, u0 + f, z0)
    leaf = boxes_obj(f"{name}_Leaf", [ubox(axis, c, u0 + f, u1 - f, -0.025, 0.025,
                                           z0 + 0.01, z1 - f)], mat, "08", origin=hinge)
    hu = u1 - f - 0.12
    parts = []
    for side in (-1, 1):
        n0, n1 = sorted((side * 0.025, side * 0.075))
        parts.append(ubox(axis, c, hu - 0.015, hu + 0.015, n0, n1, z0 + 1.00, z0 + 1.04))
        m0, m1 = sorted((side * 0.075, side * 0.095))
        parts.append(ubox(axis, c, hu - 0.13, hu + 0.015, m0, m1, z0 + 1.00, z0 + 1.04))
    boxes_obj(f"{name}_Handle", parts, "metal", "08", detail=True, parent=(leaf, hinge))


def garage_door(name, c, u0, u1, z0, z1):
    root = empty(name, "11", ((u0 + u1) / 2, c, z0))
    grid_solid(f"{name}_Frame", (0, 2, 1), [u0, u0 + 0.08, u1 - 0.08, u1], [z0, z1 - 0.08, z1],
               lambda u, z: not (u0 + 0.08 < u < u1 - 0.08 and z < z1 - 0.08),
               c - 0.11, c + 0.11, "alu", "11", parent=root)
    n = 5
    h = (z1 - 0.08 - z0) / n
    for k in range(n):
        box(f"{name}_Panel{k + 1}", u0 + 0.08, u1 - 0.08, c - 0.03, c + 0.03,
            z0 + k * h + 0.006, z0 + (k + 1) * h - 0.006, "char", "11", parent=root)
    for side, u in (("L", u0 + 0.10), ("R", u1 - 0.14)):
        box(f"{name}_Track_{side}", u, u + 0.04, c + 0.035, c + 0.09, z0, z1 - 0.08,
            "metal", "11", parent=root, detail=True)


# =====================================================================
# WALLS (openings, fills, cladding, skirting, thresholds)
# =====================================================================
WALLS = []


def wall(name, axis, c, a, b, z0, z1, t, openings=(), clad=None, inner=None):
    """openings: (u0, u1, sill, head, kind) with sill/head above z0.
    clad: (material, side +1/-1). inner: side(s) that get skirting."""
    WALLS.append(dict(name=name, axis=axis, c=c, a=a, b=b, z0=z0, z1=z1, t=t,
                      openings=list(openings), clad=clad, inner=inner or ()))


def build_walls():
    footprints = [ubox(w['axis'], w['c'], w['a'], w['b'], -w['t'] / 2, w['t'] / 2,
                       w['z0'], w['z1']) for w in WALLS]
    for wi, w in enumerate(WALLS):
        axis, c, a, b, z0, z1, t = (w[k] for k in ('axis', 'c', 'a', 'b', 'z0', 'z1', 't'))
        ops = [(u0, u1, z0 + s, z0 + h, kind) for u0, u1, s, h, kind in w['openings']]
        us = [a, b] + [v for o in ops for v in o[:2]]
        zs = [z0, z1] + [v for o in ops for v in o[2:4]]
        exterior = t >= EXT_T - 1e-6
        axes = (0, 2, 1) if axis == 'x' else (1, 2, 0)

        def filled(u, z, ops=ops):
            return not any(o[0] < u < o[1] and o[2] < z < o[3] for o in ops)

        grid_solid(w['name'], axes, us, zs, filled, c - t / 2, c + t / 2,
                   "white" if exterior else "plaster", "04" if exterior else "05", collide=True)

        for k, (u0, u1, s, h, kind) in enumerate(ops):
            tag = f"{w['name']}_{kind}{k + 1}"
            if kind == "window":
                window("Window_" + tag, axis, c, u0, u1, s, h)
            elif kind == "slider":
                window("SlidingDoor_" + tag, axis, c, u0, u1, s, h, door=True)
            elif kind in ("door", "maindoor"):
                door("Door_" + tag, axis, c, u0, u1, s, h, "wood")
            elif kind == "garage":
                garage_door("GarageDoor_" + tag, c, u0, u1, s, h)
            if kind in ("door", "maindoor", "arch"):
                boxes_obj("Threshold_" + tag, [ubox(axis, c, u0 + 0.05, u1 - 0.05, -t / 2, t / 2,
                                                    s, s + 0.008)], "stone",
                          "02" if z0 < FFL1 else "03", detail=True)

        if w['clad']:
            clad_wall(w, ops, filled)
        for side in w['inner']:
            skirting(w, wi, side, ops, footprints)


def clad_wall(w, ops, filled):
    """Running-bond stone or vertical timber panels with 8 mm open joints."""
    mat, side = w['clad']
    pw, ph = (0.90, 0.45) if mat == "stone" else (0.18, 3.0)
    if mat == "char":
        pw, ph = 1.2, 1.5
    face = side * w['t'] / 2
    n0, n1 = sorted((face, face + side * 0.03))
    boxes, z, row = [], w['z0'], 0
    while z < w['z1'] - 0.01:
        zt = min(z + ph, w['z1'])
        u = w['a'] - (pw / 2 if row % 2 and mat == "stone" else 0)
        while u < w['b'] - 0.01:
            ua, ub = max(u, w['a']), min(u + pw, w['b'])
            cu = sorted({ua, ub} | {v for o in ops for v in o[:2] if ua < v < ub})
            cz = sorted({z, zt} | {v for o in ops for v in o[2:4] if z < v < zt})
            for p, q in zip(cu, cu[1:]):
                for r, s in zip(cz, cz[1:]):
                    if filled((p + q) / 2, (r + s) / 2) and q - p > 0.03 and s - r > 0.03:
                        boxes.append(ubox(w['axis'], w['c'], p + 0.004, q - 0.004, n0, n1,
                                          r + 0.004, s - 0.004))
            u += pw
        z, row = zt, row + 1
    boxes_obj(f"Cladding_{w['name']}", boxes, mat, "12", detail=False)


def skirting(w, wi, side, ops, footprints):
    """Baseboards, clipped around doors and crossing walls."""
    axis, c, t = w['axis'], w['c'], w['t']
    face = side * t / 2
    n0, n1 = sorted((face, face + side * 0.012))
    z = max(w['z0'], FFL0)                  # garage walls start below the house floor
    cuts = [(o[0], o[1]) for o in ops if o[2] < z + 0.1]
    strip = ubox(axis, c, w['a'], w['b'], n0, n1, z, z + 0.08)
    for j, f in enumerate(footprints):
        if j != wi and all(strip[k] < f[k + 3] - 1e-5 and f[k] < strip[k + 3] - 1e-5
                           for k in range(3)):
            k = 0 if axis == 'x' else 1
            cuts.append((f[k], f[k + 3]))
    u, boxes = w['a'], []
    for p, q in sorted(cuts) + [(w['b'], w['b'])]:
        if p - u > 0.05:
            boxes.append(ubox(axis, c, u, min(p, w['b']), n0, n1, z, z + 0.08))
        u = max(u, q)
    if boxes:
        boxes_obj(f"Skirting_{w['name']}_{'P' if side > 0 else 'N'}", boxes, "white",
                  "12", detail=True)
        footprints.extend(boxes)            # later strips stop against this one


# =====================================================================
# LAYOUT
# =====================================================================
def define_walls():
    front, back = -Y(7.5) + E, Y(7.5) - E
    left, right = -X(9) + E, X(9) - E
    porch_y = Y(-5.5)
    gx = X(3) + E                       # garage / foyer party wall centreline
    gback = Y(-1.0)
    mx = DOOR_W / 2 + 0.05              # main door half opening incl. frame
    mc = X(1.3)
    mtop = DOOR_H + 0.05
    g = FFL0

    # ---------------- ground floor exterior ----------------
    wall("GF_Front_Living", 'x', front, -X(9), 0.0, g, CEIL0, EXT_T,
         [(X(-8.3), X(-0.8), 0.0, 2.9, "slider")], inner=(1,))
    wall("GF_Porch_Side", 'y', -E, front + E, porch_y + E, g, CEIL0, EXT_T, inner=(-1,))
    wall("GF_Porch_Entrance", 'x', porch_y, 0.0, X(3), g, CEIL0, EXT_T,
         [(mc - mx, mc + mx, 0.0, mtop, "maindoor"),
          (X(2.35), X(2.80), 0.0, mtop, "window")], clad=("wood", -1), inner=(1,))
    wall("GF_Back", 'x', back, -X(9), X(9), g, CEIL0, EXT_T,
         [(X(-7.8), X(-5.2), 1.1, 2.4, "window"), (X(-3.6), X(-1.5), 0.0, 2.4, "slider"),
          (X(-0.6), X(1.1), 2.3, 3.0, "window"), (X(2.2), X(3.4), 1.6, 2.4, "window"),
          (X(5.2), X(7.8), 0.9, 2.5, "window")], inner=(-1,))
    wall("GF_Left", 'y', left, front + E, back - E, g, CEIL0, EXT_T,
         [(Y(-5.5), Y(-3.0), 0.6, 2.8, "window"), (Y(0.0), Y(2.8), 0.6, 2.8, "window"),
          (Y(4.6), Y(6.4), 1.1, 2.4, "window")], clad=("char", -1), inner=(1,))
    wall("GF_Right_House", 'y', right, gback + E, back - E, g, CEIL0, EXT_T,
         [(Y(3.8), Y(6.2), 0.9, 2.5, "window")], clad=("stone", 1), inner=(-1,))
    # ---------------- garage ----------------
    wall("Garage_Front", 'x', front, gx + E, X(9), GARAGE_Z, CEIL0, EXT_T,
         [(X(3.6), X(8.4), 0.0, 2.75, "garage")], clad=("stone", -1))
    wall("Garage_Right", 'y', right, front + E, gback - E, GARAGE_Z, CEIL0, EXT_T,
         clad=("stone", 1))
    wall("Garage_Left", 'y', gx, front - E, gback + E, GARAGE_Z, CEIL0, EXT_T)
    wall("Garage_Rear", 'x', gback, gx + E, X(9), GARAGE_Z, CEIL0, EXT_T,
         [(X(5.0), X(6.0), FFL0 - GARAGE_Z, FFL0 - GARAGE_Z + 2.15, "door")], inner=(1,))

    # ---------------- ground floor partitions ----------------
    def part(name, axis, c, a, b, ops=(), floor=g, top=CEIL0):
        # no skirting on the faces that touch the stair flights
        sides = (-1,) if "Stair_Left" in name else (1,) if "Stair_Right" in name else (1, -1)
        wall(name, axis, c, a, b, floor, top, INT_T, ops, inner=sides)

    def dr(u, kind="door"):
        return (u, u + 1.0, 0.0, 2.15, kind)

    part("GF_Living_Foyer", 'y', -I, porch_y + E, gback - I, [(Y(-4.4), Y(-2.2), 0, 2.7, "arch")])
    part("GF_Foyer_Hall", 'x', gback, -INT_T, gx - E, [(X(0.4), X(2.4), 0, 2.7, "arch")])
    part("GF_Kitchen_Hall", 'y', X(-4), Y(3.5), back - E, [(Y(4.0), Y(5.8), 0, 2.4, "arch")])
    part("GF_Stair_Left", 'y', ST_X0 - I, ST_FRONT, back - E)
    part("GF_Stair_Right", 'y', ST_X1 + I, ST_FRONT, back - E)
    part("GF_Bath_Front", 'x', Y(4.5), ST_X1 + INT_T, X(4) - I, [dr(X(2.3))])
    part("GF_Guest_Side", 'y', X(4), Y(2.5) + I, back - E, [dr(Y(2.9))])
    part("GF_Guest_Front", 'x', Y(2.5), X(4) - I, right - E)
    part("GF_Utility_Side", 'y', X(4), gback + E, Y(2.5) - I, [dr(Y(0.3))])

    # ---------------- first floor exterior ----------------
    h, t1 = FFL1, CEIL1
    ff = Y(-5.8)
    tx = X(3) + E                        # terrace side wall
    wall("FF_Front", 'x', ff, -X(9), tx + E, h, t1, EXT_T,
         [(left + E, X(-3.2), 0.0, 2.6, "slider"), (X(-1.9), X(2.5), 0.0, 2.6, "slider")],
         inner=(1,))
    wall("FF_Terrace_Side", 'y', tx, ff + E, gback - E, h, t1, EXT_T,
         [(Y(-4.8), Y(-2.0), 0.0, 2.6, "slider")], clad=("wood", 1), inner=(-1,))
    wall("FF_Terrace_Rear", 'x', gback, tx - E, X(9), h, t1, EXT_T,
         [(X(5.0), X(7.4), 0.0, 2.5, "slider")], inner=(1,))
    wall("FF_Right", 'y', right, gback + E, back - E, h, t1, EXT_T,
         [(Y(-0.2), Y(1.8), 0.9, 2.4, "window"), (Y(3.8), Y(6.2), 0.9, 2.4, "window")],
         clad=("char", 1), inner=(-1,))
    wall("FF_Back", 'x', back, -X(9), X(9), h, t1, EXT_T,
         [(X(-7.6), X(-5.2), 0.9, 2.4, "window"), (X(-3.2), X(-2.0), 1.6, 2.3, "window"),
          (X(-0.4), X(0.9), 0.6, 2.5, "window"), (X(2.2), X(3.4), 1.6, 2.3, "window"),
          (X(5.2), X(7.8), 0.9, 2.4, "window")], inner=(-1,))
    wall("FF_Left", 'y', left, ff + E, back - E, h, t1, EXT_T,
         [(ff + E, Y(-3.8), 0.6, 2.6, "window"),       # corner window return
          (Y(0.2), Y(1.4), 1.5, 2.4, "window"), (Y(4.0), Y(6.2), 0.9, 2.4, "window")],
         inner=(1,))

    # ---------------- first floor partitions ----------------
    def up(name, axis, c, a, b, ops=()):
        part(name, axis, c, a, b, ops, floor=h, top=t1)

    up("FF_Master_Lounge", 'y', X(-2.5), ff + E, Y(-1) - I, [dr(Y(-2.5))])
    up("FF_Master_Rear", 'x', Y(-1), left + E, X(-2.5) + I, [dr(X(-7.8))])
    up("FF_Ensuite_Side", 'y', X(-5.5), Y(-1) + I, Y(2.5) - I)
    up("FF_Bed2_Front", 'x', Y(2.5), left + E, X(-4) + I)
    up("FF_Bed2_Side", 'y', X(-4), Y(2.5) + I, back - E, [dr(Y(2.9))])
    up("FF_Bath3_Front", 'x', Y(4.5), X(-4) + I, ST_X0 - INT_T, [dr(X(-3.0))])
    up("FF_Stair_Left", 'y', ST_X0 - I, ST_FRONT, back - E)
    up("FF_Stair_Right", 'y', ST_X1 + I, ST_FRONT, back - E)
    up("FF_Bath2_Front", 'x', Y(4.5), ST_X1 + INT_T, X(4) - I, [dr(X(2.3))])
    up("FF_Bed3_Side", 'y', X(4), Y(2.5) + I, back - E, [dr(Y(2.9))])
    up("FF_Bed3_Front", 'x', Y(2.5), X(4) - I, right - E)
    up("FF_Study_Side", 'y', X(4), gback + E, Y(2.5) - I, [dr(Y(0.3))])


# =====================================================================
# STRUCTURE
# =====================================================================
def build_slabs():
    x9, y75 = X(9), Y(7.5)
    garage = (X(3), x9, -y75, Y(-1) + E)
    porch = (0.0, X(3), -y75, Y(-5.5) - E)
    full = [(-x9, x9, -y75, y75)]
    region_solid("Foundation", full, [porch], 0.0, FOUNDATION_H, "char", "01", collide=True)
    region_solid("GroundFloor_Slab", full, [porch, garage], FOUNDATION_H, FFL0, "char", "02",
                 top_mat="tile", collide=True)
    for k in range(3):     # entrance steps
        box(f"Entrance_Step_{k + 1}", 0.0, X(3), -y75 + 0.35 * k, Y(-5.5) - E,
            FFL0 / 3 * k, FFL0 / 3 * (k + 1), "stone", "02", collide=True)
    ff_rects = [(-x9, x9, Y(-5.8) - E, y75), (X(3), x9, -y75, Y(-5.8) - E)]
    void = (ST_X0, ST_X1, ST_FRONT, ST_BACK)
    region_solid("FirstFloor_Slab", ff_rects, [void], CEIL0, FFL1, "white", "03",
                 top_mat="tile", collide=True)


def build_stair():
    for flight, (xa, base, start, sign) in enumerate((
            (ST_X0, FFL0, ST_FRONT, 1), (ST_X1 - FLIGHT_W, FFL0 + GF_HEIGHT / 2, ST_LAND, -1))):
        xb = xa + FLIGHT_W
        label = "A" if flight == 0 else "B"
        inner_x = xb - 0.05 if flight == 0 else xa + 0.05
        for i in range(TREADS):
            y0, y1 = sorted((start + sign * i * GOING, start + sign * (i + 1) * GOING))
            top = base + (i + 1) * RISE
            box(f"Stair_{label}_Step_{i + 1:02d}", xa, xb, y0, y1, max(base, top - 0.22),
                top - 0.04, "white", "09", collide=True)
            box(f"Stair_{label}_Tread_{i + 1:02d}", xa, xb, y0, y1, top - 0.04, top,
                "wood", "09")
            yc = (y0 + y1) / 2
            box(f"Stair_{label}_Baluster_{i + 1:02d}", inner_x - 0.012, inner_x + 0.012,
                yc - 0.012, yc + 0.012, top, top + 0.90, "metal", "09", detail=True)
        # central stringer, kept below the underside of every step
        slope, depth, mid = RISE / GOING, 0.18, (xa + xb) / 2
        run = TREADS * GOING
        d0, d1 = 0.22 / slope, (0.22 + depth) / slope
        prof = [(d0, base), (d1, base), (run, base - 0.22 + run * slope - depth),
                (run, base - 0.22 + run * slope)]
        verts = [(mid + s * 0.10, start + sign * d, z) for s in (-1, 1) for d, z in prof]
        faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        if sign > 0:
            faces = [tuple(reversed(f)) for f in faces]
        new_obj(f"Stair_{label}_Stringer", verts, faces, "char", "09")
        y_a, y_b = start + sign * GOING / 2, start + sign * (TREADS - 0.5) * GOING
        bar(f"Stair_{label}_Handrail", (inner_x, y_a, base + RISE + 0.92),
            (inner_x, y_b, base + TREADS * RISE + 0.92), 0.05, 0.045, "wood", "09")
    mid_z = FFL0 + GF_HEIGHT / 2
    box("Stair_Landing", ST_X0, ST_X1, ST_LAND, ST_BACK, mid_z - 0.18, mid_z - 0.04,
        "white", "09", collide=True)
    box("Stair_Landing_Finish", ST_X0, ST_X1, ST_LAND, ST_BACK, mid_z - 0.04, mid_z, "wood", "09")
    # guard at the first floor void edge above flight A
    y = ST_FRONT - 0.05
    x1 = ST_X0 + FLIGHT_W
    box("Stair_Guard_Glass", ST_X0 + 0.02, x1 - 0.02, y - 0.008, y + 0.008,
        FFL1 + 0.06, FFL1 + 1.0, "glass", "09")
    box("Stair_Guard_Shoe", ST_X0, x1, y - 0.03, y + 0.03, FFL1, FFL1 + 0.06, "metal", "09")
    box("Stair_Guard_Rail", ST_X0, x1, y - 0.03, y + 0.03, FFL1 + 1.0, FFL1 + 1.05,
        "wood", "09")


def railing(name, p0, p1, z):
    """Glass guard between two plan points (axis aligned), with posts and base plates."""
    axis = 0 if abs(p1[0] - p0[0]) > abs(p1[1] - p0[1]) else 1
    a, b = sorted((p0[axis], p1[axis]))
    c = p0[1 - axis]
    ax = 'x' if axis == 0 else 'y'
    n = max(1, math.ceil((b - a) / 1.4))
    step = (b - a - 0.05) / n
    for i in range(n + 1):
        u = a + i * step
        boxes_obj(f"{name}_Post_{i + 1:02d}", [ubox(ax, c, u, u + 0.05, -0.025, 0.025,
                                                    z + 0.012, z + RAIL_H - 0.05)], "alu", "10")
        boxes_obj(f"{name}_BasePlate_{i + 1:02d}", [ubox(ax, c, u - 0.02, u + 0.07, -0.045, 0.045,
                                                         z, z + 0.012)], "metal", "10", detail=True)
        for k, du in enumerate((-0.005, 0.055)):
            x, y = (u + du, c + 0.033) if axis == 0 else (c + 0.033, u + du)
            disc(f"{name}_Bolt_{i + 1:02d}_{k}", x, y, z + 0.012, z + 0.02, 0.008, "metal", "10", 8)
    for i in range(n):
        u = a + i * step
        boxes_obj(f"{name}_Glass_{i + 1:02d}", [ubox(ax, c, u + 0.06, u + step - 0.01,
                                                     -0.008, 0.008, z + 0.10, z + RAIL_H - 0.10)],
                  "glass", "10")
    boxes_obj(f"{name}_Handrail", [ubox(ax, c, a, b, -0.035, 0.035, z + RAIL_H - 0.05,
                                        z + RAIL_H)], "alu", "10")


def build_balcony_and_terrace():
    edge, ff = Y(-7.9), Y(-5.8) - E
    box("Balcony_Slab", -X(9), X(3), edge, ff, CEIL0, FFL1, "white", "10",
        top_mat="tile", collide=True)
    railing("Balcony_Rail_Front", (-X(9) + 0.02, edge + 0.06), (X(3) - 0.02, edge + 0.06), FFL1)
    railing("Balcony_Rail_Left", (-X(9) + 0.05, edge + 0.14), (-X(9) + 0.05, Y(-7.0) - 0.02), FFL1)
    railing("Balcony_Rail_Right", (X(3) - 0.07, edge + 0.14), (X(3) - 0.07, ff - 0.02), FFL1)
    box("Balcony_SideBlade", -X(9), -X(9) + 0.20, Y(-7.0), ff, FFL1, CEIL1, "char", "12")
    # terrace parapet with coping
    z = FFL1 + PARAPET_H
    x0, x1, y0, y1 = X(3), X(9), -Y(7.5), Y(-1) - E
    t = 0.15
    runs = [("Front", x0, x1, y0, y0 + t), ("Right", x1 - t, x1, y0 + t, y1),
            ("Left", x0, x0 + t, y0 + t, ff)]
    for nm, a, b, c, d in runs:
        box(f"Terrace_Parapet_{nm}", a, b, c, d, FFL1, z, "white", "07", collide=True)
        box(f"Terrace_Coping_{nm}", a, b, c, d, z, z + 0.05, "char", "07")


def build_columns_and_beams():
    edge = Y(-7.9)
    under = CEIL0 - 0.25
    for i, x in enumerate((-X(9) + 0.2, X(0) + 0.12)):
        y = edge + 0.13
        box(f"Column_{i + 1}_Footing", x - 0.16, x + 0.16, y - 0.12, y + 0.16, 0.0, 0.10,
            "char", "06", collide=True)
        box(f"Column_{i + 1}_Shaft", x - 0.10, x + 0.10, y - 0.10, y + 0.10, 0.10, under - 0.04,
            "stone", "06", collide=True)
        box(f"Column_{i + 1}_Cap", x - 0.12, x + 0.12, y - 0.12, y + 0.12, under - 0.04, under,
            "metal", "06")
    box("Beam_Balcony_Edge", -X(9), X(3), edge, edge + 0.25, under, CEIL0, "char", "06",
        collide=True)
    box("Beam_Living", -X(9) + EXT_T, -INT_T, Y(-4.0) - 0.12, Y(-4.0) + 0.12, CEIL0 - 0.30,
        CEIL0, "white", "06", collide=True)


def build_roof():
    rects = [(-X(9.3), X(3.4), Y(-7.0), Y(7.8)), (X(3.4), X(9.3), Y(-1) - E, Y(7.8))]
    region_solid("Roof_Slab", rects, [], CEIL1, ROOF_TOP, "white", "07", collide=True)
    ring("Roof_Parapet", rects, 0.18, ROOF_TOP, ROOF_TOP + 0.55, "white", "07", collide=True)
    ring("Roof_Coping", rects, 0.20, ROOF_TOP + 0.55, ROOF_TOP + 0.60, "char", "07", grow=0.03)
    inner = [(-X(9.3) + 0.18, X(3.4) - 0.18, Y(-7.0) + 0.18, Y(7.8) - 0.18),
             (X(3.4), X(9.3) - 0.18, Y(-1) - E + 0.18, Y(7.8) - 0.18),
             (X(3.4) - 0.18, X(3.4), Y(-1) - E + 0.18, Y(7.8) - 0.18)]
    region_solid("Roof_Membrane", inner, [], ROOF_TOP, ROOF_TOP + 0.012, "roof", "07")
    # fixed ladder: terrace to roof
    y = Y(-1) - E - 0.17
    for k, x in enumerate((X(8.15), X(8.60))):
        box(f"RoofLadder_Rail_{k + 1}", x, x + 0.04, y - 0.02, y + 0.02, FFL1,
            ROOF_TOP + 1.1, "metal", "07")
        for j, z in enumerate((FFL1 + 0.8, FFL1 + 2.4)):
            box(f"RoofLadder_Bracket_{k + 1}_{j + 1}", x, x + 0.04, y + 0.02, Y(-1) - E,
                z, z + 0.04, "metal", "07", detail=True)
    for j in range(int((ROOF_TOP - FFL1) / 0.3)):
        z = FFL1 + 0.3 * (j + 1)
        box(f"RoofLadder_Rung_{j + 1:02d}", X(8.15) + 0.04, X(8.60), y - 0.015, y + 0.015,
            z - 0.015, z + 0.015, "metal", "07", detail=True)


def build_pergola():
    x_wall = X(3) + EXT_T + 0.035
    x_post = X(8.6)
    top = FFL1 + 2.75
    ys = (Y(-4.6), Y(-1.7))
    for i, y in enumerate(ys):
        box(f"Pergola_Post_{i + 1}", x_post - 0.06, x_post + 0.06, y - 0.06, y + 0.06, FFL1,
            top, "alu", "07", collide=True)
        box(f"Pergola_Beam_{i + 1}", x_wall, x_post + 0.20, y - 0.05, y + 0.05, top,
            top + 0.14, "alu", "07")
    n = 18
    for i in range(n):
        x = x_wall + 0.1 + i * (x_post - x_wall - 0.1) / (n - 1)
        box(f"Pergola_Louvre_{i + 1:02d}", x - 0.025, x + 0.025, ys[0] - 0.2, ys[1] + 0.09,
            top + 0.14, top + 0.19, "wood", "07")


def build_facade_details():
    # horizontal sun shade over the front glazing
    z = FFL1 + 2.68
    face = Y(-5.8) - E
    for i in range(5):
        y = face - 0.12 - i * 0.14
        box(f"SunShade_Slat_{i + 1}", -X(8.8), X(3), y - 0.04, y + 0.04, z, z + 0.03,
            "wood", "12")
    for i, x in enumerate((-8.8, -6.0, -3.2, -0.2, 2.9)):
        box(f"SunShade_Bracket_{i + 1}", X(x), X(x) + 0.05, face - 0.74, face, z + 0.03,
            z + 0.09, "alu", "12")
    # vertical fins beside the ensuite
    for i in range(9):
        y = Y(-0.6) + i * 0.33
        if Y(0.2) - 0.1 < y < Y(1.4) + 0.05:
            zs = [(FFL1, FFL1 + 1.4), (FFL1 + 2.5, CEIL1)]
        else:
            zs = [(FFL1, CEIL1)]
        boxes_obj(f"Facade_Fin_{i + 1:02d}",
                  [(-X(9) - 0.25, y, a, -X(9), y + 0.06, b) for a, b in zs], "wood", "12")
    # recessed downlight trim rings (geometry only, no light objects)
    spots = [(X(v), Y(-6.6), CEIL0) for v in (-7.5, -5.5, -3.5, -1.5)]
    spots += [(X(1.5), Y(-6.4), CEIL0), (X(0.0), Y(-6.6), CEIL1), (X(-5), Y(-6.6), CEIL1)]
    for i, (x, y, zz) in enumerate(spots):
        disc(f"Downlight_Housing_{i + 1:02d}", x, y, zz - 0.015, zz, 0.07, "metal", "12")


def build_fitted():
    """Built-in kitchen and bathroom fixtures (part of the architecture)."""
    back, left = Y(7.5) - EXT_T - 0.015, -X(9) + EXT_T + 0.015

    def unit(name, x0, x1, y0, y1, z, col):
        box(f"{name}_Cabinet", x0, x1, y0, y1, z + 0.008, z + 0.86, "wood", col, collide=True)
        box(f"{name}_Counter", x0, x1, y0, y1, z + 0.86, z + 0.90, "stone", col)

    unit("Kitchen_Back", left, X(-4.6), back - 0.60, back, FFL0, "02")
    unit("Kitchen_Island", X(-7.4), X(-5.4), Y(4.6), Y(5.4), FFL0, "02")

    def bath(name, x0, x1, z, col):
        unit(f"{name}_Vanity", x0 + 0.1, x0 + 1.0, back - 0.50, back, z, col)
        xr = x1 - 0.1
        box(f"{name}_WC_Base", xr - 0.38, xr, back - 0.55, back - 0.15, z, z + 0.40,
            "white", col)
        box(f"{name}_WC_Cistern", xr - 0.40, xr, back - 0.15, back, z, z + 0.80, "white", col)
        box(f"{name}_ShowerScreen", xr - 1.0, xr - 0.98, back - 1.90, back - 1.0, z, z + 2.0,
            "glass", col)

    bath("Bath_Guest", ST_X1 + INT_T, X(4) - I, FFL0, "02")
    bath("Bath_2", ST_X1 + INT_T, X(4) - I, FFL1, "03")
    bath("Bath_3", X(-4) + I, ST_X0 - INT_T, FFL1, "03")
    y1 = Y(2.5) - I - 0.02
    unit("Ensuite_Vanity", left, left + 1.6, y1 - 0.5, y1, FFL1, "03")
    box("Ensuite_WC", left, left + 0.6, Y(-0.5), Y(-0.5) + 0.4, FFL1, FFL1 + 0.4, "white", "03")
    box("Ensuite_ShowerScreen", left, left + 1.2, Y(0.2), Y(0.2) + 0.02, FFL1, FFL1 + 2.0,
        "glass", "03")
    box("Garage_ConcreteFloor", X(3) + EXT_T, X(9) - EXT_T, -Y(7.5) + E + 0.11, Y(-1) - E,
        GARAGE_Z, GARAGE_Z + 0.02, "roof", "11", collide=True)
    box("Garage_Ceiling", X(3) + EXT_T, X(9) - EXT_T, -Y(7.5) + EXT_T, Y(-1) - E,
        CEIL0 - 0.03, CEIL0, "plaster", "11")


# =====================================================================
# QUALITY CONTROL
# =====================================================================
def quality_check():
    problems = []
    for r in REGISTRY:
        edges = {}
        for f in r['faces']:
            for a, b in zip(f, f[1:] + f[:1]):
                edges[(a, b)] = edges.get((a, b), 0) + 1
        if any(n != 1 or (b, a) not in edges for (a, b), n in edges.items()):
            problems.append(f"Non-manifold or flipped faces: {r['name']}")
        if r['obj'].data.materials[0] is None:
            problems.append(f"Missing material: {r['name']}")
    forbidden = [o.name for o in SCENE.objects if o.type in {'LIGHT', 'CAMERA'}]
    if forbidden:
        problems.append(f"Lights/cameras present: {forbidden}")
    print(f"QC: {len(REGISTRY)} mesh objects, {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    return problems


# =====================================================================
# EXPORT
# =====================================================================
def unique_dir(path):
    """Never overwrite: use a numbered folder if the target already has content."""
    base, i = path, 1
    while os.path.isdir(path) and os.listdir(path):
        path = f"{base}_{i:03d}"
        i += 1
    os.makedirs(path, exist_ok=True)
    return path


def select_only(objs):
    for o in SCENE.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = next((o for o in objs if o.type == 'MESH'), None)


def attempt(label, fn):
    try:
        fn()
        print("Exported:", label)
    except Exception:
        print("EXPORT FAILED:", label)
        traceback.print_exc()


def export_glb(path):
    safe_op(bpy.ops.export_scene.gltf, filepath=path, export_format='GLB', use_selection=True,
            export_apply=True, export_animations=False)


def export_fbx(path):
    safe_op(bpy.ops.export_scene.fbx, filepath=path, use_selection=True, object_types={'MESH', 'EMPTY'},
                             use_mesh_modifiers=True, apply_scale_options='FBX_SCALE_UNITS',
                             mesh_smooth_type='FACE', path_mode='COPY', embed_textures=True,
                             bake_anim=False)


def export_obj(path):
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True,
                              apply_modifiers=True, path_mode='COPY')
    else:
        bpy.ops.export_scene.obj(filepath=path, use_selection=True, path_mode='COPY')


def temp_object(name, verts, faces, mat, uvs=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if mat:
        me.materials.append(MATS[mat])
    if uvs:
        layer, li = me.uv_layers.new(name="UVMap"), 0
        for f in faces:
            pts = [verts[i] for i in f]
            n = face_normal(pts)
            for p in pts:
                layer.data[li].uv = box_uv(p, n, TILE[mat])
                li += 1
    ob = bpy.data.objects.new(name, me)
    SCENE.collection.objects.link(ob)
    return ob


def remove_temp(objs):
    for o in objs:
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(me)


def export_lod1(path):
    """One mesh per material, small details left out, no bevels (no blind decimation)."""
    temps = []
    for key in MATS:
        verts, faces = [], []
        for r in REGISTRY:
            if r['mat'] == key and not r['detail']:
                k = len(verts)
                verts += r['verts']
                faces += [tuple(i + k for i in f) for f in r['faces']]
        if faces:
            temps.append(temp_object(f"LOD1_{key}", verts, faces, key, uvs=True))
    try:
        select_only(temps)
        export_glb(path)
    finally:
        remove_temp(temps)


def merge_boxes(boxes):
    """Join touching boxes that share a full face, to reduce collision hull count."""
    boxes = [tuple(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                for k in range(3):
                    others = [m for m in range(6) if m % 3 != k]
                    if all(abs(a[m] - b[m]) < 1e-4 for m in others) and (
                            abs(a[k + 3] - b[k]) < 1e-4 or abs(b[k + 3] - a[k]) < 1e-4):
                        boxes[i] = (*map(min, a[:3], b[:3]), *map(max, a[3:], b[3:]))
                        del boxes[j]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    return boxes


def export_collision(path):
    """UCX_<ObjectName>_NN convex boxes (Unreal naming)."""
    temps = []
    for r in REGISTRY:
        if not r['collide']:
            continue
        for n, (x0, y0, z0, x1, y1, z1) in enumerate(merge_boxes(r['boxes'])):
            v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
            temps.append(temp_object(f"UCX_{r['name']}_{n + 1:02d}", v, BOX_FACES, None))
    try:
        select_only(temps)
        export_fbx(path)
    finally:
        remove_temp(temps)


README = """MODERN LUXURY VILLA
Footprint {w:.1f} x {d:.1f} m plus roof overhang and balcony. Ground floor {g:.2f} m,
first floor {f:.2f} m, roof {r:.2f} m, walls {e:.2f}/{i:.2f} m. Roof top at {top:.2f} m.
Ground: foyer, living, dining, kitchen, hall, utility, guest bedroom, bathroom, garage.
First: master bedroom + ensuite, 2 bedrooms, 2 bathrooms, lounge, study, balcony, terrace.
Roof access: fixed ladder from the terrace. Mesh objects: {n}. Base triangles: {tri}
(bevel modifiers add more on export).
Files: .blend (editable, textures packed), .fbx, .glb, .obj + .mtl, textures/,
_LOD1.glb (merged, reduced), _collision.fbx (UCX boxes).
UVs: world-scale tiling box projection. No unique lightmap UV channel.
Glass uses transmission; check it after import, as engines differ.
13_ARCHITECTURAL_MATERIALS is empty: Blender materials cannot live in collections.
"""


def export_all(out):
    meshes = [o for o in SCENE.objects if o.get("mlv")]
    base = os.path.join(out, PROJECT)
    if EXPORT_BLEND:
        attempt("blend", lambda: bpy.ops.wm.save_as_mainfile(filepath=base + ".blend",
                                                            copy=True, compress=True))
    for flag, ext, fn in ((EXPORT_FBX, ".fbx", export_fbx), (EXPORT_GLB, ".glb", export_glb),
                          (EXPORT_OBJ, ".obj", export_obj)):
        if flag:
            attempt(ext, lambda fn=fn, ext=ext: (select_only(meshes), fn(base + ext)))
    if EXPORT_LOD1:
        attempt("LOD1", lambda: export_lod1(base + "_LOD1.glb"))
    if EXPORT_COLLISION:
        attempt("collision", lambda: export_collision(base + "_collision.fbx"))
    tri = sum(len(f) - 2 for r in REGISTRY for f in r['faces'])
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(README.format(w=WIDTH, d=DEPTH, g=GF_HEIGHT, f=FF_HEIGHT, r=ROOF_T, e=EXT_T,
                               i=INT_T, top=ROOF_TOP, n=len(REGISTRY), tri=tri))


# =====================================================================
# INTERACTIVE EXPERIENCE (added on top of the unchanged villa builder above)
# =====================================================================
import json
from mathutils import Matrix, Quaternion, Vector

OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Modern_Luxury_Villa_Stage2_Export")
PROJECT = "Modern_Luxury_Villa_Interactive"
FPS = 30
CHAR_H = 1.75
RADIUS = 0.25
SHOT = 96                                   # frames per cinematic camera

COLLECTION_NAMES = COLLECTION_NAMES[:12] + [
    "13_FURNITURE", "14_HUMAN_CHARACTER", "15_CHARACTER_RIG", "16_CHARACTER_ANIMATIONS",
    "17_COLLISION_OBJECTS", "18_WALKTHROUGH_CAMERAS", "19_ANIMATION_PATHS",
    "20_PRESENTATION_LIGHTING"]

DOORS = []          # door descriptions (Blender coordinates)
COLLIDERS = []      # (name, verts, faces)
CHECKS = []         # (passed, text)
ACTIONS = {}


def tag(ob, col):
    ob["mlv"] = True
    COLLECTIONS[col].objects.link(ob)
    return ob


# ---------------------------------------------------------------------
# Furniture
# ---------------------------------------------------------------------
def furniture_item(name, parts, mat):
    """parts: (x0, x1, y0, y1, z0, z1) in default plan coordinates, z above floor."""
    boxes = [(X(a), Y(c), e, X(b), Y(d), f) for a, b, c, d, e, f in parts]
    boxes_obj(name, boxes, mat, "13", collide=True)


def build_furniture():
    g, f = FFL0 + 0.008, FFL1 + 0.008

    def bed(name, x0, x1, y0, y1, z):
        furniture_item(f"{name}_Base", [(x0, x1, y0, y1, z, z + 0.35)], "wood")
        furniture_item(f"{name}_Mattress", [(x0, x1, y0, y1, z + 0.35, z + 0.55)], "plaster")

    def sofa(name, x0, x1, y0, y1, z, back):
        furniture_item(f"{name}_Seat", [(x0, x1, y0, y1, z, z + 0.42)], "char")
        furniture_item(f"{name}_Back", [(*back, z + 0.42, z + 0.85)], "char")

    def table(name, x0, x1, y0, y1, z, h):
        legs = [(a, a + 0.07, b, b + 0.07, z, z + h - 0.05)
                for a in (x0 + 0.05, x1 - 0.12) for b in (y0 + 0.05, y1 - 0.12)]
        furniture_item(name, legs + [(x0, x1, y0, y1, z + h - 0.05, z + h)], "wood")

    sofa("Living_Sofa", -7.0, -4.0, -3.0, -2.1, g, (-7.0, -4.0, -2.35, -2.1))
    table("Living_CoffeeTable", -6.1, -4.9, -4.4, -3.7, g, 0.45)
    table("Dining_Table", -7.4, -5.4, 0.6, 1.7, g, 0.76)
    for i, x in enumerate((-7.1, -6.3, -5.5)):
        for j, y in enumerate((0.05, 1.8)):
            furniture_item(f"Dining_Chair_{i + 1}_{j + 1}",
                           [(x - 0.22, x + 0.22, y, y + 0.45, g, g + 0.46)], "char")
    bed("Bed_Guest", 6.7, 8.75, 3.8, 5.6, g)
    furniture_item("Utility_Storage", [(8.2, 8.75, -0.7, 2.2, g, g + 2.1)], "wood")
    bed("Bed_Master", -6.2, -4.4, -3.3, -1.15, f)
    furniture_item("Wardrobe_Master", [(-4.2, -3.6, -1.7, -1.12, f, f + 2.3)], "wood")
    sofa("Lounge_Sofa", -2.3, -1.4, -5.1, -3.1, f, (-2.3, -2.05, -5.1, -3.1))
    table("Lounge_CoffeeTable", -0.7, 0.1, -4.5, -3.7, f, 0.45)
    bed("Bed_2", -8.75, -6.7, 4.0, 5.8, f)
    bed("Bed_3", 6.7, 8.75, 3.8, 5.6, f)
    table("Study_Desk", 8.0, 8.75, 0.0, 1.6, f, 0.76)
    furniture_item("Study_Chair", [(7.4, 7.85, 0.6, 1.05, f, f + 0.46)], "char")


# ---------------------------------------------------------------------
# Doors
# ---------------------------------------------------------------------
def set_origin(ob, p):
    """Move an object's origin to world point p without moving its geometry."""
    parent = ob.parent.location if ob.parent else Vector((0, 0, 0))
    delta = Vector(p) - parent - ob.location
    ob.data.transform(Matrix.Translation(-delta))
    ob.location = ob.location + delta


def hits(box_, others):
    return any(all(box_[k] < o[k + 3] - 0.005 and o[k] < box_[k + 3] - 0.005
                   for k in range(3)) for o in others)


def solid_boxes():
    return [b for r in REGISTRY if r['collide'] and not r['name'].startswith(("Stair_", "Entrance_"))
            for b in r['boxes']]


def register_doors():
    solids = solid_boxes()
    for w in WALLS:
        axis, c, z0 = w['axis'], w['c'], w['z0']
        for k, (u0, u1, s, h, kind) in enumerate(w['openings']):
            tagname = f"{w['name']}_{kind}{k + 1}"
            lo, hi = z0 + s, z0 + h
            mid = (u0 + u1) / 2
            point = (mid, c, lo) if axis == 'x' else (c, mid, lo)
            if kind in ("door", "maindoor"):
                width = u1 - u0 - 0.10
                hinge = (u0 + 0.05, c, lo) if axis == 'x' else (c, u0 + 0.05, lo)
                options = []
                for side in (1, -1):
                    n0, n1 = sorted((side * 0.12, side * (width - 0.02)))
                    sweep = ubox(axis, c, u0 + 0.02, u0 + 0.11, n0, n1, lo + 0.05, hi - 0.1)
                    options.append((hits(sweep, solids), side))
                blocked, side = sorted(options, key=lambda o: o[0])[0]
                angle = math.radians(90) * (side if axis == 'x' else -side)
                DOORS.append(dict(name=tagname, type="hinge", node=f"Door_{tagname}_Leaf",
                                  hinge=hinge, angle=angle, point=point, swing_clear=not blocked,
                                  box=ubox(axis, c, u0 + 0.05, u1 - 0.05, -0.03, 0.03, lo, hi)))
            elif kind == "slider":
                panels = max(2, round((u1 - u0) / 1.4))
                pw = (u1 - u0 - 0.12) / panels
                move = (pw, 0, 0) if axis == 'x' else (0, pw, 0)
                first = u0 + 0.06 + pw / 2
                point = (first, c, lo) if axis == 'x' else (c, first, lo)
                DOORS.append(dict(name=tagname, type="slide", move=move, point=point,
                                  nodes=[f"SlidingDoor_{tagname}_{p}1"
                                         for p in ("Sash", "Glass", "Handle")],
                                  box=ubox(axis, c, u0 + 0.06, u0 + 0.06 + pw, -0.04, 0.04, lo, hi)))
            elif kind == "garage":
                n = 5
                ph = (hi - 0.08 - lo) / n
                panels = [dict(node=f"GarageDoor_{tagname}_Panel{i + 1}",
                               center=((u0 + u1) / 2, c, lo + (i + 0.5) * ph)) for i in range(n)]
                for p in panels:
                    set_origin(bpy.data.objects[p['node']], p['center'])
                DOORS.append(dict(name=tagname, type="garage", panels=panels, top=hi + 0.2,
                                  travel=hi - lo, point=point,
                                  box=(u0, c - 0.05, lo, u1, c + 0.05, hi)))


def garage_pose(panel, door_, t):
    """Sectional door: panels run up the track, then horizontally under the ceiling."""
    x, y, z = panel['center']
    zz = z + door_['travel'] * t
    if zz <= door_['top']:
        return (x, y, zz), 0.0
    over = zz - door_['top']
    return (x, y + over, door_['top']), min(1.0, over / 0.3) * math.radians(90)


def key_door(door_, start, hold=75, move=24):
    """Blender preview animation: open, hold, close."""
    keys = ((start, 0.0), (start + move, 1.0), (start + move + hold, 1.0),
            (start + 2 * move + hold, 0.0))
    for frame, t in keys:
        if door_['type'] == "hinge":
            ob = bpy.data.objects[door_['node']]
            ob.rotation_euler[2] = door_['angle'] * t
            ob.keyframe_insert('rotation_euler', frame=frame)
        elif door_['type'] == "slide":
            for name in door_['nodes']:
                ob = bpy.data.objects.get(name)
                if ob is None:
                    continue
                if "base" not in ob:
                    ob["base"] = list(ob.location)
                ob.location = Vector(ob["base"]) + Vector(door_['move']) * t
                ob.keyframe_insert('location', frame=frame)
    if door_['type'] == "garage":
        for p in door_['panels']:
            ob = bpy.data.objects[p['node']]
            parent = ob.parent.location
            for i in range(9):                  # opening
                pos, rot = garage_pose(p, door_, i / 8)
                for fr in (start + i * 3, start + 48 + hold - i * 3):
                    ob.location = Vector(pos) - parent
                    ob.rotation_euler[0] = rot
                    ob.keyframe_insert('location', frame=fr)
                    ob.keyframe_insert('rotation_euler', frame=fr)


# ---------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------
def collider_box(name, b):
    x0, y0, z0, x1, y1, z1 = b
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    COLLIDERS.append((name, v, list(BOX_FACES), b))


def collider_ramp(name, x0, x1, ya, za, yb, zb, t=0.2):
    """Walkable slope from (ya, za) up to (yb, zb)."""
    (p, zp), (q, zq) = sorted(((ya, za), (yb, zb)))
    v = [(x0, p, zp - t), (x1, p, zp - t), (x1, q, zq - t), (x0, q, zq - t),
         (x0, p, zp), (x1, p, zp), (x1, q, zq), (x0, q, zq)]
    COLLIDERS.append((name, v, list(BOX_FACES), None))


def build_colliders():
    skip = ("Stair_A", "Stair_B", "Entrance_")
    for r in REGISTRY:
        if r['collide'] and not r['name'].startswith(skip):
            for n, b in enumerate(merge_boxes(r['boxes'])):
                collider_box(f"{r['name']}_{n + 1:02d}", b)
    # bathroom fittings
    for r in REGISTRY:
        if any(s in r['name'] for s in ("_WC", "ShowerScreen")):
            collider_box(r['name'], r['boxes'][0])
    # windows and the fixed panels of sliding doors
    moving = {d['name']: d for d in DOORS if d['type'] == "slide"}
    for w in WALLS:
        for k, (u0, u1, s, h, kind) in enumerate(w['openings']):
            if kind not in ("window", "slider"):
                continue
            tagname = f"{w['name']}_{kind}{k + 1}"
            a = u0
            if tagname in moving:
                a = moving[tagname]['box'][3 if w['axis'] == 'x' else 4]
            collider_box("Glazing_" + tagname, ubox(w['axis'], w['c'], a, u1, -0.05, 0.05,
                                                    w['z0'] + s, w['z0'] + h))
    # stairs: smooth ramps under the noses of the steps
    mid = FFL0 + GF_HEIGHT / 2
    collider_ramp("Stair_Ramp_A", ST_X0, ST_X0 + FLIGHT_W, ST_FRONT - GOING, FFL0, ST_LAND, mid)
    collider_ramp("Stair_Ramp_B", ST_X1 - FLIGHT_W, ST_X1, ST_LAND + GOING, mid, ST_FRONT, FFL1)
    collider_box("Stair_Divider", (ST_X0 + FLIGHT_W, ST_FRONT, FFL0, ST_X1 - FLIGHT_W,
                                   ST_LAND, FFL1 + 1.0))
    collider_box("Stair_Guard", (ST_X0, ST_FRONT - 0.08, FFL1, ST_X0 + FLIGHT_W,
                                 ST_FRONT - 0.02, FFL1 + 1.05))
    # entrance ramp and porch, garage step
    front = -Y(7.5)
    collider_ramp("Porch_Ramp", 0.0, X(3), front - 0.35, 0.0, front + 0.70, FFL0)
    collider_box("Porch_Floor", (0.0, front + 0.70, FOUNDATION_H, X(3), Y(-5.5) - E, FFL0))
    collider_ramp("Garage_Step", X(5.0), X(6.0), Y(-1) - 0.50, GARAGE_Z + 0.02, Y(-1) - E, FFL0)
    # balcony rails, then barriers where there is no floor outside
    edge = Y(-7.9)
    for n, b in enumerate((
            (-X(9), edge, FFL1, X(3), edge + 0.10, FFL1 + RAIL_H),
            (-X(9), edge, FFL1, -X(9) + 0.10, Y(-7.0), FFL1 + RAIL_H),
            (X(3) - 0.10, edge, FFL1, X(3), Y(-5.8) - E, FFL1 + RAIL_H))):
        collider_box(f"Balcony_Guard_{n + 1}", b)
    for n, (x0, x1, y) in enumerate(((-X(9), 0.0, front - 0.10), (0.0, X(3), front - 0.45),
                                     (X(3), X(9), front - 0.10), (-X(9), X(9), Y(7.5) + 0.10))):
        collider_box(f"Boundary_{n + 1}", (x0, y - 0.05, 0.0, x1, y + 0.05, FFL0 + 3.0))


def create_collision_objects():
    for name, v, faces, _ in COLLIDERS:
        me = bpy.data.meshes.new("COL_" + name)
        me.from_pydata(v, [], faces)
        me.update()
        ob = tag(bpy.data.objects.new(f"COL_{name}-colonly", me), "17")
        ob.display_type = 'WIRE'
        ob.hide_render = True


# ---------------------------------------------------------------------
# Character: stylised low-poly adult male (replaceable placeholder)
# ---------------------------------------------------------------------
# name: (parent, head, tail, radius at head, radius at tail, material)
BONES = {
    "Hips": (None, (0, 0, 0.93), (0, 0, 1.05), 0.150, 0.135, "char"),
    "Spine": ("Hips", (0, 0, 1.05), (0, 0, 1.22), 0.135, 0.150, "wood"),
    "Chest": ("Spine", (0, 0, 1.22), (0, 0, 1.46), 0.160, 0.175, "wood"),
    "Neck": ("Chest", (0, 0, 1.46), (0, 0, 1.53), 0.055, 0.050, "stone"),
    "Head": ("Neck", (0, 0, 1.53), (0, 0, 1.75), 0.095, 0.085, "stone"),
}
for side, s in (("L", 1), ("R", -1)):
    BONES.update({
        f"UpperArm.{side}": ("Chest", (s * 0.22, 0, 1.42), (s * 0.25, 0, 1.13), 0.060, 0.045, "wood"),
        f"LowerArm.{side}": (f"UpperArm.{side}", (s * 0.25, 0, 1.13), (s * 0.27, 0, 0.87),
                             0.045, 0.032, "stone"),
        f"Hand.{side}": (f"LowerArm.{side}", (s * 0.27, 0, 0.87), (s * 0.275, 0, 0.72),
                         0.038, 0.022, "stone"),
        f"UpperLeg.{side}": ("Hips", (s * 0.095, 0, 0.93), (s * 0.095, 0, 0.51), 0.085, 0.058, "char"),
        f"LowerLeg.{side}": (f"UpperLeg.{side}", (s * 0.095, 0, 0.51), (s * 0.095, 0, 0.09),
                             0.060, 0.040, "char"),
        f"Foot.{side}": (f"LowerLeg.{side}", (s * 0.095, 0.02, 0.055), (s * 0.095, -0.19, 0.045),
                         0.055, 0.045, "alu"),
    })


def limb_rings(head, tail, r0, r1, seg=10):
    """Three rings along a bone, giving a rounded tapered segment."""
    a, b = Vector(head), Vector(tail)
    d = (b - a).normalized()
    s = d.orthogonal().normalized()
    t = d.cross(s)
    rings = []
    for f, r in ((0.0, r0), (0.5, (r0 + r1) / 2 * 1.04), (1.0, r1)):
        c = a.lerp(b, f)
        rings.append([c + (s * math.cos(2 * math.pi * i / seg) +
                           t * math.sin(2 * math.pi * i / seg)) * r for i in range(seg)])
    return rings


def build_character():
    arm = bpy.data.armatures.new("Villa_Man_Armature")
    rig = tag(bpy.data.objects.new("Villa_Man_Rig", arm), "15")
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (parent, head, tail, *_r) in BONES.items():
        b = arm.edit_bones.new(name)
        b.head, b.tail = head, tail
        if parent:
            b.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')

    verts, faces, mats, weights = [], [], [], []
    slots = ["char", "wood", "stone", "alu"]
    for name, (parent, head, tail, r0, r1, mat) in BONES.items():
        start = len(verts)
        rings = limb_rings(head, tail, r0, r1)
        for ri, ring_ in enumerate(rings):
            for p in ring_:
                if name not in ("Hips", "Spine", "Chest", "Neck", "Head") or name == "Neck":
                    pass
                else:                       # flatten the torso and head front to back
                    p = Vector((p.x, p.y * 0.68 if name != "Head" else p.y, p.z))
                verts.append(tuple(p))
                # the first ring of a segment is shared half and half with its parent
                weights.append({name: 0.5, parent: 0.5} if ri == 0 and parent else {name: 1.0})
        n = len(rings[0])
        local = [tuple(start + i for i in range(n - 1, -1, -1)),
                 tuple(start + 2 * n + i for i in range(n))]
        for k in range(2):
            local += [(start + k * n + i, start + k * n + (i + 1) % n,
                       start + (k + 1) * n + (i + 1) % n, start + (k + 1) * n + i)
                      for i in range(n)]
        faces += local
        mats += [slots.index(mat)] * len(local)

    me = bpy.data.meshes.new("Villa_Man_Mesh")
    me.from_pydata(verts, [], faces)
    me.update()
    for key in slots:
        me.materials.append(MATS[key])
    uv = me.uv_layers.new(name="UVMap")
    li = 0
    for fi, f in enumerate(faces):
        me.polygons[fi].material_index = mats[fi]
        pts = [verts[i] for i in f]
        normal = face_normal(pts)
        for p in pts:
            uv.data[li].uv = box_uv(p, normal, 1.0)
            li += 1
    body = tag(bpy.data.objects.new("Villa_Man_Body", me), "14")
    groups = {name: body.vertex_groups.new(name=name) for name in BONES}
    for i, w in enumerate(weights):
        for bone, value in w.items():
            groups[bone].add([i], value, 'REPLACE')
    body.parent = rig
    body.modifiers.new("Armature", 'ARMATURE').object = rig
    return rig, body


# ---------------------------------------------------------------------
# Animation actions
# ---------------------------------------------------------------------
def add_strip(track, name, start, action):
    """NLA strip that also binds the action slot (Blender 4.4+ / 5.x)."""
    strip = track.strips.new(name, start, action)
    if hasattr(strip, "action_slot") and strip.action_slot is None and len(action.slots):
        strip.action_slot = action.slots[0]
    return strip


def has_keys(action):
    """True if the action holds animation, on layered or legacy actions."""
    if len(getattr(action, "fcurves", ())) > 0:          # Blender 4.x
        return True
    return any(len(bag.fcurves) for layer in getattr(action, "layers", ())
               for strip in layer.strips for bag in strip.channelbags)


def plan_strips(segments, lengths):
    """Whole-frame clips with a one frame gap, so NLA strips can never overlap."""
    plan, last = [], 0
    for kind, start, end in segments:
        a, b = max(int(start), last + 1), int(end)
        if b - a >= max(2, lengths[kind] * 0.1):
            plan.append((kind, a, b))
            last = b
    return plan


def pose_value(rig, name, rx=0.0, rz=0.0):
    """Rotation given about world X (swing) and Z (twist), converted to bone space."""
    rest = rig.data.bones[name].matrix_local.to_quaternion()
    world = Quaternion((0, 0, 1), rz) @ Quaternion((1, 0, 0), rx)
    return rest.inverted() @ world @ rest


def gait(p, hip, knee, arm, elbow, lean, bob):
    """One frame of a walk or run cycle, p in radians. Negative X swings forward."""
    pose = {"Spine": (lean, 0), "Chest": (0, 0.07 * math.sin(p))}
    for side, off in (("L", 0.0), ("R", math.pi)):
        q = p + off
        swing = -hip * math.sin(q)
        bend = knee * max(0.0, math.cos(q)) ** 2 + 0.06
        pose[f"UpperLeg.{side}"] = (swing, 0)
        pose[f"LowerLeg.{side}"] = (bend, 0)
        pose[f"Foot.{side}"] = (-(swing + bend) * 0.8, 0)
        pose[f"UpperArm.{side}"] = (arm * math.sin(q), 0)
        pose[f"LowerArm.{side}"] = (-elbow - 0.15 * max(0.0, -math.sin(q)), 0)
    return pose, bob * (math.cos(2 * p) - 1) / 2 + bob / 2


def idle_pose(t):
    breath = math.sin(2 * math.pi * t)
    pose = {"Chest": (0.015 * breath, 0), "Head": (0, 0.05 * math.sin(2 * math.pi * t))}
    for side in ("L", "R"):
        pose[f"LowerArm.{side}"] = (-0.12 - 0.02 * breath, 0)
    return pose, 0.004 * breath


def blend(a, b, t):
    out = {k: tuple((a[0].get(k, (0, 0))[i] * (1 - t) + b[0].get(k, (0, 0))[i] * t)
                    for i in range(2)) for k in set(a[0]) | set(b[0])}
    return out, a[1] * (1 - t) + b[1] * t


def poses():
    walk = lambda t: gait(2 * math.pi * t, 0.48, 1.0, 0.35, 0.25, 0.04, 0.035)
    run = lambda t: gait(2 * math.pi * t, 0.85, 1.7, 0.80, 1.35, 0.20, 0.070)

    def climb(t):
        pose, bob = gait(2 * math.pi * t, 0.45, 1.2, 0.30, 0.45, 0.14, 0.03)
        for side, off in (("L", 0.0), ("R", math.pi)):
            lift = -0.35 * max(0.0, math.cos(2 * math.pi * t + off))
            x, z = pose[f"UpperLeg.{side}"]
            pose[f"UpperLeg.{side}"] = (x + lift, z)
        return pose, bob

    def turn(t):
        k = math.sin(math.pi * t)
        pose, bob = idle_pose(t)
        pose.update({"Head": (0, 0.45 * k), "Chest": (0, 0.25 * k),
                     "UpperLeg.L": (-0.25 * k, 0.2 * k), "LowerLeg.L": (0.45 * k, 0)})
        return pose, bob

    def stop(t):
        return blend(walk(0.25 * t), idle_pose(0), min(1.0, t * 1.2))

    def interact(t):
        k = math.sin(math.pi * t) ** 0.7 if 0 < t < 1 else 0.0
        pose, bob = idle_pose(0)
        pose.update({"UpperArm.R": (-1.15 * k, 0), "LowerArm.R": (-0.35 * k - 0.12, 0),
                     "Chest": (0.06 * k, 0.12 * k)})
        return pose, bob

    # name: (function, length in frames)
    return {"Idle": (idle_pose, 90), "Walk": (walk, 32), "Run": (run, 20),
            "Turn": (turn, 30), "Stop": (stop, 20), "StairClimb": (climb, 36),
            "DoorInteract": (interact, 36)}


def build_actions(rig):
    rig.animation_data_create()
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    for name, (fn, length) in poses().items():
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        rig.animation_data.action = action
        step = 2
        for frame in range(0, length + 1, step):
            pose, bob = fn(frame / length)
            for pb in rig.pose.bones:
                rx, rz = pose.get(pb.name, (0.0, 0.0))
                pb.rotation_quaternion = pose_value(rig, pb.name, rx, rz)
                pb.keyframe_insert('rotation_quaternion', frame=frame + 1)
            hips = rig.pose.bones["Hips"]
            hips.location = (0.0, bob, 0.0)         # bone Y is world up for the hips
            hips.keyframe_insert('location', frame=frame + 1)
        ACTIONS[name] = (action, length)
    rig.animation_data.action = None
    for name, (action, _length) in ACTIONS.items():
        track = rig.animation_data.nla_tracks.new()
        track.name = name
        add_strip(track, name, 1, action)


def export_character(rig, body, path):
    select_only([rig, body])
    bpy.context.view_layer.objects.active = rig
    safe_op(bpy.ops.export_scene.gltf, filepath=path, export_format='GLB', use_selection=True,
                              export_animations=True, export_animation_mode='NLA_TRACKS')


# ---------------------------------------------------------------------
# Scripted walkthrough preview (porch, stairs, upstairs)
# ---------------------------------------------------------------------
def walk_path():
    mid = FFL0 + GF_HEIGHT / 2
    ax, bx = ST_X0 + FLIGHT_W / 2, ST_X1 - FLIGHT_W / 2
    back = ST_LAND + 0.6
    main = X(1.3)
    return [
        (main, -Y(6.6), FFL0), (main, Y(-4.6), FFL0), (X(1.4), Y(-2.0), FFL0),
        (X(1.4), Y(0.5), FFL0), (ax, ST_FRONT - 0.7, FFL0), (ax, ST_FRONT - GOING, FFL0),
        (ax, ST_LAND, mid), (ax, back, mid), (bx, back, mid), (bx, ST_LAND + GOING, mid),
        (bx, ST_FRONT, FFL1), (bx, ST_FRONT - 0.8, FFL1), (X(0.9), Y(-2.0), FFL1),
        (X(-1.8), Y(-2.0), FFL1), (X(-3.4), Y(-2.0), FFL1), (X(-3.4), Y(-4.2), FFL1)]


def check_path():
    """Sweep a character-sized box along the route against every solid collider."""
    solids = [b for name, _v, _f, b in COLLIDERS
              if b and not name.startswith(("Glazing_", "Boundary_"))]
    bad = []
    pts = walk_path()
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(math.dist(a, b) / 0.1))
        for i in range(n + 1):
            x, y, z = (a[k] + (b[k] - a[k]) * i / n for k in range(3))
            body = (x - RADIUS, y - RADIUS, z + 0.45, x + RADIUS, y + RADIUS, z + CHAR_H)
            if hits(body, solids):
                bad.append((round(x, 2), round(y, 2), round(z, 2)))
    return bad


def animate_walkthrough(rig):
    """Keyframes a parent empty along the route; NLA strips switch walk/climb/idle."""
    for track in list(rig.animation_data.nla_tracks):
        rig.animation_data.nla_tracks.remove(track)
    root = tag(bpy.data.objects.new("Walker_Root", None), "16")
    rig.parent = root
    pts = walk_path()
    track = rig.animation_data.nla_tracks.new()
    track.name = "Walkthrough_Preview"
    frame, heading, segments, times = 1.0, 0.0, [], []
    for a, b in zip(pts, pts[1:]):
        flat = math.hypot(b[0] - a[0], b[1] - a[1])
        target = math.atan2(b[0] - a[0], -(b[1] - a[1]))     # the model faces -Y
        heading += (target - heading + math.pi) % (2 * math.pi) - math.pi
        root.rotation_euler[2] = heading
        root.keyframe_insert('rotation_euler', frame=int(frame) + 6)
        root.location = a
        root.keyframe_insert('location', frame=int(frame))
        root.keyframe_insert('rotation_euler', frame=int(frame))
        stairs = abs(b[2] - a[2]) > 0.1
        end = frame + max(8, flat / (0.8 if stairs else 1.3) * FPS)
        times.append((frame, a, b, end))
        kind = "StairClimb" if stairs else "Walk"
        if segments and segments[-1][0] == kind:
            segments[-1][2] = end
        else:
            segments.append([kind, frame, end])
        frame = end
    root.location = pts[-1]
    root.keyframe_insert('location', frame=int(frame))
    segments.append(["Idle", frame, frame + 90])
    lengths = {k: ACTIONS[k][1] for k, _a, _b in segments}
    for i, (kind, a, b) in enumerate(plan_strips(segments, lengths)):
        action, length = ACTIONS[kind]
        strip = add_strip(track, f"{kind}_{i}", a, action)
        strip.repeat = (b - a) / length
    # open each door on the route shortly before the walker reaches it
    for d in DOORS:
        best = None
        for start, a, b, end in times:
            for i in range(21):
                p = [a[k] + (b[k] - a[k]) * i / 20 for k in range(3)]
                if math.dist(p, d['point']) < 0.6:
                    best = start + (end - start) * i / 20
                    break
            if best:
                break
        if best:
            key_door(d, max(1, int(best) - 40))
    return int(frame) + 90


def demo_other_doors(first_frame):
    """Doors not on the route get a preview after the walkthrough."""
    frame = first_frame
    for d in DOORS:
        ob = bpy.data.objects.get(d.get('node') or d.get('nodes', d.get('panels'))[0]
                                  if d['type'] != "garage" else d['panels'][0]['node'])
        if ob and not ob.animation_data:
            key_door(d, frame, hold=20)
            frame += 12
    return frame + 100


# ---------------------------------------------------------------------
# Cinematic cameras and presentation lights
# ---------------------------------------------------------------------
def camera_shots():
    g, f = FFL0 + 1.6, FFL1 + 1.6
    return [  # name, from, to, look from, look to, lens
        ("Front", (-20, -27, 6), (-9, -30, 5), (0, 0, 3.5), (0, 0, 3.5), 35),
        ("Entrance", (1.3, -16, g), (1.3, -9.5, g), (1.3, -5.5, 1.8), (1.3, -5.5, 1.6), 32),
        ("Living", (-1.0, -5.8, g), (-2.0, -2.0, g), (-7, -4, 1.2), (-8, -4, 1.2), 20),
        ("Dining_Kitchen", (-4.4, -0.6, g), (-4.4, 2.4, g), (-7, 2, 1.1), (-6.5, 5.5, 1.1), 20),
        ("Staircase", (1.6, 0.2, g), (0.3, 2.0, g + 0.8), (-0.2, 5, 1.6), (0.3, 5.5, 3.8), 20),
        ("Lounge", (2.6, 1.2, f), (2.4, -1.8, f), (-1, -4, f - 0.6), (-1.5, -4.5, f - 0.6), 20),
        ("Bedroom", (-2.9, -2.0, f), (-3.3, -4.8, f), (-6, -2.5, f - 0.9), (-6, -2.5, f - 0.9), 20),
        ("Balcony", (-8.3, -6.8, f), (-3, -6.8, f), (0, -7.0, f - 0.3), (3, -7.0, f - 0.3), 22),
        ("Terrace", (3.8, -6.8, f), (7.8, -6.6, f), (6.0, -2.0, f), (4.5, -2.0, f), 20),
        ("Hero", (22, -25, 9), (16, -28, 11), (0, 0, 3.2), (0, 0, 3.2), 40)]


def build_cameras():
    previous = None
    for i, (name, a, b, la, lb, lens) in enumerate(camera_shots()):
        cam = bpy.data.cameras.new(f"Cam_{i + 1:02d}_{name}")
        cam.lens = lens
        ob = tag(bpy.data.objects.new(cam.name, cam), "18")
        start = 1 + i * SHOT
        for frame, pos, look in ((start, a, la), (start + SHOT - 1, b, lb)):
            ob.location = pos
            euler = (Vector(look) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler(
                'XYZ', previous or Vector((0, 0, 0)).to_track_quat('-Z', 'Y').to_euler())
            ob.rotation_euler = previous = euler
            ob.keyframe_insert('location', frame=frame)
            ob.keyframe_insert('rotation_euler', frame=frame)
        marker = SCENE.timeline_markers.new(cam.name, frame=start)
        marker.camera = ob
        if i == 0:
            SCENE.camera = ob
        curve = bpy.data.curves.new(f"Path_{i + 1:02d}_{name}", 'CURVE')
        curve.dimensions = '3D'
        spline = curve.splines.new('POLY')
        spline.points.add(1)
        spline.points[0].co, spline.points[1].co = (*a, 1), (*b, 1)
        path = tag(bpy.data.objects.new(curve.name, curve), "19")
        path.hide_render = True


def room_lights():
    g, f = CEIL0 - 0.4, CEIL1 - 0.3
    plan = [(-6, -4), (-6.5, 1), (-6.5, 5.5), (1, -3), (0, 1), (6.5, 5), (6.5, 0.8), (2.7, 6)]
    upper = [(-6, -3.5), (0, -2), (-6.5, 5), (6.5, 5), (6.5, 0.8), (-2.5, 6), (-7, 0.8), (0, 2.5)]
    return [(X(x), Y(y), g) for x, y in plan] + [(X(x), Y(y), f) for x, y in upper]


def build_lights():
    sun = bpy.data.lights.new("Presentation_Sun", 'SUN')
    sun.energy = 3.0
    ob = tag(bpy.data.objects.new(sun.name, sun), "20")
    ob.rotation_euler = (math.radians(45), 0, math.radians(-30))
    for i, p in enumerate(room_lights()):
        light = bpy.data.lights.new(f"Room_Light_{i + 1:02d}", 'AREA')
        light.energy, light.size = 45.0, 1.0
        tag(bpy.data.objects.new(light.name, light), "20").location = p
    world = SCENE.world or bpy.data.worlds.new("MLV_World")
    SCENE.world = world
    enable_nodes(world)
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.6, 0.7, 0.85, 1.0)
        bg.inputs["Strength"].default_value = 0.6


# ---------------------------------------------------------------------
# Godot project (real keyboard and mouse control)
# ---------------------------------------------------------------------
PROJECT_GODOT = """config_version=5

[application]
config/name="Modern Luxury Villa Walkthrough"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.2")
"""

MAIN_TSCN = """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://walkthrough.gd" id="1"]

[node name="Main" type="Node3D"]
script = ExtResource("1")
"""

WALKTHROUGH_GD = r'''extends Node3D
# WASD move, mouse look, Shift run, Space jump, E door, V view, Esc quit

const WALK := 1.6
const RUN := 3.4
const JUMP := 3.2
const GRAVITY := 9.8

var player: CharacterBody3D
var head: Node3D
var arm: SpringArm3D
var model: Node3D
var anim: AnimationPlayer
var villa: Node3D
var hint: Label
var doors: Array = []
var third_person := false
var was_moving := false
var one_shot := 0.0
var turning := 0.0

func v3(a) -> Vector3:
	return Vector3(a[0], a[1], a[2])

func _ready() -> void:
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://scene.json"))
	villa = load("res://villa.glb").instantiate()
	add_child(villa)
	add_child(load("res://villa_collision.glb").instantiate())
	add_child(load("res://exterior.glb").instantiate())
	_materials()
	_outdoor(data.outdoor)
	_lights(data.lights)
	_doors(data.doors)
	_player(v3(data.spawn))
	var layer := CanvasLayer.new()
	add_child(layer)
	hint = Label.new()
	hint.position = Vector2(20, 20)
	layer.add_child(hint)
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED

var water: StandardMaterial3D

func _materials() -> void:
	# Godot ignores glTF transmission, so glass and water are replaced here
	var glass := StandardMaterial3D.new()
	glass.albedo_color = Color(0.7, 0.85, 0.9, 0.22)
	glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	glass.roughness = 0.05
	glass.cull_mode = BaseMaterial3D.CULL_DISABLED
	water = glass.duplicate()
	water.albedo_color = Color(0.1, 0.55, 0.7, 0.6)
	var noise := NoiseTexture2D.new()
	noise.seamless = true
	noise.as_normal_map = true
	noise.noise = FastNoiseLite.new()
	water.normal_enabled = true
	water.normal_texture = noise
	water.normal_scale = 0.35
	water.uv1_scale = Vector3(0.4, 0.4, 0.4)
	for mesh in find_children("*", "MeshInstance3D", true, false):
		for i in mesh.mesh.get_surface_count():
			var m = mesh.mesh.surface_get_material(i)
			if m and "Glass" in m.resource_name:
				mesh.set_surface_override_material(i, glass)
			elif m and "Water" in m.resource_name:
				mesh.set_surface_override_material(i, water)

func _outdoor(list: Array) -> void:
	for l in list:
		var lamp := OmniLight3D.new()
		lamp.position = v3(l.p)
		lamp.light_color = Color(l.c[0], l.c[1], l.c[2])
		lamp.light_energy = l.e
		lamp.omni_range = l.r
		add_child(lamp)

func _lights(points: Array) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.55, 0.68, 0.85)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.8, 0.8, 0.82)
	env.ambient_light_energy = 0.45
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, -30, 0)
	sun.shadow_enabled = true
	add_child(sun)
	for p in points:
		var lamp := OmniLight3D.new()
		lamp.position = v3(p)
		lamp.omni_range = 5.0
		lamp.light_energy = 0.5
		add_child(lamp)

func _doors(list: Array) -> void:
	for d in list:
		var body := AnimatableBody3D.new()
		body.sync_to_physics = false  # the parent pivot moves this body
		var shape := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = v3(d.size)
		shape.shape = box
		body.add_child(shape)
		var pivot := Node3D.new()
		pivot.position = v3(d.hinge) if d.type == "hinge" else v3(d.center)
		add_child(pivot)
		pivot.add_child(body)
		body.position = v3(d.center) - pivot.position
		var parts: Array = []
		for n in d.get("nodes", []):
			var node := find_child(n, true, false) as Node3D
			if node:
				parts.append([node, node.global_position])
			else:
				push_warning("Door part not found: " + n)
		doors.append({"d": d, "pivot": pivot, "body": body, "shape": shape, "parts": parts, "t": 0.0, "target": 0.0})

func _pose_door(door: Dictionary) -> void:
	var d: Dictionary = door.d
	var t: float = door.t
	if d.type == "hinge":
		door.pivot.rotation.y = d.angle * t
		for p in door.parts:
			p[0].rotation.y = d.angle * t
	elif d.type == "slide":
		door.pivot.position = v3(d.center) + v3(d.move) * t
		for p in door.parts:
			p[0].global_position = p[1] + v3(d.move) * t
	else:
		door.body.position = Vector3(0, d.travel * t, 0)
		for i in door.parts.size():
			var start: Vector3 = door.parts[i][1]
			var y: float = start.y + d.travel * t
			var over: float = max(0.0, y - d.top)
			var node: Node3D = door.parts[i][0]
			node.global_position = Vector3(start.x, min(y, d.top), start.z - over)
			node.rotation.x = min(1.0, over / 0.3) * PI / 2

func _player(spawn: Vector3) -> void:
	player = CharacterBody3D.new()
	player.floor_max_angle = deg_to_rad(46)
	player.floor_snap_length = 0.35
	var shape := CollisionShape3D.new()
	var capsule := CapsuleShape3D.new()
	capsule.radius = 0.25
	capsule.height = 1.75
	shape.shape = capsule
	shape.position.y = 0.875
	player.add_child(shape)
	model = load("res://character.glb").instantiate()
	model.rotation.y = PI
	player.add_child(model)
	var players := model.find_children("*", "AnimationPlayer", true, false)
	if players.size() > 0:
		anim = players[0]
		for n in ["Idle", "Walk", "Run", "StairClimb"]:
			if anim.has_animation(n):
				anim.get_animation(n).loop_mode = Animation.LOOP_LINEAR
	head = Node3D.new()
	head.position.y = 1.62
	player.add_child(head)
	arm = SpringArm3D.new()
	arm.margin = 0.15
	arm.add_excluded_object(player.get_rid())
	head.add_child(arm)
	var cam := Camera3D.new()
	cam.near = 0.08
	cam.fov = 75
	arm.add_child(cam)
	player.position = spawn
	add_child(player)
	cam.make_current()
	_view()

func _view() -> void:
	arm.spring_length = 2.2 if third_person else 0.0
	model.visible = third_person

func _near_door() -> Variant:
	var best = null
	var dist := 1.7
	for door in doors:
		var p := v3(door.d.point)
		var flat := Vector2(p.x - player.position.x, p.z - player.position.z).length()
		if abs(p.y - player.position.y) < 1.0 and flat < dist:
			best = door
			dist = flat
	return best

func _in_doorway(door: Dictionary) -> bool:
	var c := v3(door.d.center)
	var s := v3(door.d.size)
	return abs(player.position.x - c.x) < s.x / 2 + 0.3 \
		and abs(player.position.z - c.z) < s.z / 2 + 0.3 \
		and abs(player.position.y + 0.9 - c.y) < s.y / 2 + 0.9

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		player.rotate_y(-event.relative.x * 0.0025)
		head.rotation.x = clamp(head.rotation.x - event.relative.y * 0.0025, -1.3, 1.2)
		if abs(event.relative.x) > 6:
			turning = 0.25
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.physical_keycode:
			KEY_ESCAPE:
				get_tree().quit()
			KEY_V:
				third_person = not third_person
				_view()
			KEY_SPACE:
				if player.is_on_floor():
					player.velocity.y = JUMP
			KEY_E:
				var door = _near_door()
				if door and not (door.target > 0.5 and _in_doorway(door)):
					door.target = 0.0 if door.target > 0.5 else 1.0
					_play("DoorInteract")
					one_shot = 1.0

func _play(n: String) -> void:
	if anim and anim.has_animation(n) and anim.current_animation != n:
		anim.play(n, 0.2)

func _physics_process(delta: float) -> void:
	if water:
		water.uv1_offset += Vector3(0.02, 0.013, 0) * delta
	for door in doors:
		if door.t != door.target:
			door.t = move_toward(door.t, door.target, delta / 0.9)
			_pose_door(door)
			# no collision while moving, solid again when fully open or closed
			door.shape.disabled = door.t > 0.02 and door.t < 0.98
	var input := Vector2(
		float(Input.is_physical_key_pressed(KEY_D)) - float(Input.is_physical_key_pressed(KEY_A)),
		float(Input.is_physical_key_pressed(KEY_S)) - float(Input.is_physical_key_pressed(KEY_W))
	).limit_length()
	var running := Input.is_physical_key_pressed(KEY_SHIFT)
	var speed := RUN if running else WALK
	var dir := player.global_transform.basis * Vector3(input.x, 0, input.y)
	player.velocity.x = move_toward(player.velocity.x, dir.x * speed, 12.0 * delta)
	player.velocity.z = move_toward(player.velocity.z, dir.z * speed, 12.0 * delta)
	if not player.is_on_floor():
		player.velocity.y -= GRAVITY * delta
	var before := player.position.y
	player.move_and_slide()
	if player.position.y < -3.0:
		player.position = Vector3(0.9, 1.0, 3.0)
		player.velocity = Vector3.ZERO
	var moving := input.length() > 0.1
	var climbing: bool = moving and player.is_on_floor() and abs(player.position.y - before) > 0.004
	one_shot -= delta
	turning -= delta
	if moving:
		one_shot = 0.0
		_play("StairClimb" if climbing else ("Run" if running else "Walk"))
	elif was_moving:
		_play("Stop")
		one_shot = 0.65
	elif one_shot <= 0.0:
		_play("Turn" if turning > 0.0 else "Idle")
	was_moving = moving
	var near = _near_door()
	hint.text = "WASD move | Shift run | Space jump | V view | Esc quit" + ("\nPress E to use the door" if near else "")
'''


def to_godot(p):
    return [round(p[0], 4), round(p[2], 4), round(-p[1], 4)]


def write_godot(folder):
    data = dict(spawn=to_godot((X(1.3), -Y(6.3), FFL0 + 0.05)),
                lights=[to_godot(p) for p in room_lights()], doors=[],
                outdoor=[dict(d, p=to_godot(d['p'])) for d in outdoor_lights()])
    for d in DOORS:
        x0, y0, z0, x1, y1, z1 = d['box']
        out = dict(type=d['type'], point=to_godot(d['point']),
                   center=to_godot(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)),
                   size=[round(x1 - x0, 4), round(z1 - z0 - 0.02, 4), round(y1 - y0, 4)])
        if d['type'] == "hinge":
            out.update(hinge=to_godot(d['hinge']), angle=d['angle'], nodes=[d['node']])
        elif d['type'] == "slide":
            out.update(move=to_godot(d['move']), nodes=d['nodes'])
        else:
            out.update(travel=d['travel'], top=d['top'], nodes=[p['node'] for p in d['panels']])
        data['doors'].append(out)
    for name, text in (("project.godot", PROJECT_GODOT), ("main.tscn", MAIN_TSCN),
                       ("walkthrough.gd", WALKTHROUGH_GD),
                       ("scene.json", json.dumps(data, indent=1))):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as fh:
            fh.write(text)


# ---------------------------------------------------------------------
# Checks, exports, README
# ---------------------------------------------------------------------
def check(ok, text):
    CHECKS.append((bool(ok), text))


def run_checks(rig, out, files):
    names = [r['name'] for r in REGISTRY]
    for part in ("Foundation", "GroundFloor_Slab", "FirstFloor_Slab", "Roof_Slab",
                 "Balcony_Slab", "Stair_Landing", "Garage_ConcreteFloor"):
        check(part in names, f"Villa component present: {part}")
    check(all(b in rig.data.bones for b in BONES), "Character rig has all bones")
    for n in poses():
        check(n in ACTIONS and has_keys(ACTIONS[n][0]), f"Action has keyframes: {n}")
    top = max(v.co.z for v in bpy.data.objects["Villa_Man_Body"].data.vertices)
    check(abs(top - CHAR_H) < 0.03, f"Character height {top:.2f} m")
    check(len(DOORS) > 15, f"{len(DOORS)} door definitions created (operation not tested)")
    blocked = [d['name'] for d in DOORS if d['type'] == "hinge" and not d['swing_clear']]
    check(not blocked, f"Hinge leaf box clear at 90 degrees, handles ignored {blocked}")
    check(any(c[0] == "Stair_Ramp_A" for c in COLLIDERS) and
          any(c[0] == "Stair_Ramp_B" for c in COLLIDERS), "Both stair ramps exist")
    check(RISE / GOING < 1.0, "Stair slope is below 45 degrees")
    bad = check_path()
    check(not bad, f"Route clear of collision boxes (geometry only, no physics) {bad[:4]}")
    for f in files:
        check(os.path.isfile(f) and os.path.getsize(f) > 0, f"File written and not empty (contents not inspected): {os.path.basename(f)}")
    lines = [f"QA REPORT - Blender {bpy.app.version_string}", "",
             "CHECKED AUTOMATICALLY IN THIS RUN (data and files only)"]
    lines += [f"[{'PASS' if ok else 'FAIL'}] {t}" for ok, t in CHECKS]
    lines += ["", "NOT VERIFIED - check by hand in Blender",
              "Skin deformation, animation playback, door previews, materials, camera",
              "framing, rendering, and re-importing each exported file.",
              "", "NOT VERIFIED - needs Godot",
              "Project loads, scripts run, keyboard and mouse control, collision, stairs,",
              "doors, character animation, jumping.", ""]
    with open(os.path.join(out, "TEST_REPORT.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


README = """MODERN LUXURY VILLA - INTERACTIVE EXPERIENCE

GODOT WALKTHROUGH (free, Godot 4.2 or newer)
1. Open Godot > Import > choose godot/project.godot.
2. Wait for the models to import, then press F5.
WASD move, mouse look, Shift run, Space jump, E door, V first/third person, Esc quit.

BLENDER
Open the .blend. Press Space to play the timeline: a scripted character walkthrough
with door animations, and 10 cameras that switch on timeline markers.
For video: Output Properties > set an output folder, format FFmpeg video, MPEG-4;
then Render > Render Animation. Keyboard control does NOT work in Blender.

FILES
.blend      everything, editable
villa.fbx   architecture, furniture, doors (with preview door keys)
villa.obj   static geometry only: no rig, animation, lights or cameras
godot/      villa.glb, exterior.glb, villa_collision.glb, character.glb (rig + 7 actions), scripts
character.fbx  rig and actions
*_LOD1.glb     merged model without small details
*_collision.fbx  UCX boxes (stairs are step boxes; Godot uses ramps)
cameras.fbx    camera keyframes (timeline-marker switching does not transfer)

Character is a stylised placeholder. To replace it, rig your model (for example with
Blender's Rigify or a free auto-rigging service you are licensed to use), name the
animations Idle, Walk, Run, Turn, Stop, StairClimb, DoorInteract, make it 1.75 m tall,
and export it over godot/character.glb.
"""


def export_project(rig, body, out):
    godot = os.path.join(out, "godot")
    os.makedirs(godot, exist_ok=True)
    arch_cols = {COLLECTIONS[n[:2]] for n in COLLECTION_NAMES[:13]}
    arch = [o for o in SCENE.objects if any(c in arch_cols for c in o.users_collection)]
    cams = list(COLLECTIONS["18"].objects)
    cols = list(COLLECTIONS["17"].objects)
    files = []

    def do(path, fn):
        files.append(path)
        attempt(os.path.basename(path), fn)

    def glb(path, objs):
        select_only(objs)
        safe_op(bpy.ops.export_scene.gltf, filepath=path, export_format='GLB', use_selection=True,
                                  export_apply=True, export_animations=False)

    def fbx(path, objs, types, anim=True):
        select_only(objs)
        safe_op(bpy.ops.export_scene.fbx, filepath=path, use_selection=True, object_types=types,
                                 use_mesh_modifiers=True, bake_anim=anim, path_mode='COPY',
                                 add_leaf_bones=False, embed_textures=True,
                                 apply_scale_options='FBX_SCALE_UNITS')

    SCENE.frame_set(1)      # everything closed
    p = os.path.join(godot, "character.glb")
    do(p, lambda: export_character(rig, body, p))
    p2 = os.path.join(out, "character.fbx")
    do(p2, lambda: fbx(p2, [rig, body], {'ARMATURE', 'MESH'}))
    p3 = os.path.join(godot, "villa.glb")
    do(p3, lambda: glb(p3, arch))
    ext_cols = {COLLECTIONS[n] for n in ("21", "22", "23")}
    ext = [o for o in SCENE.objects if any(c in ext_cols for c in o.users_collection)]
    p5 = os.path.join(godot, "exterior.glb")
    do(p5, lambda: glb(p5, ext))
    p6 = os.path.join(out, "exterior.fbx")
    do(p6, lambda: fbx(p6, ext, {'MESH', 'EMPTY'}, anim=False))
    p4 = os.path.join(godot, "villa_collision.glb")
    do(p4, lambda: glb(p4, cols))
    return files, arch, cams, fbx, do


def build_interactive():
    for store in (REGISTRY, WALLS, DOORS, COLLIDERS, CHECKS):
        store.clear()
    MATS.clear()
    ACTIONS.clear()
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    prepare_scene()
    SCENE.timeline_markers.clear()
    SCENE.render.fps = FPS
    out = unique_dir(OUTPUT_DIR)
    tex = os.path.join(out, "textures")
    os.makedirs(tex, exist_ok=True)

    print("Stage 1: villa")
    create_materials(tex)
    build_slabs(); define_walls(); build_walls(); build_columns_and_beams(); build_stair()
    build_balcony_and_terrace(); build_roof(); build_pergola(); build_facade_details()
    build_fitted()
    build_exterior()
    quality_check()
    print("Stage 2: furniture, doors, collision")
    build_furniture()
    register_doors()
    build_colliders()
    create_collision_objects()
    print("Stage 3: character and animations")
    rig, body = build_character()
    build_actions(rig)
    files, arch, cams, fbx, do = export_project(rig, body, out)
    write_godot(os.path.join(out, "godot"))
    print("Stage 4: walkthrough, cameras, lights")
    end = animate_walkthrough(rig)
    end = demo_other_doors(end)
    build_cameras()
    build_lights()
    SCENE.frame_start, SCENE.frame_end = 1, max(end, SHOT * len(camera_shots()))

    print("Stage 5: exports and checks")
    p = os.path.join(out, "villa.fbx")
    do(p, lambda: (SCENE.frame_set(1), fbx(p, arch, {'MESH', 'EMPTY'})))
    q = os.path.join(out, "villa.obj")
    do(q, lambda: (SCENE.frame_set(1), select_only(arch), export_obj(q)))
    c = os.path.join(out, "cameras.fbx")
    do(c, lambda: fbx(c, cams, {'CAMERA'}))
    SCENE.frame_set(1)
    lod = os.path.join(out, PROJECT + "_LOD1.glb")
    do(lod, lambda: export_lod1(lod))
    ucx = os.path.join(out, PROJECT + "_collision.fbx")
    do(ucx, lambda: export_collision(ucx))
    b = os.path.join(out, PROJECT + ".blend")
    do(b, lambda: bpy.ops.wm.save_as_mainfile(filepath=b, copy=True, compress=True))
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(README)
    run_checks(rig, out, files)
    print("Done. Output folder:", out)



# =====================================================================
# STAGE 3: interiors, pool, garden, driveway (additions only)
# =====================================================================
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Modern_Luxury_Villa_Stage3_Export")
COLLECTION_NAMES = COLLECTION_NAMES + ["21_GARDEN", "22_POOL", "23_DRIVEWAY_GATE"]

PLOT_X, PLOT_Y, ROAD_Y = 15.0, 19.0, -21.0
POOL = (-7.0, 3.0, 11.0, 16.4)          # x0, x1, y0, y1 of the excavation

_stage2_materials = create_materials
_stage2_furniture = build_furniture
_stage2_item = furniture_item
_stage2_colliders = build_colliders
_stage2_doors = register_doors
_stage2_lights = build_lights
_stage2_checks = run_checks


def create_materials(folder):
    global TEXTURE_SIZE
    _stage2_materials(folder)
    full, TEXTURE_SIZE = TEXTURE_SIZE, min(TEXTURE_SIZE, 512)   # smaller maps outdoors
    f = folder
    make_material("grass", "Grass", (0.24, 0.40, 0.14), 0.95, variation=0.25, bump=2.0, tile=3.0, folder=f)
    make_material("paving", "Paving_Stone", (0.55, 0.53, 0.50), 0.80, pattern="tile", tile=1.6, folder=f)
    make_material("fabric", "Fabric", (0.55, 0.47, 0.40), 0.95, variation=0.08, bump=1.5, tile=0.8, folder=f)
    make_material("leaf", "Foliage", (0.16, 0.35, 0.12), 0.85, variation=0.3, folder=f)
    make_material("flower", "Flower", (0.80, 0.30, 0.38), 0.80, variation=0.1, folder=f)
    make_material("bark", "Bark", (0.30, 0.21, 0.14), 0.95, variation=0.25, bump=2.0, folder=f)
    make_material("rubber", "Rubber_Floor", (0.09, 0.09, 0.10), 0.90, variation=0.15, folder=f)
    make_material("water", "Pool_Water", (0.30, 0.72, 0.80), 0.03, pattern="glass")
    make_material("led", "LED_Strip", (1.0, 0.72, 0.40), 0.5, pattern="glass")
    TEXTURE_SIZE = full
    bsdf = next(n for n in MATS["led"].node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.0)
    set_input(bsdf, ["Emission Color", "Emission"], (1.0, 0.72, 0.40, 1.0))
    set_input(bsdf, ["Emission Strength"], 3.0)


# ---------------------------------------------------------------------
# Interiors
# ---------------------------------------------------------------------
def furniture_item(name, parts, mat):
    if not name.startswith(("Bed_Guest", "Study_")):   # now theatre and gym
        _stage2_item(name, parts, mat)


def decor(name, parts, mat, col="13"):
    """Non-colliding dressing: rugs, curtains, art."""
    boxes_obj(name, [(X(a), Y(c), e, X(b), Y(d), f) for a, b, c, d, e, f in parts],
              mat, col, detail=True)


def build_furniture():
    _stage2_furniture()
    g, f = FFL0 + 0.008, FFL1 + 0.008
    item = furniture_item

    def rug(name, x0, x1, y0, y1, floor, mat="fabric"):
        decor(name, [(x0, x1, y0, y1, floor, floor + 0.006)], mat)

    def curtain(name, axis, line, u0, u1, floor, mat="fabric"):
        folds = []
        for i in range(int((u1 - u0) / 0.14)):
            a, d = u0 + i * 0.14, 0.025 * (i % 2)
            if axis == 'x':
                folds.append((a, a + 0.12, line + d, line + d + 0.03, floor + 0.02, floor + 2.65))
            else:
                folds.append((line + d, line + d + 0.03, a, a + 0.12, floor + 0.02, floor + 2.65))
        decor(name, folds, mat)

    def wardrobe(name, x0, x1, y0, y1, floor):
        item(name, [(x0, x1, y0, y1, floor, floor + 2.3)], "wood")

    def side(name, x0, x1, y0, y1, floor):
        item(name, [(x0, x1, y0, y1, floor, floor + 0.5)], "wood")
        decor(f"{name}_Lamp", [(x0 + .18, x1 - .18, y0 + .18, y1 - .18, floor + .5, floor + .75),
                               (x0 + .08, x1 - .08, y0 + .08, y1 - .08, floor + .75, floor + .98)], "led")

    # living, dining, kitchen
    rug("Rug_Living", -7.2, -3.8, -5.0, -2.55, FFL0)
    item("Living_Armchair", [(-8.3, -7.4, -4.4, -3.5, g, g + .42), (-8.3, -8.05, -4.4, -3.5, g + .42, g + .9)], "fabric")
    for i, x in enumerate((-7.0, -6.2, -5.4)):
        item(f"Kitchen_Stool_{i + 1}", [(x - .18, x + .18, 5.5, 5.85, g, g + .65)], "wood")
    item("Kitchen_Fridge", [(-8.75, -8.05, 3.7, 4.4, g, g + 1.9)], "metal")
    decor("Kitchen_UpperCabinet", [(-8.75, -7.95, 6.93, 7.28, g + 1.5, g + 2.2)], "wood")
    for name, x, y in (("Dining", -6.4, 1.15), ("Island", -6.4, 5.0)):
        decor(f"Pendant_{name}", [(x - .01, x + .01, y - .01, y + .01, CEIL0 - .8, CEIL0),
                                  (x - .35, x + .35, y - .12, y + .12, CEIL0 - .92, CEIL0 - .8)], "alu")
    curtain("Curtain_Living_L", 'x', -7.24, -8.75, -8.3, FFL0)
    curtain("Curtain_Living_R", 'x', -7.24, -0.8, -0.25, FFL0)

    # bedrooms
    rug("Rug_Master", -6.8, -3.8, -4.4, -2.5, FFL1)
    side("Master_Nightstand", -6.75, -6.3, -1.6, -1.15, f)
    for tagname, x0, x1 in (("Bed2", -8.75, -8.3), ("Bed3", 8.3, 8.75)):
        yb = 4.0 if tagname == "Bed2" else 3.8
        side(f"{tagname}_Nightstand", x0, x1, yb + 1.85, yb + 2.3, f)
    wardrobe("Bed2_Wardrobe", -8.75, -6.8, 2.58, 3.15, f)
    wardrobe("Bed3_Wardrobe", 6.8, 8.75, 2.58, 3.15, f)
    rug("Rug_Bed2", -7.6, -5.6, 3.7, 6.2, FFL1)
    rug("Rug_Bed3", 5.6, 7.6, 3.6, 6.0, FFL1)
    curtain("Curtain_Master_L", 'x', -5.66, -8.75, -8.2, FFL1)
    curtain("Curtain_Master_R", 'x', -5.66, -3.3, -2.65, FFL1)
    rug("Rug_Lounge", -1.3, 0.8, -4.9, -3.2, FFL1)
    decor("Art_Lounge", [(-2.44, -2.41, -4.8, -3.4, f + 1.2, f + 2.0)], "wood")
    decor("Art_Lounge_Canvas", [(-2.41, -2.40, -4.7, -3.5, f + 1.3, f + 1.9)], "flower")
    for name, x, y, z in (("Guest", 2.3, 7.25, g), ("2", 2.3, 7.25, f), ("3", -3.6, 7.25, f)):
        decor(f"Mirror_Bath_{name}", [(x, x + .7, y - .01, y + .03, z + 1.15, z + 1.95)], "metal")

    # home theatre (former guest bedroom): screen on the wall with no window
    rug("Theatre_Carpet", 4.08, 8.78, 2.58, 7.28, FFL0, "rubber")
    decor("Theatre_Screen_Frame", [(5.05, 8.15, 2.56, 2.59, g + .85, g + 2.55)], "alu")
    decor("Theatre_Screen", [(5.15, 8.05, 2.59, 2.60, g + .93, g + 2.47)], "plaster")
    for row, y in enumerate((4.6, 6.15)):
        for n, x in enumerate((5.45, 6.35, 7.25)):
            item(f"Theatre_Recliner_{row + 1}_{n + 1}",
                 [(x, x + .75, y, y + .85, g, g + .42),
                  (x + .1, x + .65, y + .65, y + .9, g + .42, g + 1.05),
                  (x, x + .1, y, y + .65, g + .42, g + .62),
                  (x + .65, x + .75, y, y + .65, g + .42, g + .62)], "fabric")
    item("Theatre_Speaker_L", [(5.1, 5.4, 2.6, 2.84, g, g + .8)], "alu")
    item("Theatre_Speaker_R", [(8.3, 8.65, 2.6, 2.84, g, g + .8)], "alu")
    item("Theatre_Subwoofer", [(8.2, 8.65, 3.0, 3.45, g, g + .45)], "alu")
    for i, y in enumerate((4.2, 5.2, 6.2)):
        decor(f"Theatre_Panel_West_{i + 1}", [(4.06, 4.1, y, y + .7, g + .6, g + 2.4)], "char")
    curtain("Theatre_Blackout_Back", 'x', 7.22, 5.0, 8.0, FFL0, "char")
    curtain("Theatre_Blackout_Side", 'y', 8.72, 3.6, 6.4, FFL0, "char")
    decor("Theatre_LED", [(4.1, 8.75, 2.57, 2.61, CEIL0 - .08, CEIL0 - .05),
                          (4.1, 8.75, 7.20, 7.22, CEIL0 - .08, CEIL0 - .05)], "led")

    # gym (former study)
    rug("Gym_Rubber_Floor", 4.08, 8.78, -0.88, 2.42, FFL1, "rubber")
    item("Gym_Treadmill", [(6.7, 8.5, 1.55, 2.38, f, f + .22), (8.3, 8.4, 1.6, 1.68, f + .22, f + 1.3),
                           (8.3, 8.4, 2.25, 2.33, f + .22, f + 1.3), (8.2, 8.45, 1.6, 2.33, f + 1.3, f + 1.45)], "alu")
    item("Gym_Bike", [(5.0, 6.0, 1.85, 2.25, f, f + .12), (5.2, 5.35, 2.0, 2.1, f + .12, f + .95),
                      (5.75, 5.85, 2.0, 2.1, f + .12, f + 1.15), (5.7, 5.95, 1.85, 2.25, f + 1.15, f + 1.2)], "alu")
    item("Gym_Bench", [(7.2, 8.4, 0.45, 0.85, f + .38, f + .5), (7.3, 7.4, 0.5, 0.8, f, f + .38),
                       (8.2, 8.3, 0.5, 0.8, f, f + .38)], "char")
    item("Gym_Rack", [(7.7, 8.75, -0.86, -0.45, f, f + .9)], "metal")
    for i in range(5):
        x = 7.8 + i * .18
        decor(f"Gym_Dumbbell_{i + 1}", [(x, x + .12, -0.82, -0.72, f + .9, f + 1.02),
                                        (x + .04, x + .08, -0.72, -0.60, f + .94, f + .98),
                                        (x, x + .12, -0.60, -0.50, f + .9, f + 1.02)], "alu")
    decor("Gym_Mat", [(4.6, 6.2, -0.5, 0.25, f, f + .02)], "leaf")
    decor("Gym_Mirror", [(4.2, 8.7, 2.42, 2.44, f + .3, f + 2.2)], "metal")
    decor("Gym_TV", [(4.06, 4.1, 1.5, 2.3, f + 1.3, f + 1.8)], "alu")


# ---------------------------------------------------------------------
# Exterior: ground, pool, driveway, garden
# ---------------------------------------------------------------------
def collider_ramp_x(name, y0, y1, xa, za, xb, zb):
    """Ramp that climbs along X (pool steps)."""
    (p, zp), (q, zq) = sorted(((xa, za), (xb, zb)))
    v = [(p, y0, zp - .2), (q, y0, zq - .2), (q, y1, zq - .2), (p, y1, zp - .2),
         (p, y0, zp), (q, y0, zq), (q, y1, zq), (p, y1, zp)]
    COLLIDERS.append((name, v, list(BOX_FACES), None))


def build_ground():
    house = (-X(9), X(9), -Y(7.5), Y(7.5))
    plot = (-PLOT_X, PLOT_X, ROAD_Y, PLOT_Y)
    paved = [(3.3, 8.7, -PLOT_Y, house[2]), (0.3, 2.7, -PLOT_Y, house[2]),
             (-9.0, 5.0, 9.3, 18.0), (-PLOT_X, PLOT_X, ROAD_Y, -PLOT_Y)]
    hole = [house, POOL]
    region_solid("Site_Lawn", [plot], hole + paved, -0.2, 0.0, "grass", "21", collide=True)
    region_solid("Site_Paving", paved, hole, -0.2, 0.0, "paving", "23", collide=True)


def build_pool():
    x0, x1, y0, y1 = POOL
    d = -1.4

    def shell(name, a, b, c, e, z0, z1, mat="tile"):
        box(name, a, b, c, e, z0, z1, mat, "22", collide=True)

    shell("Pool_Floor", x0, x1, y0, y1, d - .2, d)
    shell("Pool_Wall_W", x0, x0 + .2, y0, y1, d, 0.0)
    shell("Pool_Wall_E", x1 - .2, x1, y0, y1, d, 0.0)
    shell("Pool_Wall_S", x0 + .2, x1 - .2, y0, y0 + .2, d, 0.0)
    shell("Pool_Infinity_Edge", x0 + .2, x1 - .2, y1 - .6, y1 - .4, d, -0.08, "char")
    shell("Pool_Trough_Floor", x0 + .2, x1 - .2, y1 - .4, y1 - .2, d, -0.35, "char")
    shell("Pool_Trough_Wall", x0 + .2, x1 - .2, y1 - .2, y1, d, 0.0, "paving")
    box("Pool_Water", x0 + .2, x1 - .2, y0 + .2, y1 - .6, -0.09, -0.07, "water", "22", detail=True)
    for k in range(3):
        a = x0 + .2 + .45 * k
        box(f"Pool_Step_{k + 1}", a, a + .45, y0 + .2, y0 + 1.8, d, -.35 * (k + 1), "tile", "22")
    collider_ramp_x("Pool_Steps_Ramp", y0 + .2, y0 + 1.8, x0 + .2 + 1.8, d, x0 + .2, 0.0)
    for i, x in enumerate((-5.0, -2.5, 0.0, 2.0)):
        box(f"Pool_Light_{i + 1}", x - .12, x + .12, y0 + .2, y0 + .23, -.75, -.55, "led", "22", detail=True)
    for i, y in enumerate((12.0, 14.0)):
        boxes_obj(f"Pool_Lounger_{i + 1}", [(3.4, y, 0.0, 5.0, y + .7, .35), (4.6, y, .35, 5.0, y + .7, .8)],
                  "wood", "22", collide=True)


def build_entrance_and_boundary():
    h = 1.8
    for name, a in (("West", (-PLOT_X, -PLOT_X + .2, -PLOT_Y, PLOT_Y)),
                    ("East", (PLOT_X - .2, PLOT_X, -PLOT_Y, PLOT_Y)),
                    ("North", (-PLOT_X + .2, PLOT_X - .2, PLOT_Y - .2, PLOT_Y)),
                    ("Front_A", (-PLOT_X + .2, .3, -PLOT_Y, -PLOT_Y + .2)),
                    ("Front_B", (2.7, 3.3, -PLOT_Y, -PLOT_Y + .2)),
                    ("Front_C", (8.7, PLOT_X - .2, -PLOT_Y, -PLOT_Y + .2))):
        box(f"Boundary_Wall_{name}", a[0], a[1], a[2], a[3], 0.0, h, "white", "23", collide=True)
    # garage approach: a wedge from the drive up to the garage floor
    front = -Y(7.5)
    a, b, lo, hi = X(3.6), X(8.4), front - 1.4, front
    v = [(a, lo, 0), (b, lo, 0), (b, hi, 0), (a, hi, 0), (a, hi, .32), (b, hi, .32)]
    new_obj("Driveway_Ramp", v, [(0, 3, 2, 1), (2, 3, 4, 5), (0, 1, 5, 4), (0, 4, 3), (1, 2, 5)],
            "paving", "23")
    collider_ramp("Driveway_Ramp", a, b, lo, 0.0, hi, 0.32)
    # decks outside the two ground floor sliding doors
    for name, x0, x1, wall_y, s in (("Front_Deck", -X(8.6), -0.1, front, -1),
                                    ("Rear_Deck", X(-5.0), X(1.0), Y(7.5), 1)):
        def span(a_, b_):
            return sorted((wall_y + s * a_, wall_y + s * b_))
        box(name, x0, x1, *span(0, 1.8), 0.0, FFL0, "wood", "21", collide=True)
        for k in range(2):
            box(f"{name}_Step_{k + 1}", x0, x1, *span(1.8 + .35 * k, 2.15 + .35 * k),
                0.0, FFL0 - .15 * (k + 1), "paving", "21")
        collider_ramp(f"{name}_Ramp", x0, x1, wall_y + s * 2.85, 0.0, wall_y + s * 1.8, FFL0)


def build_gates():
    y = -PLOT_Y + .25
    bars = [(3.3 + i * .3, y, .08, 3.36 + i * .3, y + .06, 1.6) for i in range(18)]
    bars += [(3.3, y, 1.6, 8.7, y + .06, 1.68), (3.3, y, .05, 8.7, y + .06, .08)]
    boxes_obj("Gate_Vehicle", bars, "alu", "23")
    DOORS.append(dict(name="Gate_Vehicle", type="slide", move=(5.4, 0, 0), nodes=["Gate_Vehicle"],
                      point=(6.0, y, 0.0), box=(3.3, y, 0.0, 8.7, y + .06, 1.68)))
    hinge = (.34, y, 0.0)
    bars = [(.34 + i * .28, y, .08, .40 + i * .28, y + .05, 1.6) for i in range(9)]
    bars += [(.34, y, 1.6, 2.66, y + .05, 1.68), (.34, y, .05, 2.66, y + .05, .08)]
    boxes_obj("Gate_Pedestrian", bars, "alu", "23", origin=hinge)
    DOORS.append(dict(name="Gate_Pedestrian", type="hinge", node="Gate_Pedestrian", hinge=hinge,
                      angle=math.radians(90), point=(1.5, y, 0.0), swing_clear=True,
                      box=(.34, y, 0.0, 2.66, y + .05, 1.68)))


def blob(verts, faces, c, r, seg=8, rings=5):
    """Low-poly closed sphere used for foliage."""
    k = len(verts)
    verts.append((c[0], c[1], c[2] - r))
    for j in range(1, rings):
        a = math.pi * j / rings - math.pi / 2
        for i in range(seg):
            b = 2 * math.pi * i / seg
            verts.append((c[0] + r * math.cos(a) * math.cos(b), c[1] + r * math.cos(a) * math.sin(b),
                          c[2] + r * math.sin(a)))
    verts.append((c[0], c[1], c[2] + r))
    top = len(verts) - 1
    for i in range(seg):
        n = (i + 1) % seg
        faces.append((k, k + 1 + n, k + 1 + i))
        last = k + 1 + (rings - 2) * seg
        faces.append((last + i, last + n, top))
        for j in range(rings - 2):
            a = k + 1 + j * seg
            faces.append((a + i, a + n, a + seg + n, a + seg + i))


def plant_mesh(name, stem, blobs):
    """One shared mesh: a square stem plus foliage balls. Reused by every instance."""
    verts, faces, slots = [], [], []
    mats = []

    def use(mat):
        if mat not in mats:
            mats.append(mat)
        return mats.index(mat)

    if stem:
        r, h = stem
        verts += [(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0),
                  (-r, -r, h), (r, -r, h), (r, r, h), (-r, r, h)]
        faces += list(BOX_FACES)
        slots += [use("bark")] * 6
    for c, r, mat in blobs:
        before = len(faces)
        blob(verts, faces, c, r)
        slots += [use(mat)] * (len(faces) - before)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    for m in mats:
        me.materials.append(MATS[m])
    uv, li = me.uv_layers.new(name="UVMap"), 0
    for fi, f in enumerate(faces):
        me.polygons[fi].material_index = slots[fi]
        pts = [verts[i] for i in f]
        n = face_normal(pts)
        for p in pts:
            uv.data[li].uv = box_uv(p, n, 1.0)
            li += 1
    return me


def scatter(mesh, name, col, spots, solid=None):
    """Linked duplicates share one mesh (instancing). solid=(half width, height)."""
    for i, (x, y, z, s) in enumerate(spots):
        ob = tag(bpy.data.objects.new(f"{name}_{i + 1:03d}", mesh), col)
        ob.location, ob.scale = (x, y, z), (s, s, s)
        if solid:
            w, h = solid[0] * s, solid[1] * s
            collider_box(f"{name}_{i + 1:03d}", (x - w, y - w, z, x + w, y + w, z + h))


def outdoor_spots():
    trees = [(x, y, 0.0, s) for x, y, s in (
        (-12.5, -16, 1.1), (-12.5, -10, .9), (-12.5, 0, 1.0), (-12.5, 8, 1.15), (-12.5, 15, 1.0),
        (12.5, -15, 1.0), (12.5, -6, .9), (12.5, 3, 1.1), (12.5, 11, 1.0), (9.0, 16, .9), (-5, -16, .85))]
    shrubs = [(-13.8, -17.5 + 2.2 * i, 0.0, 1.0) for i in range(17)]
    shrubs += [(13.8, -17.5 + 2.2 * i, 0.0, 1.0) for i in range(17)]
    flowers = [(-8.5 + .6 * i, -11.8, 0.0, 1.0) for i in range(8)]
    flowers += [(-.6, -17.5 + .7 * i, 0.0, 1.0) for i in range(9)]
    lamps = [(x, y, 0.0, 1.0) for x, y in ((3.0, -16), (3.0, -12), (9.0, -16), (9.0, -12), (0.0, -14),
                                           (0.0, -10), (-9.5, 10), (-9.5, 17), (5.5, 10), (5.5, 17))]
    tufts = [(-11 + (i % 14) * .75 + .2 * ((i * 7) % 3), -17 + (i // 14) * .9, 0.0, 1.0)
             for i in range(56)]
    return trees, shrubs, flowers, lamps, tufts


def build_garden():
    trees, shrubs, flowers, lamps, tufts = outdoor_spots()
    tree = plant_mesh("MLV_Tree", (.14, 2.2), [((0, 0, 2.9), 1.15, "leaf"), ((.6, .2, 2.5), .8, "leaf"),
                                               ((-.55, -.3, 2.6), .85, "leaf")])
    shrub = plant_mesh("MLV_Shrub", None, [((0, 0, .35), .45, "leaf"), ((.3, .1, .25), .3, "leaf")])
    flower = plant_mesh("MLV_Flowers", None, [((0, 0, .08), .14, "leaf"), ((0, 0, .24), .08, "flower"),
                                              ((.14, .08, .2), .06, "flower")])
    lamp = plant_mesh("MLV_GardenLamp", (.04, .6), [((0, 0, .66), .09, "led")])
    tuft = plant_mesh("MLV_GrassTuft", None, [((0, 0, .03), .07, "grass")])
    pot = plant_mesh("MLV_IndoorPlant", (.09, .4), [((0, 0, .75), .34, "leaf")])
    scatter(tree, "Tree", "21", trees, solid=(.14, 2.2))
    scatter(shrub, "Shrub", "21", shrubs, solid=(.35, .7))
    scatter(flower, "Flowers", "21", flowers)
    scatter(lamp, "Garden_Lamp", "21", lamps, solid=(.05, .75))
    scatter(tuft, "Grass_Tuft", "21", tufts)
    scatter(pot, "Indoor_Plant", "13", [(X(-8.45), Y(-1.5), FFL0, 1.0), (X(-.6), Y(-6.7), FFL0, 1.0),
                                        (X(2.5), Y(1.5), FFL1, 1.0)], solid=(.2, 1.0))
    for i, z in enumerate((-9.0, -6.0, -3.0)):    # stepping stones across the front lawn
        box(f"Garden_Stone_{i + 1}", z, z + 1.0, -12.8, -12.2, 0.0, 0.02, "stone", "21")
    boxes_obj("Garden_Bench", [(-9.0, -14.9, .38, -7.4, -14.4, .46), (-9.0, -15.0, .46, -7.4, -14.9, .95),
                               (-8.9, -14.85, 0.0, -8.75, -14.5, .38), (-7.65, -14.85, 0.0, -7.5, -14.5, .38)],
              "wood", "21", collide=True)
    box("Garden_Table", -8.6, -7.8, -13.9, -13.4, 0.0, .45, "stone", "21", collide=True)


# ---------------------------------------------------------------------
# Hooks into collision, doors, lights, checks
# ---------------------------------------------------------------------
def register_doors():
    _stage2_doors()
    build_gates()


def build_colliders():
    _stage2_colliders()
    # the old invisible walls around the house are replaced by the real plot boundary
    COLLIDERS[:] = [c for c in COLLIDERS if not (c[0].startswith("Boundary_") and c[0][9:].isdigit())]
    collider_box("Gate_Ped_Frame", (2.66, -PLOT_Y, 0.0, 2.7, -PLOT_Y + .2, 1.8))
    collider_box("World_Edge", (-PLOT_X, ROAD_Y - .1, 0.0, PLOT_X, ROAD_Y, 3.0))


def outdoor_lights():
    out = [dict(p=(x, y, .7), c=(1.0, .75, .45), e=0.8, r=4.0) for x, y, _z, _s in outdoor_spots()[3]]
    out += [dict(p=(x, 11.6, -.6), c=(.2, .7, 1.0), e=2.0, r=5.0) for x in (-5.0, -2.5, 0.0, 2.0)]
    return out


def build_lights():
    _stage2_lights()
    for i, d in enumerate(outdoor_lights()):
        light = bpy.data.lights.new(f"Outdoor_Light_{i + 1:02d}", 'POINT')
        light.energy, light.color = 25.0 * d['e'], d['c']
        tag(bpy.data.objects.new(light.name, light), "20").location = d['p']


def walk_reach(start, step=0.15, radius=0.22):
    """2.5D flood fill over the collision data with all doors open.
    Returns the set of (x, y, height) a person-sized box can reach. Not a physics test."""
    cells = {}
    for _name, v, _f, b in COLLIDERS:
        xs, ys = [p[0] for p in v], [p[1] for p in v]
        item = (min(xs), max(xs), min(ys), max(ys), v, b)
        for i in range(int((item[0] - radius) // 1), int((item[1] + radius) // 1) + 1):
            for j in range(int((item[2] - radius) // 1), int((item[3] + radius) // 1) + 1):
                cells.setdefault((i, j), []).append(item)

    def top(item, x, y):
        x0, x1, y0, y1, v, b = item
        if b:
            return b[5]
        t = v[4:]                       # ramp: interpolate its sloped top
        if abs(t[0][2] - t[1][2]) > 1e-6:
            return t[0][2] + (t[1][2] - t[0][2]) * (x - x0) / (x1 - x0)
        return t[0][2] + (t[3][2] - t[0][2]) * (y - y0) / (y1 - y0)

    def stand(x, y, z):
        near = cells.get((int(x // 1), int(y // 1)), [])
        tops = [top(c, x, y) for c in near if c[0] <= x <= c[1] and c[2] <= y <= c[3]]
        tops = [t for t in tops if z - 0.5 <= t <= z + 0.22]
        if not tops:
            return None
        s = max(tops)
        for x0, x1, y0, y1, _v, b in near:
            if b and x + radius > x0 and x - radius < x1 and y + radius > y0 \
                    and y - radius < y1 and b[2] < s + CHAR_H and b[5] > s + 0.25:
                return None
        return s

    i0, j0 = round(start[0] / step), round(start[1] / step)
    queue, seen, out = [(i0, j0, start[2])], {(i0, j0, round(start[2] * 4))}, []
    while queue:
        i, j, z = queue.pop()
        out.append((i * step, j * step, z))
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            s = stand(a * step, b * step, z)
            if s is not None and (a, b, round(s * 4)) not in seen:
                seen.add((a, b, round(s * 4)))
                queue.append((a, b, s))
    return out


def reach_targets():
    g, f = FFL0, FFL1
    t = dict(living=(-3, -5, g), dining=(-4.8, 2.5, g), kitchen=(-6.5, 4.2, g), theatre=(4.7, 5.5, g),
             utility=(6, 1, g), garage=(6, -4, .3), guest_bath=(2.8, 5.5, g), lounge=(.5, -2.5, f),
             master=(-7.5, -3, f), ensuite=(-7, .5, f), bedroom_2=(-5.3, 3.5, f), bedroom_3=(5.3, 4.5, f),
             bath_2=(2.8, 5.5, f), bath_3=(-2.5, 5.5, f), gym=(5.5, .8, f), terrace=(6, -5.5, f),
             balcony=(-3, -6.8, f))
    t = {k: (X(a), Y(b), c) for k, (a, b, c) in t.items()}
    t.update(driveway=(6, -14, 0), road=(1.5, -20, 0), front_lawn=(-6, -13, 0), pool_deck=(4, 10, 0),
             pool_floor=(-1, 13, -1.4), side_garden=(-11, 4, 0))
    return t


def missing_targets():
    reached = walk_reach((X(1.3), -Y(6.3), FFL0))
    return [name for name, (x, y, z) in reach_targets().items()
            if not any(abs(a - x) < .5 and abs(b - y) < .5 and abs(c - z) < .3 for a, b, c in reached)]


def run_checks(rig, out, files):
    names = [r['name'] for r in REGISTRY]
    for part in ("Site_Lawn", "Site_Paving", "Pool_Water", "Pool_Floor", "Gate_Vehicle",
                 "Driveway_Ramp", "Theatre_Screen", "Gym_Treadmill"):
        check(part in names, f"Stage 3 component present: {part}")
    missing = missing_targets()
    check(not missing, "Rooms and outdoor areas connected in collision data, doors open "
                       f"(grid simulation, not physics). Not reached: {missing}")
    _stage2_checks(rig, out, files)


def build_exterior():
    build_ground()
    build_pool()
    build_entrance_and_boundary()
    build_garden()


if __name__ == "__main__":
    build_interactive()
