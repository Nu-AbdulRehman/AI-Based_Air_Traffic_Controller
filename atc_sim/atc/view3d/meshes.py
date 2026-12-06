"""Low-poly surface models for the 3D replay (10 section 1). All greyscale; units are NM."""
import numpy as np

Z_EXAGGERATION = 5.0
FT_PER_NM = 6076.12

# aircraft: tetra fuselage + two wing triangles + tail fin (10 vertices, 7 triangles), nose along +x
AC_VERTS = np.array([
    [0.9, 0, 0], [-0.9, 0, 0], [0, 0, 0.2], [0, 0, -0.14],          # nose, tail, top, bottom
    [-0.5, 1.0, 0], [-0.5, -1.0, 0], [0.2, 0, 0], [-0.25, 0, 0],    # wing tips, wing roots
    [-0.85, 0, 0.55], [-0.4, 0, 0.05],                              # fin
], dtype=float)
AC_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3], [6, 4, 7], [6, 5, 7], [1, 8, 9]])

GROUND = "rgb(120,120,120)"
RUNWAY_LEN = 2.2      # NM, drawn from the threshold (x = 0) down the runway (+x)
RUNWAY_W = 0.35       # drawn wider than true scale
SEG_NAMES = ["threshold", "touchdown", "mid", "far_end"]


def ground_quad(half=45.0):
    v = np.array([[-half, -half, -0.02], [half, -half, -0.02], [half, half, -0.02], [-half, half, -0.02]])
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def runway_quads():
    """4 segment quads (2 triangles each): returns vertices (16 x 3) and faces (8 x 3)."""
    verts, faces = [], []
    seg = RUNWAY_LEN / 4.0
    for i in range(4):
        x0, x1 = i * seg, (i + 1) * seg
        b = len(verts)
        verts += [[x0, -RUNWAY_W / 2, 0.0], [x1, -RUNWAY_W / 2, 0.0], [x1, RUNWAY_W / 2, 0.0], [x0, RUNWAY_W / 2, 0.0]]
        faces += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return np.array(verts, dtype=float), np.array(faces)


def aircraft_vertices(x, y, alt_ft, heading_rad, pitch_rad=0.0, scale=1.0):
    """World vertices of one aircraft mesh."""
    c, s = np.cos(heading_rad), np.sin(heading_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    v = AC_VERTS * scale
    pitched = np.stack([v[:, 0] * cp + v[:, 2] * sp, v[:, 1], -v[:, 0] * sp + v[:, 2] * cp], axis=1)
    rot = np.stack([pitched[:, 0] * c - pitched[:, 1] * s, pitched[:, 0] * s + pitched[:, 1] * c, pitched[:, 2]], axis=1)
    z = alt_ft / FT_PER_NM * Z_EXAGGERATION
    return rot + np.array([x, y, z])
