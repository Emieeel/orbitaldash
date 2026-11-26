"""Dash app for interactive molecular orbital visualization.

This module wires together geometry, orbital evaluation, and Plotly/Dash to
provide a browser-based UI for exploring orbitals as isosurfaces alongside a
ball-and-stick molecular view.

Key functions:
    - :func:`build_figure`: Compose molecule and orbital isosurfaces.
    - :func:`launch_app`: Create and run the Dash server.

Rendering pipeline (built for smooth trajectory playback):
    - The server turns orbital volumes into triangle meshes (:mod:`orbitaldash.mesh`) and
      sends the meshes of *all* frames for the current settings in one compact bundle
      (base64 float32/int32) to a ``dcc.Store``.
    - Clientside (JavaScript) callbacks build the figure for the selected frame from that
      bundle, move the PES marker and update the orbital marks, so changing or playing
      frames makes no server request at all.
    - Volumes and meshes are cached in memory (LRU), and neighbouring orbitals are prefetched.
"""

import base64
import json
import threading
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any, Callable
import logging
import inspect
from pathlib import Path

from scipy.ndimage import correlate1d

from .caching import LRUCache
from .geometry import standardize_geometry, ELEMENT_COLORS, VDW_RADII
from .mesh import STICKS, isosurface_mesh, molecule_meshes, taubin_smooth, unit_cylinder, unit_sphere
from .orbitals import (
    OrbitalData,
    TrajectoryH5Reader,
    evaluate_mo_on_grid_single,
    make_grid,
    make_global_grid,
    precompute_trajectory_to_hdf5,
    prune_trajectory_cache,
    trajectory_cache_key,
    trajectory_cache_settings,
    trajectory_hdf5_is_complete,
)
from .trajectory import standardize_trajectory, frame_reaction_coordinates

import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

# Orbital surface appearance (shared by the server-side figure and the clientside renderer).
_ORBITAL_OPACITY = 0.55
_ORBITAL_LIGHTING = dict(ambient=0.25, diffuse=0.85, specular=0.35, roughness=0.25, fresnel=0.15)
_ORBITAL_LIGHTPOSITION = dict(x=1.2, y=1.2, z=0.8)
_POS_COLOR = 'rgb(220, 50, 47)'
_NEG_COLOR = 'rgb(38, 139, 210)'
_DEFAULT_EYE = dict(x=0.9, y=0.9, z=0.6)
# Ball-and-stick model: balls of 0.22x the van der Waals radius, sticks of 0.13 A radius at the
# default UI values (atom scale 1, bond width 10); both are real sizes, so they zoom naturally.
_BALL_SCALE = 0.22
_BOND_RADIUS = 0.13
_MOLECULE_LIGHTING = dict(ambient=0.45, diffuse=0.7, specular=0.35, roughness=0.4, fresnel=0.05)
_DEBUG_BOND_COLOR = 'lime'


def _running_in_notebook() -> bool:
    """Best-effort detection of a Jupyter/IPython notebook environment."""
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        if ip is None:
            return False
        # Most robust signal: running under an IPython kernel.
        return bool(getattr(ip, 'config', {}).get('IPKernelApp'))
    except Exception:
        return False


def _atom_radii(mol) -> list[float]:
    """Ball radii in Angstrom (before the UI atom scale)."""
    return [_BALL_SCALE * VDW_RADII.get(int(z), 1.8) for z in mol.atomic_numbers]


def _atom_colors(mol) -> list[str]:
    return [ELEMENT_COLORS.get(int(z), '#BBBBBB') for z in mol.atomic_numbers]


def _label_direction() -> np.ndarray:
    """Labels sit just in front of each ball as seen from the default camera."""
    eye = np.array([_DEFAULT_EYE[k] for k in 'xyz'])
    return eye / np.linalg.norm(eye)


def _step_colorscale(colors: list[str]) -> list:
    """Colour scale that maps integer intensities 0..n-1 exactly onto ``colors``."""
    if len(colors) == 1:
        return [[0.0, colors[0]], [1.0, colors[0]]]
    return [[k / (len(colors) - 1), c] for k, c in enumerate(colors)]


def _molecule_traces(mol, show_labels: bool, show_bonds: bool, debug: bool = False,
                     atom_scale: float = 1.0, bond_width: int = 10, bond_scale: float = 1.2):
    """Shaded ball-and-stick model as one opaque Mesh3d (spheres and cylinders).

    Each bond is split at its midpoint and coloured by its two atoms; double and triple bonds
    are parallel thinner sticks, and partial bonds (see ``Molecule.weighted_bonds``) are thinner.
    Colours come from a per-vertex index into a step colour scale, so the whole molecule is a
    single trace (Plotly's cost per update grows with the number of traces).

    Args:
        mol: A :class:`~orbitaldash.geometry.Molecule` instance.
        show_labels: Whether to draw element symbols in front of the atoms.
        show_bonds: Whether to draw bonds inferred from distances.
        debug: If True, draw all bonds in lime.
        atom_scale: Multiplier for the ball radii.
        bond_width: Bond thickness in UI units (10 = 0.13 A stick radius).

    Returns:
        list: The molecule Mesh3d trace and (optionally) a labels trace.
    """
    radii = [r * float(atom_scale) for r in _atom_radii(mol)]
    colors = _atom_colors(mol)
    bonds = mol.weighted_bonds(scale=float(bond_scale)) if show_bonds else []
    groups = molecule_meshes(mol.coords, radii, colors, bonds, _BOND_RADIUS * float(bond_width) / 10.0,
                             bond_colors=[_DEBUG_BOND_COLOR] * len(colors) if debug else None)
    palette = sorted(groups)
    verts, faces, intensity, hover, offset = [], [], [], [], 0
    for k, color in enumerate(palette):
        for kind in ('bonds', 'atoms'):
            v, f, owner = groups[color][kind]
            if len(f) == 0:
                continue
            verts.append(v)
            faces.append(f + offset)
            intensity.append(np.full(len(v), float(k)))
            hover += [mol.symbols[a] if kind == 'atoms' else 'bond' for a in owner]
            offset += len(v)
    verts, faces = np.concatenate(verts), np.concatenate(faces)
    traces = [go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=np.concatenate(intensity), intensitymode='vertex', colorscale=_step_colorscale(palette),
        cmin=0, cmax=max(1, len(palette) - 1), showscale=False, opacity=1.0, flatshading=False,
        lighting=_MOLECULE_LIGHTING, lightposition=_ORBITAL_LIGHTPOSITION,
        hovertext=hover, hoverinfo='text', name='Molecule',
    )]
    if show_labels:
        pos = mol.coords + (np.asarray(radii)[:, None] + 0.12) * _label_direction()
        traces.append(go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode='text', text=mol.symbols,
                                   textposition='middle center', hoverinfo='skip', name='Labels'))
    return traces


def _orbital_meshes(V: np.ndarray, isovalue: float, origin, spacing: float):
    """Triangle meshes of the negative and positive lobes, as ((verts, faces), (verts, faces)).

    Vertices are lightly smoothed so Plotly's shading shows no facets.
    """
    out = []
    for field in (-V, V):
        verts, faces = isosurface_mesh(field, float(isovalue), origin, spacing)
        out.append((taubin_smooth(verts, faces), faces))
    return out[0], out[1]


def _mesh3d_trace(verts: np.ndarray, faces: np.ndarray, color: str, name: str):
    return go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=_ORBITAL_OPACITY, flatshading=False,
        lighting=_ORBITAL_LIGHTING, lightposition=_ORBITAL_LIGHTPOSITION,
        hoverinfo='skip', showscale=False, name=name,
    )


def _orbital_isosurface(data, isovalue: float):
    """Create dual-lobe isosurfaces for a single orbital.

    The surfaces are triangulated here (marching tetrahedra), so the figure carries a few
    thousand vertices instead of the whole volume.

    Args:
        data: :class:`~orbitaldash.orbitals.OrbitalData` for one orbital.
        isovalue: Absolute isovalue threshold used for both lobes.

    Returns:
        list: Two Plotly Mesh3d traces (negative and positive lobes).
    """
    V = np.asarray(data.values).reshape(data.steps)
    (nv, nf), (pv, pf) = _orbital_meshes(V, isovalue, data.origin, data.spacing)
    return [_mesh3d_trace(nv, nf, _NEG_COLOR, 'Orbital-'), _mesh3d_trace(pv, pf, _POS_COLOR, 'Orbital+')]


_SMOOTH_KERNEL = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _smooth_field_separable(V: np.ndarray, passes: int) -> np.ndarray:
    """Fast visual-only smoothing for a 3D scalar field.

    Uses a small separable kernel (approx Gaussian, sigma~1 voxel) applied
    along each axis, with edge values repeated at the borders. This reduces
    blocky/aliasing artifacts without changing the underlying evaluation grid.

    Args:
        V: 3D array (nx, ny, nz), or a stack (n, nx, ny, nz) smoothed per volume.
        passes: Number of smoothing passes (0 disables)

    Returns:
        Smoothed array of the same shape.
    """
    p = int(passes)
    if p <= 0:
        return V
    out = V
    for _ in range(p):
        for axis in range(out.ndim - 3, out.ndim):
            out = correlate1d(out, _SMOOTH_KERNEL.astype(out.dtype, copy=False), axis=axis, mode='nearest')
    return out


def _encode_array(a: np.ndarray, dtype: str) -> dict:
    """Base64 typed-array spec ``{"dtype", "bdata"}``, decoded by the clientside renderer."""
    return {"dtype": dtype, "bdata": base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")}


def _encode_mesh(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Compact mesh for the browser: vertices quantized to uint16 within the mesh's bounding box
    (error < 1e-4 of the box, far below the grid spacing), indices as uint16 when they fit."""
    if len(verts) == 0:
        lo, scale = np.zeros(3), np.ones(3)
        q = np.zeros((0, 3), dtype=np.uint16)
    else:
        lo = verts.min(axis=0).astype(float)
        scale = np.maximum(verts.max(axis=0) - lo, 1e-12) / 65535.0
        q = np.rint((verts - lo) / scale).astype(np.uint16)
    face_dtype = "<u2" if len(verts) <= 65536 else "<u4"
    return {"v": _encode_array(q.reshape(-1), "<u2"), "lo": lo.tolist(), "scale": scale.tolist(),
            "f": _encode_array(faces.reshape(-1), face_dtype)}


# Clientside rendering. The renderer installs a few helpers on ``window.__orbitaldash`` the first
# time it runs: meshes of a new bundle are decoded once into typed arrays, and the playback loop
# draws frames directly with Plotly (no Dash round trip per frame).
_PES_SHAPES_JS = """
function pesShapes(data, shapes, i) {
    // Shape 0: vertical line at frame i; shape 1 + j: dot on PES series j.
    const xs = data[0].x;
    return shapes.map(function (sh, n) {
        if (n === 0) { return Object.assign({}, sh, {x0: xs[i], x1: xs[i]}); }
        const y = data[n - 1].y[i];
        return Object.assign({}, sh, {xanchor: xs[i], yanchor: (y === null ? 0 : y), visible: y !== null});
    });
}
"""

_RENDER_JS_TEMPLATE = """
function (__ARGS__) {
    __PRELUDE__
    const dc = window.dash_clientside;
    if (!bundleJson || !stat) { return [dc.no_update, dc.no_update]; }
    const od = window.__orbitaldash || (window.__orbitaldash = {});
    od.stat = stat;
    if (!od.installed) {
        __PES_SHAPES__
        od.pesShapes = pesShapes;
        // Shaded ball-and-stick model as one mesh trace, built from unit sphere/cylinder templates
        // (same geometry as the server-side figure). Colours: per-vertex index into a step scale.
        od.molecule = function (frame, style, mol, debug) {
            const sv = mol.sphere_v, sf = mol.sphere_f, cv = mol.cylinder_v, cf = mol.cylinder_f;
            const colorIndex = {};
            mol.color_order.forEach(function (c, k) { colorIndex[c] = k; });
            const xyz = frame.atoms, nat = frame.symbols.length;
            const bonds = style.show_bonds ? frame.bonds : [];
            let nSticks = 0;
            bonds.forEach(function (b) { nSticks += 2 * mol.sticks[String(b[2])].length; });
            const nv = nat * sv.length / 3 + nSticks * cv.length / 3;
            const nf = nat * sf.length / 3 + nSticks * cf.length / 3;
            const out = {x: new Float32Array(nv), y: new Float32Array(nv), z: new Float32Array(nv),
                         i: new Int32Array(nf), j: new Int32Array(nf), k: new Int32Array(nf),
                         intensity: new Float32Array(nv), hovertext: new Array(nv)};
            let v0 = 0, f0 = 0;
            const addFaces = function (tf) {
                for (let n = 0; n < tf.length; n += 3) {
                    out.i[f0] = v0 + tf[n]; out.j[f0] = v0 + tf[n + 1]; out.k[f0] = v0 + tf[n + 2]; f0++;
                }
            };
            for (let a = 0; a < nat; a++) {
                const r = frame.radii[a] * style.atom_scale, ci = colorIndex[frame.colors[a]];
                addFaces(sf);
                for (let n = 0; n < sv.length; n += 3) {
                    out.x[v0] = xyz[0][a] + r * sv[n]; out.y[v0] = xyz[1][a] + r * sv[n + 1];
                    out.z[v0] = xyz[2][a] + r * sv[n + 2]; out.intensity[v0] = ci;
                    out.hovertext[v0] = frame.symbols[a]; v0++;
                }
            }
            const bondRadius = mol.bond_radius * style.bond_width / 10.0;
            const stick = function (p, q, rho, e1, e2, ci) {
                addFaces(cf);
                const d0 = q[0] - p[0], d1 = q[1] - p[1], d2 = q[2] - p[2];
                for (let n = 0; n < cv.length; n += 3) {
                    const a = cv[n] * rho, b = cv[n + 1] * rho, c = cv[n + 2];
                    out.x[v0] = p[0] + a * e1[0] + b * e2[0] + c * d0;
                    out.y[v0] = p[1] + a * e1[1] + b * e2[1] + c * d1;
                    out.z[v0] = p[2] + a * e1[2] + b * e2[2] + c * d2;
                    out.intensity[v0] = ci; out.hovertext[v0] = 'bond'; v0++;
                }
            };
            bonds.forEach(function (bond) {
                const i = bond[0], j = bond[1], order = bond[2], weight = bond[3];
                const p = [xyz[0][i], xyz[1][i], xyz[2][i]], q = [xyz[0][j], xyz[1][j], xyz[2][j]];
                // Perpendicular frame; same convention as mesh.bond_frame on the server.
                const len = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]) || 1e-12;
                const u = [(q[0] - p[0]) / len, (q[1] - p[1]) / len, (q[2] - p[2]) / len];
                const ax = Math.abs(u[0]) <= 0.9 ? [1, 0, 0] : [0, 1, 0];
                let e1 = [u[1] * ax[2] - u[2] * ax[1], u[2] * ax[0] - u[0] * ax[2], u[0] * ax[1] - u[1] * ax[0]];
                const n1 = Math.hypot(e1[0], e1[1], e1[2]);
                e1 = [e1[0] / n1, e1[1] / n1, e1[2] / n1];
                const e2 = [u[1] * e1[2] - u[2] * e1[1], u[2] * e1[0] - u[0] * e1[2], u[0] * e1[1] - u[1] * e1[0]];
                const mid = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
                const ci = colorIndex[debug ? mol.debug_color : frame.colors[i]];
                const cj = colorIndex[debug ? mol.debug_color : frame.colors[j]];
                mol.sticks[String(order)].forEach(function (sk) {
                    const off = sk[0] * bondRadius, rho = sk[1] * bondRadius * weight;
                    const add = function (v) { return [v[0] + off * e1[0], v[1] + off * e1[1], v[2] + off * e1[2]]; };
                    stick(add(p), add(mid), rho, e1, e2, ci);
                    stick(add(mid), add(q), rho, e1, e2, cj);
                });
            });
            const traces = [Object.assign({
                type: 'mesh3d', uid: 'molecule', name: 'Molecule', intensitymode: 'vertex',
                colorscale: mol.colorscale, cmin: 0, cmax: Math.max(1, mol.color_order.length - 1),
                showscale: false, opacity: 1.0, flatshading: false, lighting: mol.lighting,
                lightposition: mol.lightposition, hoverinfo: 'text'
            }, out)];
            const lx = [], ly = [], lz = [], dir = mol.label_direction;
            for (let a = 0; a < nat; a++) {
                const r = frame.radii[a] * style.atom_scale + 0.12;
                lx.push(xyz[0][a] + r * dir[0]); ly.push(xyz[1][a] + r * dir[1]); lz.push(xyz[2][a] + r * dir[2]);
            }
            traces.push({type: 'scatter3d', mode: 'text', uid: 'labels', name: 'Labels', hoverinfo: 'skip',
                         textposition: 'middle center', x: style.show_labels ? lx : [], y: style.show_labels ? ly : [],
                         z: style.show_labels ? lz : [], text: style.show_labels ? frame.symbols : []});
            return traces;
        };
        // The 3D view as shown right now, also in the middle of a drag (null before the first plot).
        od.view = function () {
            const gd = document.querySelector('#orbital-plot .js-plotly-plot');
            const scene = gd && gd._fullLayout && gd._fullLayout.scene;
            if (!scene || !scene._scene || !scene._scene.getCamera) { return null; }
            return {scene: scene, camera: scene._scene.getCamera()};
        };
        od.opacityNow = function () {
            return od.opacity == null ? od.stat.mesh.opacity : od.opacity;
        };
        // Plotly blends transparent triangles in array order, so where a lobe's front faces come
        // before its back faces the surface shows a patchwork of triangles. Drawing the triangles
        // farthest from the eye first gives clean transparency. Coordinates as in Plotly's scene:
        // (x - axis middle) * aspectratio / axis length, in which camera eye and center are given.
        od.backToFront = function (m, view) {
            const fl = view.scene, cam = view.camera, keys = ['x', 'y', 'z'];
            const scale = [], mid = [], eye = [], center = [];
            keys.forEach(function (k) {
                const r = fl[k + 'axis'].range;
                scale.push(fl.aspectratio[k] / (r[1] - r[0]));
                mid.push(0.5 * (r[0] + r[1]));
                eye.push(cam.eye[k]);
                center.push(cam.center[k]);
            });
            const ortho = cam.projection && cam.projection.type === 'orthographic';
            const nf = m.i.length, depth = new Float64Array(nf), order = new Uint32Array(nf);
            for (let f = 0; f < nf; f++) {
                let d = 0;
                for (let a = 0; a < 3; a++) {
                    const p = m[keys[a]];
                    const s = ((p[m.i[f]] + p[m.j[f]] + p[m.k[f]]) / 3 - mid[a]) * scale[a];
                    // perspective: squared distance to the eye; orthographic: distance along the view
                    d += ortho ? -(s - center[a]) * (eye[a] - center[a]) : (s - eye[a]) * (s - eye[a]);
                }
                depth[f] = d;
                order[f] = f;
            }
            order.sort(function (a, b) { return depth[b] - depth[a]; });
            const i = new Int32Array(nf), j = new Int32Array(nf), k = new Int32Array(nf);
            for (let n = 0; n < nf; n++) {
                const f = order[n];
                i[n] = m.i[f]; j[n] = m.j[f]; k[n] = m.k[f];
            }
            return Object.assign({}, m, {i: i, j: j, k: k});
        };
        od.figure = function (f) {
            const st = od.stat, ms = st.mesh, view = od.view(), opacity = od.opacityNow();
            const traces = od.molecule(od.bundle.frames[f], od.bundle.style, st.molecule, st.debug);
            od.meshes[f].forEach(function (m, n) {
                traces.push(Object.assign({
                    type: 'mesh3d', name: n === 0 ? 'Orbital-' : 'Orbital+', uid: n === 0 ? 'orbital-neg' : 'orbital-pos',
                    color: n === 0 ? ms.neg_color : ms.pos_color, opacity: opacity,
                    lighting: ms.lighting, lightposition: ms.lightposition,
                    flatshading: false, hoverinfo: 'skip', showscale: false
                }, (view && opacity < 1) ? od.backToFront(m, view) : m));
            });
            // Pass the camera on screen, so a redraw never moves the view. Leaving that to Plotly's
            // uirevision lost the view on the first Play after rotating, and part of a wheel zoom.
            let layout = st.layout;
            if (view) {
                layout = Object.assign({}, st.layout, {scene: Object.assign({}, st.layout.scene, {camera: view.camera})});
            }
            // Stable uids let Plotly update its WebGL objects instead of rebuilding them.
            return {data: traces, layout: layout};
        };
        // Playback draws the 3D view directly at full rate. The PES dot, frame slider and info line
        // cost about as much again, so they follow at most every 100 ms and exactly on pause.
        od.drawFrame = function (f) {
            od.drawn = {frame: f, json: od.bundleJson, opacity: od.opacityNow()};
            const gd = document.querySelector('#orbital-plot .js-plotly-plot');
            return gd ? window.Plotly.react(gd, od.figure(f)) : null;
        };
        // Rotating or zooming changes which triangles are in front: redraw the current frame with
        // a fresh back-to-front order, at most every 60 ms during a drag and once when it ends.
        od.resort = function () {
            if (od.playing || od.resortPending || !od.drawn || !od.bundle || od.opacityNow() >= 1) { return; }
            od.resortPending = true;
            const wait = Math.max(0, 60 - (performance.now() - (od.lastResort || 0)));
            setTimeout(function () {
                requestAnimationFrame(function () {
                    od.resortPending = false;
                    if (od.playing || !od.drawn) { return; }
                    od.lastResort = performance.now();
                    od.drawFrame(od.drawn.frame);
                });
            }, wait);
        };
        od.hookView = function (attempt) {
            const gd = document.querySelector('#orbital-plot .js-plotly-plot');
            if (gd && gd.__orbitaldashHooked) { return; }
            if (!gd || !gd.on || !od.view()) {
                if ((attempt || 0) < 50) { setTimeout(function () { od.hookView((attempt || 0) + 1); }, 200); }
                return;
            }
            gd.__orbitaldashHooked = true;
            gd.on('plotly_relayouting', od.resort);
            gd.on('plotly_relayout', function (ev) {
                if (ev && Object.keys(ev).some(function (key) { return key.indexOf('scene.camera') === 0; })) { od.resort(); }
            });
            od.resort();  // the first plot was drawn before the view existed, so unsorted
        };
        od.syncUi = function (f) {
            const pes = document.querySelector('#pes-plot .js-plotly-plot');
            if (pes && pes.data && pes.data.length && pes.layout && pes.layout.shapes) {
                od.pesFrame = f;
                window.Plotly.relayout(pes, {shapes: od.pesShapes(pes.data, pes.layout.shapes, f)});
            }
            od.sliderFrame = f;
            od.uiSynced = performance.now();
            window.dash_clientside.set_props('frame-idx', {value: f});
        };
        // Rotating or zooming while frames keep replacing the figure fights the user, so any
        // interaction with the 3D view pauses playback first (the gesture then works as usual).
        od.pauseFromView = function () {
            if (!od.playing) { return; }
            od.stop();
            window.dash_clientside.set_props('frame-play-state', {data: false});
            window.dash_clientside.set_props('play-frames', {children: 'Play'});
        };
        od.play = function (ms) {
            od.speed = ms;
            if (od.playing) { return; }
            const view = document.getElementById('orbital-plot');
            if (view && !view.__orbitaldashGuard) {
                ['pointerdown', 'wheel', 'touchstart'].forEach(function (type) {
                    view.addEventListener(type, od.pauseFromView, {capture: true, passive: true});
                });
                view.__orbitaldashGuard = true;
            }
            od.playing = true;
            const step = function () {
                if (!od.playing) { return; }
                const t0 = performance.now();
                const f = ((od.drawn ? od.drawn.frame : 0) + 1) % od.bundle.frames.length;
                let drawing;
                try { drawing = od.drawFrame(f); } catch (err) { od.playing = false; throw err; }
                Promise.resolve(drawing).catch(function () {}).then(function () {
                    if (!od.playing) { return; }
                    if (performance.now() - (od.uiSynced || 0) > 100) { od.syncUi(f); }
                    od.timer = setTimeout(step, Math.max(0, od.speed - (performance.now() - t0)));
                });
            };
            requestAnimationFrame(step);
        };
        od.stop = function () {
            od.playing = false;
            clearTimeout(od.timer);
            if (od.drawn) { od.syncUi(od.drawn.frame); }
        };
        od.installed = true;
    }
    if (od.bundleJson !== bundleJson) {
        // A new bundle (sent as one JSON string): parse and decode its meshes once.
        const parsed = JSON.parse(bundleJson);
        const decode = function (spec) {
            const bin = atob(spec.bdata);
            const bytes = new Uint8Array(bin.length);
            for (let n = 0; n < bin.length; n++) { bytes[n] = bin.charCodeAt(n); }
            return spec.dtype === '<u4' ? new Uint32Array(bytes.buffer) : new Uint16Array(bytes.buffer);
        };
        const mesh = function (m) {
            const q = decode(m.v), f = decode(m.f);
            const nv = q.length / 3, nf = f.length / 3;
            const out = {x: new Float32Array(nv), y: new Float32Array(nv), z: new Float32Array(nv),
                         i: new Int32Array(nf), j: new Int32Array(nf), k: new Int32Array(nf)};
            for (let n = 0; n < nv; n++) {
                out.x[n] = m.lo[0] + q[3 * n] * m.scale[0];
                out.y[n] = m.lo[1] + q[3 * n + 1] * m.scale[1];
                out.z[n] = m.lo[2] + q[3 * n + 2] * m.scale[2];
            }
            for (let n = 0; n < nf; n++) { out.i[n] = f[3 * n]; out.j[n] = f[3 * n + 1]; out.k[n] = f[3 * n + 2]; }
            return out;
        };
        od.meshes = parsed.frames.map(function (fr) { return [mesh(fr.mesh.neg), mesh(fr.mesh.pos)]; });
        od.bundle = parsed;
        od.bundleJson = bundleJson;
    }
    const bundle = od.bundle;
    if (!bundle.frames.length) { return [dc.no_update, dc.no_update]; }
    if (opacity != null) { od.opacity = Number(opacity); }
    od.hookView();

    const f = Math.max(0, Math.min(frameIdx || 0, bundle.frames.length - 1));
    if (od.playing) {
        // The loop draws; a slider moved by the user makes it continue from there.
        if (f !== od.sliderFrame && od.drawn) { od.sliderFrame = f; od.drawn.frame = f; }
        return [dc.no_update, bundle.info[f]];
    }
    const d = od.drawn;
    if (d && d.frame === f && d.json === bundleJson && d.opacity === od.opacityNow()) {
        return [dc.no_update, bundle.info[f]];  // already on screen (drawn by the playback loop)
    }
    od.drawn = {frame: f, json: bundleJson, opacity: od.opacityNow()};
    return [od.figure(f), bundle.info[f]];
}
""".replace("__PES_SHAPES__", _PES_SHAPES_JS)


def _render_js(with_frame: bool, with_opacity: bool = False) -> str:
    """Renderer source; arguments follow the callback inputs.

    Without a frame slider (single geometry) the frame index is 0; without an opacity slider
    (minimal UI) the default orbital opacity is used.
    """
    args, prelude = ["bundleJson"], []
    if with_frame:
        args.append("frameIdx")
    else:
        prelude.append("const frameIdx = 0;")
    if with_opacity:
        args.append("opacity")
    else:
        prelude.append("const opacity = null;")
    args.append("stat")
    return _RENDER_JS_TEMPLATE.replace("__ARGS__", ", ".join(args)).replace("__PRELUDE__", " ".join(prelude))


# Moves the PES 'current frame' shapes to the selected frame (unless playback already did).
_PES_JS = """
function (frameIdx, fig) {
    const dc = window.dash_clientside;
    if (!fig || !fig.data || !fig.data.length || !fig.layout || !fig.layout.shapes) { return dc.no_update; }
    const i = frameIdx || 0;
    const od = window.__orbitaldash;
    if (od && (od.playing || od.pesFrame === i)) { return dc.no_update; }  // playback draws the PES itself
    if (od) { od.pesFrame = i; }
    __PES_SHAPES__
    return Object.assign({}, fig, {layout: Object.assign({}, fig.layout, {shapes: pesShapes(fig.data, fig.layout.shapes, i)})});
}
""".replace("__PES_SHAPES__", _PES_SHAPES_JS)

# HOMO/LUMO marks of the orbital slider for the selected frame; skips unchanged marks.
_MARKS_JS = """
function (frameIdx, marksPerFrame) {
    const dc = window.dash_clientside;
    if (!marksPerFrame || !marksPerFrame.length) { return dc.no_update; }
    const i = Math.max(0, Math.min(frameIdx || 0, marksPerFrame.length - 1));
    const st = window.__orbitaldash_marks || (window.__orbitaldash_marks = {});
    const key = JSON.stringify(marksPerFrame[i]);
    if (st.last === key) { return dc.no_update; }
    st.last = key;
    return marksPerFrame[i];
}
"""

# Play/Pause: runs the browser-side playback loop installed by the renderer.
_PLAY_JS = """
function (nClicks, speed, playing) {
    const dc = window.dash_clientside;
    const od = window.__orbitaldash;
    const ctx = dc.callback_context;
    const clicked = ((ctx && ctx.triggered) || []).some(function (t) { return t.prop_id.indexOf('play-frames') === 0; });
    let isPlaying = clicked ? !playing : !!playing;
    const ms = Math.max(10, Math.min(60000, Number(speed) || 200));
    if (!od || !od.play || !od.bundle) { isPlaying = false; }
    else if (isPlaying) { od.play(ms); }
    else { od.stop(); }
    return [isPlaying, isPlaying ? 'Pause' : 'Play'];
}
"""


def build_figure(mol, orbital_data=None, isovalue=None, show_labels: bool = True, show_bonds: bool = True, debug: bool = False,
                 atom_scale: float = 1.0, bond_width: int = 6, bond_scale: float = 1.2, camera: Optional[dict] = None,
                 scene_ranges: Optional[dict[str, list[float]]] = None,
                 height: int = 650):
    """Compose the full 3D figure with molecule and optional isosurfaces.

    Args:
        mol: A :class:`~orbitaldash.geometry.Molecule`.
        orbital_data: Optional :class:`~orbitaldash.orbitals.OrbitalData` to render.
        isovalue: Optional explicit isovalue; if None, uses a default fraction.
        show_labels: Whether to draw element symbols above atoms.
        show_bonds: Whether to draw inferred bonds.
        debug: If True, draw bonds in a debug style.
        atom_scale: Multiplier for the ball radii.
        bond_width: Bond thickness in UI units (10 = 0.13 A stick radius).
        bond_scale: Distance cutoff scale for bond inference. Larger values show more/longer bonds.
        camera: Optional Plotly camera dict to apply.

    Returns:
        plotly.graph_objects.Figure: The composed 3D figure.
    """
    traces = _molecule_traces(
        mol, show_labels, show_bonds=show_bonds, debug=debug,
        atom_scale=atom_scale, bond_width=bond_width, bond_scale=bond_scale)
    if orbital_data is not None:
        iso = isovalue
        if iso is None:
            # Default fraction consistent with initial slider (0.15)
            iso = 0.15 * np.max(np.abs(orbital_data.values))
        traces += _orbital_isosurface(orbital_data, iso)
    fig = go.Figure(data=traces)
    axis_common = dict(visible=False, showspikes=False,
                       showgrid=False, zeroline=False, showbackground=False)
    if scene_ranges is not None:
        xaxis = dict(axis_common, range=scene_ranges.get('x'))
        yaxis = dict(axis_common, range=scene_ranges.get('y'))
        zaxis = dict(axis_common, range=scene_ranges.get('z'))
    else:
        xaxis = dict(axis_common)
        yaxis = dict(axis_common)
        zaxis = dict(axis_common)

    scene_cfg: dict[str, Any] = dict(
        xaxis=xaxis,
        yaxis=yaxis,
        zaxis=zaxis,
        aspectmode='data',
        dragmode='orbit'
    )
    # Apply camera: preserve user camera when provided; otherwise use a sensible default at initialization
    if camera is not None:
        scene_cfg['camera'] = camera
    else:
        scene_cfg['camera'] = dict(eye=dict(x=0.9, y=0.9, z=0.6))

    fig.update_layout(
        template='simple_white',
        scene=scene_cfg,
        showlegend=False,
        uirevision='keep',  # preserve user camera across updates
        autosize=True,
        margin=dict(l=0, r=0, b=0, t=30),
        height=int(height),
    )
    return fig


def launch_app(geometry=None, basis: Optional[Any] = None, mo_coeff: Optional[np.ndarray] = None, mo_energies: Optional[np.ndarray] = None, mo_occ: Optional[np.ndarray] = None,
               active: Optional[list[int]] = None,
               custom_eval: Optional[Callable[[
                   np.ndarray], np.ndarray]] = None,
               trajectory: Optional[Any] = None,
               mode: str = 'auto',
               cache_dir: Optional[str] = None,
               precomputed_h5_path: Optional[str] = None,
               rebuild_cache: bool = False,
               cache_key: Optional[str] = None,
               spacing_options: Optional[list[float]] = None,
               host='127.0.0.1', port=8050, auto_run: bool = True, debug: bool = False,
               max_orbitals: Optional[int] = 70,
               verbose: bool = False,
               jupyter: Optional[bool] = None,
               jupyter_mode: str = 'inline',
               minimal_ui: Optional[bool] = None,
               bond_scale: float = 1.2,
               cache_max_files: Optional[int] = 10,
               memory_cache_mb: int = 1024):
    """Launch a Dash app to explore molecular orbitals interactively.

    The app renders a molecule with atom/bond controls and an orbital isosurface
    overlay. Orbital values are provided by :class:`~orbitaldash.orbitals.OrbitalEvaluator`.

    Args:
        geometry: Geometry accepted by ``standardize_geometry`` (dict, tuple, or Molecule). Alternatively, this
            can be a PySCF SCF object (e.g., ``pyscf.scf.hf.RHF``) or a CASCI object
            (e.g., ``pyscf.mcscf.casci.CASCI``), in which case ``basis`` and ``mo_coeff``
            are inferred automatically unless explicitly provided.
        basis: Basis specification (string) or a PySCF mol-like object. Ignored if ``custom_eval`` is provided.
            When ``geometry`` is a PySCF SCF/CASCI object, this is inferred from ``obj.mol``.
        mo_coeff: MO coefficient matrix with shape (n_ao, n_mo). When ``geometry`` is a PySCF SCF/CASCI object,
            this is inferred from ``obj.mo_coeff`` unless explicitly provided here.
        mo_energies: Optional MO energies (n_mo,).
        mo_occ: Optional occupations (n_mo,) used to initialize to HOMO.
        active: Optional list of orbital indices to highlight as "active" in the UI. If a CASCI object
            is passed, and this is None, it will default to the CAS active space indices [ncore .. ncore+ncas-1].
        custom_eval: Optional callable mapping grid (P, 3) to MO values (P, n_mo).
        trajectory: Optional trajectory input. For PES plotting, each frame metadata
            must include:
            ``metadata['pes'] = {'LabelA': energy_a, 'LabelB': energy_b, ...}``
            Any provided labels are plotted.
        cache_max_files: In trajectory mode, keep at most this many automatically named cache files
            in the cache directory, deleting the least recently used ones after a new file is built.
            Files named with an explicit ``cache_key`` are never deleted. ``None`` disables cleanup.
        host: Host interface for the Dash server.
        port: Port for the Dash server.
        auto_run: Whether to immediately start the server.
        spacing_options: Optional selectable grid spacings (Angstrom) for the quality slider.
            In trajectory mode with ``mode`` = ``precomputed`` or ``auto``:
            - if provided, these spacings become selectable quality levels;
            - if omitted, a single default spacing is used and the quality slider is disabled.
        debug: Enable debug styling for bonds.
        max_orbitals: Cap how many orbitals are exposed in the UI.
        jupyter: If True, attempt to run inside a Jupyter notebook (inline/external) when supported by Dash.
            If None (default), this is auto-detected.
        jupyter_mode: Dash Jupyter mode, typically 'inline' or 'external'. Only used when jupyter is True.
        minimal_ui: If True, use a compact UI suitable for notebook output cells (fewer controls + smaller figure).
            If None (default), this is enabled automatically when jupyter is True.
        bond_scale: Distance cutoff scale for bond inference. Larger values show more/longer bonds.
        memory_cache_mb: In-memory budget (MB) for orbital volumes kept for fast switching between
            orbitals, isovalues and smoothing levels. Meshes get an extra eighth of this.

    Returns:
        dash.Dash: The configured Dash application instance.
    """
    mode = str(mode).lower().strip()
    if mode not in {'auto', 'lazy', 'precomputed'}:
        raise ValueError("mode must be one of: 'auto', 'lazy', 'precomputed'")

    trajectory_mode = trajectory is not None
    traj = None
    frames = []
    frame_molecules = []
    traj_pes_series: dict[str, np.ndarray] = {}
    traj_rc = np.array([], dtype=float)

    if trajectory_mode:
        traj = standardize_trajectory(trajectory, default_basis=basis)
        frames = list(traj.frames)
        frame_molecules = [standardize_geometry(f.geometry) for f in frames]
        if not frame_molecules:
            raise ValueError("trajectory must contain at least one frame")
        missing_occ_or_energy = [
            i for i, f in enumerate(frames)
            if (f.mo_occ is None or f.mo_energies is None)
        ]
        if missing_occ_or_energy:
            bad = ", ".join(str(i) for i in missing_occ_or_energy[:8])
            raise ValueError(
                "trajectory mode requires mo_energies and mo_occ for each frame "
                f"(missing in frame indices: {bad})"
            )
        mol = frame_molecules[0]
        n_mo = min(int(np.asarray(f.mo_coeff).shape[1]) for f in frames)
        # PES series from frame metadata; required form per frame:
        # metadata["pes"] = {"HF": ..., "CASCI": ..., "DFT": ...}
        missing_pes = [
            i for i, f in enumerate(frames)
            if not isinstance((f.metadata or {}).get('pes'), dict)
        ]
        if missing_pes:
            bad = ", ".join(str(i) for i in missing_pes[:8])
            raise ValueError(
                "trajectory mode requires metadata['pes'] mapping in each frame "
                f"(missing in frame indices: {bad})"
            )

        labels: list[str] = []
        for f in frames:
            md = f.metadata or {}
            pes = md.get('pes')
            assert isinstance(pes, dict)
            for key in pes.keys():
                s = str(key)
                if s not in labels:
                    labels.append(s)
        if not labels:
            raise ValueError("metadata['pes'] must contain at least one energy label")

        for lbl in labels:
            vals: list[float] = []
            for f in frames:
                md = f.metadata or {}
                pes = md.get('pes')
                v = None
                if isinstance(pes, dict) and lbl in pes:
                    v = pes.get(lbl)
                vals.append(float(v) if v is not None else np.nan)
            arr = np.asarray(vals, dtype=float)
            if np.any(~np.isnan(arr)):
                traj_pes_series[lbl] = arr
        if not traj_pes_series:
            raise ValueError("metadata['pes'] does not contain any numeric values across frames")
        traj_rc = frame_reaction_coordinates(traj)
    else:
        # Allow passing a PySCF SCF object directly as the first argument, e.g. launch_app(mf)
        # We detect by duck-typing to avoid importing pyscf unless needed.
        if geometry is not None and not isinstance(geometry, dict):
            # Detect a PySCF-like object by presence of required attributes
            if hasattr(geometry, 'mo_coeff') and hasattr(geometry, 'mol'):
                obj = geometry  # type: ignore[assignment]
                pyscf_mol = getattr(obj, 'mol')
                # Extract geometry in Angstrom
                try:
                    coords_ang = pyscf_mol.atom_coords(unit='Angstrom')
                except Exception:
                    # Fallback: request Bohr and convert locally
                    BOHR_TO_ANG = 0.529177210903
                    coords_ang = pyscf_mol.atom_coords(unit='Bohr') * BOHR_TO_ANG
                # Prefer pure symbols if available
                try:
                    symbols = [pyscf_mol.atom_pure_symbol(
                        i) for i in range(pyscf_mol.natm)]
                except Exception:
                    symbols = [pyscf_mol.atom_symbol(i)
                               for i in range(pyscf_mol.natm)]
                geometry = {"symbols": symbols, "coords": coords_ang}
                basis = pyscf_mol
                # Only override mo_* when not explicitly provided
                if mo_coeff is None:
                    mo_coeff = getattr(obj, 'mo_coeff')
                if mo_energies is None and hasattr(obj, 'mo_energy'):
                    mo_energies = getattr(obj, 'mo_energy')
                if mo_occ is None and hasattr(obj, 'mo_occ'):
                    mo_occ = getattr(obj, 'mo_occ')
                # If this is a CASCI object (duck-type via ncore/ncas), build default active indices
                if active is None and hasattr(obj, 'ncore') and hasattr(obj, 'ncas'):
                    try:
                        ncore = int(getattr(obj, 'ncore'))
                        ncas = int(getattr(obj, 'ncas'))
                        active = list(range(ncore, ncore + ncas))
                    except Exception:
                        active = None

        # Standardize geometry path (works for both dict and Molecule inputs)
        if geometry is None:
            raise ValueError(
                "geometry must be provided, or pass a PySCF SCF object as the first argument to launch_app(mf)")
        mol = standardize_geometry(geometry)
        if mo_coeff is None:
            raise ValueError(
                "mo_coeff must be provided unless a PySCF SCF object is passed as the first argument")
        mo_coeff = np.asarray(mo_coeff)
        n_mo = int(np.asarray(mo_coeff).shape[1])
    # Limit how many orbitals are exposed in the UI by default to keep it usable
    if max_orbitals is not None:
        try:
            n_mo_display = max(1, min(int(max_orbitals), n_mo))
        except Exception:
            n_mo_display = min(70, n_mo)
    else:
        n_mo_display = n_mo
    # Cache files store only the orbitals the UI can show; that count is part of the key.
    cache_settings = trajectory_cache_settings(n_mo_display)

    def _spacing_tag(spacing: float) -> str:
        return f"{float(spacing):.3f}".replace('.', 'p')

    def _build_precomputed_path(spacing: float) -> str:
        sp_tag = _spacing_tag(spacing)
        if precomputed_h5_path:
            p = Path(precomputed_h5_path)
            if p.suffix.lower() == '.h5':
                if len(quality_values) <= 1:
                    return str(p)
                return str(p.with_name(f"{p.stem}_s{sp_tag}{p.suffix}"))
            # Treat non-.h5 path as a directory when multiple spacing caches are needed.
            p.mkdir(parents=True, exist_ok=True)
            if cache_key:
                key = str(cache_key)
            else:
                assert traj is not None
                key = trajectory_cache_key(traj, spacing=float(spacing), padding=3.0, extra=cache_settings)
            return str(p / f"trajectory_{key}_s{sp_tag}.h5")
        base_dir = Path(cache_dir or ".orbitaldash_cache")
        if cache_key:
            key = str(cache_key)
        else:
            assert traj is not None
            key = trajectory_cache_key(traj, spacing=float(spacing), padding=3.0, extra=cache_settings)
        return str(base_dir / f"trajectory_{key}_s{sp_tag}.h5")

    # These caches are per launch, so rebuild_cache only needs to force the first build per spacing.
    _grid_cache: dict[float, tuple[np.ndarray, np.ndarray, tuple[int, int, int], float]] = {}
    _traj_h5_by_spacing: dict[float, str] = {}
    _readers: dict[str, TrajectoryH5Reader] = {}
    _h5_lock = threading.RLock()  # callbacks and the prefetch thread may build/open caches concurrently
    use_h5 = trajectory_mode and mode in {'auto', 'precomputed'}
    # A single geometry is handled as a one-frame trajectory evaluated on demand.
    if trajectory_mode:
        eval_frames: list[Any] = frames
        eval_molecules = frame_molecules
    else:
        from types import SimpleNamespace
        eval_frames = [SimpleNamespace(mo_coeff=mo_coeff, basis=basis, custom_eval=custom_eval)]
        eval_molecules = [mol]
    n_frames = len(eval_molecules)
    volume_cache = LRUCache(int(memory_cache_mb) * 1024 ** 2)
    mesh_cache = LRUCache(max(16, int(memory_cache_mb) // 8) * 1024 ** 2)

    def _ensure_h5(spacing: float) -> str:
        with _h5_lock:
            known = _traj_h5_by_spacing.get(float(spacing))
            if known is not None and Path(known).exists():  # may be pruned by another session
                return known
            assert traj is not None
            path = _build_precomputed_path(spacing)
            complete = trajectory_hdf5_is_complete(path, n_frames=len(traj.frames))
            needs_build = rebuild_cache or not complete
            if needs_build:
                precompute_trajectory_to_hdf5(
                    traj,
                    h5_path=path,
                    spacing=float(spacing),
                    padding=3.0,
                    verbose=bool(verbose),
                    n_orbitals=n_mo_display,
                )
            else:
                try:
                    Path(path).touch()  # mark as recently used for prune_trajectory_cache
                except OSError:  # read-only cache file
                    pass
            _traj_h5_by_spacing[float(spacing)] = path
            if needs_build and cache_max_files is not None:
                removed = prune_trajectory_cache(Path(path).parent, max_files=int(cache_max_files),
                                                 keep=tuple(_traj_h5_by_spacing.values()))
                if removed:
                    logger.info("Removed %d old trajectory cache file(s)", len(removed))
            return path

    def _reader(spacing: float) -> TrajectoryH5Reader:
        with _h5_lock:
            path = _ensure_h5(spacing)
            reader = _readers.get(path)
            if reader is None:
                reader = _readers[path] = TrajectoryH5Reader(path)
            return reader

    def _grid(spacing: float):
        sp = float(spacing)
        with _h5_lock:
            if sp not in _grid_cache:
                if use_h5:
                    _grid_cache[sp] = _reader(sp).grid()
                elif trajectory_mode:
                    _grid_cache[sp] = make_global_grid(frame_molecules, padding=3.0, spacing=sp)
                else:
                    _grid_cache[sp] = make_grid(mol, padding=3.0, spacing=sp)
            return _grid_cache[sp]

    def _frame_orbital_values(frame_idx: int, orbital_idx: int, spacing: float, grid: np.ndarray) -> np.ndarray:
        frame = eval_frames[frame_idx]
        coeff = np.asarray(frame.mo_coeff)
        orb = int(max(0, min(orbital_idx, coeff.shape[1] - 1)))
        if frame.custom_eval is not None:
            # custom_eval returns all orbitals at once; keep them for the next orbital.
            all_mos = volume_cache.get_or_compute(
                ('custom', float(spacing), int(frame_idx)),
                lambda: np.asarray(frame.custom_eval(grid), dtype=np.float32))
            return all_mos[:, orb]
        return evaluate_mo_on_grid_single(
            eval_molecules[frame_idx], frame.basis, coeff[:, orb], grid).astype(np.float32)

    def _raw_volumes(orbital_idx: int, spacing: float) -> tuple[np.ndarray, np.ndarray]:
        """One orbital in every frame: values (n_frames, nx, ny, nz) and max |value| per frame."""
        sp = float(spacing)

        def compute():
            grid, _origin, steps, _sp = _grid(sp)
            # A reused file (explicit cache_key or path) may hold fewer orbitals than the UI shows.
            if use_h5 and orbital_idx < min(_reader(sp).n_orbitals(f) for f in range(n_frames)):
                vals = _reader(sp).orbital(orbital_idx)
            else:
                vals = np.stack([_frame_orbital_values(f, orbital_idx, sp, grid) for f in range(n_frames)])
            vals = vals.reshape((n_frames,) + tuple(steps))
            flat = vals.reshape(n_frames, -1)
            return vals, np.maximum(flat.max(axis=1), -flat.min(axis=1))

        return volume_cache.get_or_compute(('raw', sp, int(orbital_idx)), compute)

    def _volumes(orbital_idx: int, spacing: float, smooth: int) -> tuple[np.ndarray, np.ndarray]:
        raw, vmax = _raw_volumes(orbital_idx, spacing)
        if smooth <= 0:
            return raw, vmax
        smoothed = volume_cache.get_or_compute(
            ('smooth', float(spacing), int(orbital_idx), int(smooth)),
            lambda: _smooth_field_separable(raw, smooth))
        return smoothed, vmax

    def _frame_meshes(orbital_idx: int, spacing: float, smooth: int, iso_frac: float) -> list[dict]:
        """Encoded negative/positive lobe meshes of one orbital for every frame."""
        def compute():
            vols, vmax = _volumes(orbital_idx, spacing, smooth)
            _grid_pts, origin, _steps, sp = _grid(spacing)
            out = []
            for f in range(n_frames):
                (nv, nf), (pv, pf) = _orbital_meshes(vols[f], iso_frac * float(vmax[f]), origin, sp)
                out.append({"neg": _encode_mesh(nv, nf), "pos": _encode_mesh(pv, pf)})
            return out

        key = ('mesh', float(spacing), int(orbital_idx), int(smooth), round(float(iso_frac), 4))
        return mesh_cache.get_or_compute(key, compute)

    _mol_parts_cache: dict[tuple[int, bool], dict] = {}

    def _mol_parts(frame_idx: int, show_bonds: bool) -> dict:
        """Atoms and bond segments of one frame, ready for the clientside renderer."""
        key = (int(frame_idx), bool(show_bonds))
        parts = _mol_parts_cache.get(key)
        if parts is None:
            m = eval_molecules[frame_idx]
            bonds = m.weighted_bonds(scale=float(bond_scale)) if show_bonds else []
            parts = {
                "atoms": [m.coords[:, 0].tolist(), m.coords[:, 1].tolist(), m.coords[:, 2].tolist()],
                "radii": _atom_radii(m),
                "colors": _atom_colors(m),
                "symbols": list(m.symbols),
                "bonds": [[int(i), int(j), int(order), round(float(w), 3)] for i, j, order, w in bonds],
                "n_bonds": int(sum(w >= 0.5 for *_ij, w in bonds)),
            }
            _mol_parts_cache[key] = parts
        return parts

    def _info_text(frame_idx: int, idx: int, vmax: float, spacing: float, smooth: int,
                   n_points: int, n_bonds: int) -> str:
        info = (f"Orbital {idx} | max |psi| = {vmax:.3f} | spacing={spacing:.2f} Å | smooth={smooth} | "
                f"points={n_points} | bonds={n_bonds} | showing 0..{n_mo_display-1} of {n_mo}")
        if trajectory_mode:
            info = f"Frame {frame_idx} | " + info
            frame = frames[frame_idx]
            if frame.mo_energies is not None and idx < len(frame.mo_energies):
                info += f" | MO energy = {float(frame.mo_energies[idx]):.6f} a.u."
            if frame.mo_occ is not None and idx < len(frame.mo_occ):
                info += f" | occ = {float(frame.mo_occ[idx]):.2f}"
            for lbl, arr in traj_pes_series.items():
                v = float(arr[int(frame_idx)])
                if not np.isnan(v):
                    info += f" | {lbl} = {v:.6f}"
        else:
            if mo_energies is not None:
                info += f" | energy = {float(np.asarray(mo_energies)[idx]):.6f} a.u."
            if mo_occ is not None:
                info += f" | occ = {float(np.asarray(mo_occ)[idx]):.2f}"
        if idx in active_set:
            info += " | active"
        return info

    _prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='orbitaldash-prefetch')

    def _quiet(fn, *args):
        try:
            fn(*args)
        except Exception:  # a prefetch failure must never break the UI; the request path retries
            logger.debug("Prefetch failed", exc_info=True)

    def _prefetch(idx: int, spacing: float, smooth: int, iso_frac: float) -> None:
        """Mesh the neighbouring orbitals in the background, so stepping through orbitals is instant."""
        if trajectory_mode and not use_h5:
            return  # evaluating every frame on demand is too heavy to do speculatively
        for j in (idx + 1, idx - 1):
            key = ('mesh', float(spacing), j, int(smooth), round(float(iso_frac), 4))
            if 0 <= j < n_mo_display and key not in mesh_cache:
                _prefetch_pool.submit(_quiet, _frame_meshes, j, spacing, smooth, iso_frac)

    def _make_bundle(idx, iso_frac, quality_idx, smooth, show_labels, show_bonds, atom_scale, bond_width) -> dict:
        """Everything the browser needs to draw any frame for the current settings."""
        t0 = time.perf_counter()
        spacing = float(quality_values[int(quality_idx or 0)])
        idx = int(max(0, min(int(idx or 0), n_mo_display - 1)))
        smooth = int(smooth or 0)
        iso_frac = float(0.15 if iso_frac is None else iso_frac)
        meshes = _frame_meshes(idx, spacing, smooth, iso_frac)
        _raw, vmax = _raw_volumes(idx, spacing)
        n_points = int(_grid(spacing)[0].shape[0])
        out_frames, info = [], []
        for f in range(n_frames):
            parts = _mol_parts(f, show_bonds)
            out_frames.append({"mesh": meshes[f], "atoms": parts["atoms"], "radii": parts["radii"],
                               "colors": parts["colors"], "symbols": parts["symbols"], "bonds": parts["bonds"]})
            info.append(_info_text(f, idx, float(vmax[f]), spacing, smooth, n_points, parts["n_bonds"]))
        if verbose:
            logger.info("UI update: idx=%d spacing=%.3f smooth=%d iso_frac=%.3f points=%d frames=%d (%.1f ms)",
                        idx, spacing, smooth, iso_frac, n_points, n_frames, 1e3 * (time.perf_counter() - t0))
        _prefetch(idx, spacing, smooth, iso_frac)
        return {
            "frames": out_frames,
            "info": info,
            "style": {"show_labels": bool(show_labels), "show_bonds": bool(show_bonds),
                      "atom_scale": float(atom_scale or 1.0), "bond_width": int(bond_width or 10)},
        }

    # Determine initial orbital index and compute HOMO/LUMO for marks
    # HOMO definition (requested): orbital with HIGHEST energy among those with occupation > 1
    # LUMO (heuristic): orbital with LOWEST energy among those with occupation <= 1
    initial_idx = 0
    homo_idx: Optional[int] = None
    lumo_idx: Optional[int] = None
    occ_for_marks: Optional[np.ndarray] = None
    en_for_marks: Optional[np.ndarray] = None
    if trajectory_mode and frames:
        if frames[0].mo_occ is not None:
            occ_for_marks = np.asarray(frames[0].mo_occ).reshape(-1)
        if frames[0].mo_energies is not None:
            en_for_marks = np.asarray(frames[0].mo_energies).reshape(-1)
    elif mo_occ is not None:
        occ_for_marks = np.asarray(mo_occ).reshape(-1)
        if mo_energies is not None:
            en_for_marks = np.asarray(mo_energies).reshape(-1)

    if occ_for_marks is not None:
        try:
            occ = occ_for_marks
            if occ.shape[0] == n_mo:
                if en_for_marks is not None and en_for_marks.shape[0] == n_mo:
                    en = en_for_marks
                    occ_mask = occ > 1.0
                    virt_mask = occ <= 1.0
                    if np.any(occ_mask):
                        occ_idx = np.where(occ_mask)[0]
                        homo_idx = int(occ_idx[np.argmax(en[occ_idx])])
                        initial_idx = homo_idx
                    if np.any(virt_mask):
                        virt_idx = np.where(virt_mask)[0]
                        lumo_idx = int(virt_idx[np.argmin(en[virt_idx])])
                else:
                    # Fallback: index-based HOMO as highest occupied index
                    occupied = np.where(occ > 1.0)[0]
                    if occupied.size > 0:
                        homo_idx = int(occupied.max())
                        initial_idx = homo_idx
                        if homo_idx + 1 < n_mo:
                            lumo_idx = homo_idx + 1
        except Exception:
            initial_idx = 0
    # Clamp initial selection into displayed range
    initial_idx = min(initial_idx, n_mo_display - 1)

    app = dash.Dash(__name__)
    use_jupyter = _running_in_notebook() if jupyter is None else bool(jupyter)
    use_minimal_ui = (use_jupyter if minimal_ui is None else bool(minimal_ui))

    # Heuristic: if AO count is huge (e.g., uncontracted on large systems), start at a coarser grid.
    if trajectory_mode:
        n_ao = int(np.asarray(frames[0].mo_coeff).shape[0])
    else:
        assert mo_coeff is not None
        n_ao = int(mo_coeff.shape[0])
    coarse_default = 0.25 if n_ao < 400 else (0.3 if n_ao < 800 else 0.35)

    # Quality slider options: in precomputed trajectory mode, use requested spacing set
    # (or one default spacing if none supplied), and disable slider when there is only one.
    if trajectory_mode and mode in {'auto', 'precomputed'}:
        if spacing_options:
            raw = [float(s) for s in spacing_options if float(s) > 0]
            if not raw:
                raise ValueError("spacing_options must contain positive values")
            quality_values = sorted({round(v, 3) for v in raw}, reverse=True)
        else:
            quality_values = [round(float(coarse_default), 3)]
    else:
        # Legacy interactive quality list.
        quality_values = [round(x, 2) for x in np.arange(0.5, 0.099, -0.05)]

    quality_marks = {i: f"{s:.2f}" for i, s in enumerate(quality_values)}
    quality_slider_disabled = len(quality_values) <= 1

    try:
        default_quality_index = quality_values.index(coarse_default)
    except ValueError:
        # fallback to nearest available value
        default_quality_index = min(range(len(quality_values)), key=lambda i: abs(
            quality_values[i]-coarse_default))

    if trajectory_mode and mode == 'precomputed':
        # Ensure all selected quality levels are available for smooth switching.
        for sp in quality_values:
            _ensure_h5(float(sp))

    # Normalize active indices to a set for quick membership checks
    active_set = set(int(i) for i in (active or []) if 0 <= int(i) < n_mo)

    def _compute_homo_lumo(occ: np.ndarray, en: Optional[np.ndarray], n: int) -> tuple[Optional[int], Optional[int], int]:
        """Return HOMO/LUMO indices and suggested initial orbital index."""
        homo_local: Optional[int] = None
        lumo_local: Optional[int] = None
        initial_local = 0
        if occ.shape[0] < n:
            return homo_local, lumo_local, initial_local
        occ = occ[:n]
        en_eff: Optional[np.ndarray] = None
        if en is not None and en.shape[0] >= n:
            en_eff = en[:n]

        if en_eff is not None:
            occ_mask = occ > 1.0
            virt_mask = occ <= 1.0
            if np.any(occ_mask):
                occ_idx = np.where(occ_mask)[0]
                homo_local = int(occ_idx[np.argmax(en_eff[occ_idx])])
                initial_local = homo_local
            if np.any(virt_mask):
                virt_idx = np.where(virt_mask)[0]
                lumo_local = int(virt_idx[np.argmin(en_eff[virt_idx])])
        else:
            occupied = np.where(occ > 1.0)[0]
            if occupied.size > 0:
                homo_local = int(occupied.max())
                initial_local = homo_local
                if homo_local + 1 < n:
                    lumo_local = homo_local + 1
        return homo_local, lumo_local, initial_local

    def _orbital_marks(n: int, homo_mark: Optional[int], lumo_mark: Optional[int]):
        # Reduce label clutter for large numbers of orbitals
        if n <= 20:
            step = 1
        elif n <= 50:
            step = 5
        else:
            step = 10
        marks: dict[int, Any] = {}
        # Base sparse numeric marks
        for i in range(0, n, step):
            marks[i] = {"label": str(i)}
        if (n - 1) not in marks:
            marks[n - 1] = {"label": str(n - 1)}
        # HOMO/LUMO markers
        if homo_mark is not None and 0 <= homo_mark < n:
            marks[homo_mark] = {"label": "H", "style": {
                "color": "#2e7d32", "fontWeight": "bold"}}
        if lumo_mark is not None and 0 <= lumo_mark < n:
            marks[lumo_mark] = {"label": "L", "style": {
                "color": "#6a1b9a", "fontWeight": "bold"}}
        # Active orbital dots (orange) – append dot if a label exists, otherwise just a dot
        for a in sorted(active_set):
            if 0 <= a < n:
                if a in marks and isinstance(marks[a], dict):
                    lbl = str(marks[a].get("label", ""))
                    if lbl not in ("H", "L"):
                        marks[a] = {"label": f"{lbl} •", "style": {
                            "color": "#e65100", "fontWeight": "bold"}}
                else:
                    marks[a] = {"label": "•", "style": {
                        "color": "#e65100", "fontWeight": "bold"}}
        return marks

    # Fix scene ranges to the molecule extents so switching orbitals doesn't
    # trigger Plotly autoscale/camera jumps (core orbitals are very small).
    pad = 2.5
    if trajectory_mode:
        mins = np.min(np.stack([m.coords.min(axis=0)
                      for m in frame_molecules], axis=0), axis=0) - pad
        maxs = np.max(np.stack([m.coords.max(axis=0)
                      for m in frame_molecules], axis=0), axis=0) + pad
    else:
        mins = mol.coords.min(axis=0) - pad
        maxs = mol.coords.max(axis=0) + pad
    scene_ranges = {
        'x': [float(mins[0]), float(maxs[0])],
        'y': [float(mins[1]), float(maxs[1])],
        'z': [float(mins[2]), float(maxs[2])],
    }

    default_camera = dict(eye=dict(_DEFAULT_EYE))

    show_pes = trajectory_mode and len(traj_pes_series) > 0

    def _pes_figure(frame_idx: int):
        """PES lines, with the current frame marked by layout shapes.

        Shape 0 is a vertical line and shape ``1 + j`` a dot on series ``j``. Moving shapes is
        a cheap redraw in Plotly (moving marker traces replots the whole graph), which keeps
        playback fast. Data are plain lists so the clientside callback can index them.
        """
        if not show_pes:
            return go.Figure()
        any_series = next(iter(traj_pes_series.values()))
        i = int(max(0, min(frame_idx, len(any_series) - 1)))
        fig = go.Figure()
        palette = ['#1f77b4', '#ff8f00', '#2e7d32', '#8e24aa', '#6d4c41', '#00897b']
        symbols = ['circle', 'diamond', 'square', 'triangle-up', 'cross', 'x']
        xs = [float(x) for x in traj_rc]
        shapes = [dict(type='line', xref='x', yref='paper', x0=xs[i], x1=xs[i], y0=0, y1=1,
                       line=dict(color='rgba(0,0,0,0.35)', width=1, dash='dot'))]
        for j, (lbl, yvals) in enumerate(traj_pes_series.items()):
            color = palette[j % len(palette)]
            marker_symbol = symbols[j % len(symbols)]
            ys = [None if np.isnan(y) else float(y) for y in yvals]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines+markers', name=f'{lbl} PES',
                                     line=dict(color=color), marker=dict(symbol=marker_symbol, size=6)))
            shapes.append(dict(type='circle', xref='x', yref='y', xsizemode='pixel', ysizemode='pixel',
                               xanchor=xs[i], yanchor=(ys[i] if ys[i] is not None else 0.0),
                               x0=-6, x1=6, y0=-6, y1=6, fillcolor=color, line=dict(color='white', width=1.5),
                               visible=ys[i] is not None))
        fig.update_layout(
            template='simple_white',
            shapes=shapes,
            margin=dict(l=30, r=10, t=20, b=30),
            height=220,
            showlegend=True,
            xaxis_title='Reaction coordinate',
            yaxis_title='Energy',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0.0),
        )
        return fig

    fig_height = 295 if use_minimal_ui else 620
    molecule_palette = sorted({c for m in eval_molecules for c in _atom_colors(m)}
                              | ({_DEBUG_BOND_COLOR} if debug else set()))
    # Constant parts of the 3D view, sent to the browser once.
    viewer_static = {
        "layout": build_figure(mol, show_labels=False, show_bonds=False, camera=default_camera,
                               scene_ranges=scene_ranges, height=fig_height).layout.to_plotly_json(),
        "debug": bool(debug),
        "mesh": {"opacity": _ORBITAL_OPACITY, "lighting": _ORBITAL_LIGHTING,
                 "lightposition": _ORBITAL_LIGHTPOSITION, "pos_color": _POS_COLOR, "neg_color": _NEG_COLOR},
        "molecule": {
            "sphere_v": np.round(unit_sphere()[0], 6).ravel().tolist(),
            "sphere_f": unit_sphere()[1].ravel().tolist(),
            "cylinder_v": np.round(unit_cylinder()[0], 6).ravel().tolist(),
            "cylinder_f": unit_cylinder()[1].ravel().tolist(),
            "sticks": {str(k): [list(t) for t in v] for k, v in STICKS.items()},
            "bond_radius": _BOND_RADIUS,
            "lighting": _MOLECULE_LIGHTING,
            "lightposition": _ORBITAL_LIGHTPOSITION,
            # Every colour that occurs in any frame; vertex intensities index into this list.
            "color_order": molecule_palette,
            "colorscale": _step_colorscale(molecule_palette),
            "debug_color": _DEBUG_BOND_COLOR,
            "label_direction": _label_direction().tolist(),
        },
    }
    # HOMO/LUMO/active marks of the orbital slider for each frame (switched clientside).
    marks_per_frame = []
    if trajectory_mode:
        for f in frames:
            homo_mark, lumo_mark, _ = _compute_homo_lumo(
                np.asarray(f.mo_occ).reshape(-1), np.asarray(f.mo_energies).reshape(-1), n_mo_display)
            marks_per_frame.append(_orbital_marks(n_mo_display, homo_mark, lumo_mark))
    stores = [
        dcc.Store(id='frame-bundle'),
        dcc.Store(id='viewer-static', data=viewer_static),
        (dcc.Store(id='orbital-marks-store', data=marks_per_frame) if trajectory_mode else html.Div()),
    ]

    # Force a light background for notebook embedding.
    # In Jupyter dark mode, the output area can be dark; Dash components may
    # inherit colors in surprising ways. A white page + dark text keeps labels
    # readable regardless of the surrounding theme.
    if use_minimal_ui:
        fig_width = 560
        responsive_container = {
            'width': '100%',
            'maxWidth': f'{fig_width}px',
            'margin': '0 auto',
            'padding': '0 0.5rem',
            'boxSizing': 'border-box',
        }
        app.layout = html.Div([
            html.H4('Orbital Viewer', style={'margin': '0.25rem 0'}),
            *stores,
            (dcc.Store(id='frame-play-state', data=False) if trajectory_mode else html.Div()),
            html.Div([
                html.Label(
                    f'Orbital index (showing 0..{n_mo_display-1} of total {n_mo})'),
                dcc.Slider(id='orbital-idx', min=0, max=n_mo_display-1, step=1, value=initial_idx,
                           marks=_orbital_marks(n_mo_display, homo_idx, lumo_idx)),  # type: ignore[arg-type]
                html.Div(style={'height': '0.35rem'}),
                (html.Div([
                    html.Label('Frame index'),
                    dcc.Slider(id='frame-idx', min=0, max=len(frames)-1, step=1, value=0,
                               marks={0: '0', len(frames)-1: str(len(frames)-1)}),
                    html.Div([
                        html.Button('Play', id='play-frames', n_clicks=0,
                                    style={'marginRight': '0.4rem'}),
                        dcc.Input(
                            id='frame-speed',
                            type='number',
                            value=200,
                            min=10,
                            max=60000,
                            step=10,
                            debounce=True,
                            style={'width': '78px', 'fontSize': '0.9em'},
                        ),
                        html.Span('ms', style={'marginLeft': '0.25rem', 'fontSize': '0.85em', 'color': '#555'}),
                    ], style={'display': 'flex', 'alignItems': 'center', 'marginTop': '0.35rem'})
                ]) if trajectory_mode else html.Div()),
                html.Div(style={'height': '0.35rem'}),
                html.Label('Isovalue fraction (of max)'),
                dcc.Slider(
                    id='iso-frac',
                    min=0.03,
                    max=0.80,
                    step=0.01,
                    value=0.15,
                    marks={0.03: '0.03', 0.15: '0.15', 0.30: '0.30', 0.50: '0.50', 0.80: '0.80'}
                ),
                html.Div(style={'height': '0.35rem'}),
                html.Label('Quality (grid spacing)'),
                dcc.Slider(
                    id='quality',
                    min=0, max=len(quality_values)-1, step=1,
                    value=default_quality_index,
                    marks=quality_marks,
                    disabled=quality_slider_disabled,
                    tooltip={'always_visible': False, 'placement': 'bottom'}
                ),  # type: ignore[arg-type]
            ], style=responsive_container),
            dcc.Graph(
                id='orbital-plot',
                figure=build_figure(
                    mol, show_labels=True, show_bonds=True, debug=debug,
                    bond_scale=bond_scale, camera=default_camera, scene_ranges=scene_ranges, height=fig_height),
                config={'responsive': True, 'displaylogo': False},
                style={
                    'height': f'{fig_height}px',
                    'width': '100%',
                    'maxWidth': f'{fig_width}px',
                    'margin': '0 auto',
                }
            ),
            (dcc.Graph(id='pes-plot', figure=_pes_figure(0), style={
                'height': '220px',
                'width': '100%',
                'maxWidth': f'{fig_width}px',
                'margin': '0 auto',
            }) if show_pes else html.Div()),
            html.Div(id='orbital-info',
                     style={'width': '100%', 'maxWidth': f'{fig_width}px', 'margin': '0.25rem auto 0 auto'})
        ], style={
            'backgroundColor': 'white',
            'color': '#111',
            'padding': '0.25rem 0.5rem',
        })
    else:
        app.layout = html.Div([
            html.H3('Orbital Viewer'),
            *stores,
            (dcc.Store(id='frame-play-state', data=False) if trajectory_mode else html.Div()),
            html.Div([
                html.Div([
                    html.Label(
                        f'Orbital index (showing 0..{n_mo_display-1} of total {n_mo})'),
                    dcc.Slider(id='orbital-idx', min=0, max=n_mo_display-1, step=1, value=initial_idx,
                               marks=_orbital_marks(n_mo_display, homo_idx, lumo_idx)),  # type: ignore[arg-type]
                    (html.Div([
                        html.Label('Frame index'),
                        dcc.Slider(id='frame-idx', min=0, max=len(frames)-1, step=1, value=0,
                                   marks={0: '0', len(frames)-1: str(len(frames)-1)}),
                        html.Div([
                            html.Button('Play', id='play-frames', n_clicks=0,
                                        style={'marginRight': '0.4rem'}),
                            dcc.Input(
                                id='frame-speed',
                                type='number',
                                value=200,
                                min=10,
                                max=60000,
                                step=10,
                                debounce=True,
                                style={'width': '78px', 'fontSize': '0.9em'},
                            ),
                            html.Span('ms', style={'marginLeft': '0.25rem', 'fontSize': '0.85em', 'color': '#555'}),
                        ], style={'display': 'flex', 'alignItems': 'center', 'marginTop': '0.35rem'})
                    ]) if trajectory_mode else html.Div()),
                    html.Label('Isovalue fraction (of max)'),
                    dcc.Slider(
                        id='iso-frac',
                        min=0.03,
                           max=0.80,
                        step=0.01,
                        value=0.15,
                           marks={0.03: '0.03', 0.15: '0.15', 0.30: '0.30',
                               0.50: '0.50', 0.80: '0.80'}
                    ),
                    html.Div([
                        dcc.Checklist(id='label-toggle', options=[{'label': 'Labels', 'value': 'labels'}],
                                      value=['labels'], inline=True, style={'display': 'inline-block', 'marginRight': '1em'}),
                        dcc.Checklist(id='bond-toggle', options=[{'label': 'Bonds', 'value': 'bonds'}],
                                      value=['bonds'], inline=True, style={'display': 'inline-block'}),
                        (html.Span("DEBUG", style={
                         'color': 'crimson', 'fontWeight': 'bold', 'marginLeft': '0.75em'}) if debug else html.Span())
                    ], style={'marginTop': '0.5em'})
                ], style={'width': '100%', 'padding': '0 1em'})
            ], style={'display': 'flex', 'flexDirection': 'column'}),
            html.Div([
                html.Div([
                    dcc.Graph(id='orbital-plot', figure=build_figure(mol, show_labels=True,
                              show_bonds=True, debug=debug, bond_scale=bond_scale, camera=default_camera, scene_ranges=scene_ranges, height=fig_height), style={'height': f'{fig_height}px'})
                ], style={'flex': '1'}),
                html.Div([
                    (dcc.Graph(id='pes-plot', figure=_pes_figure(0), style={'height': '220px', 'marginBottom': '0.5em'}) if show_pes else html.Div(style={'height': '0.5em'})),
                    html.Div([
                        html.Div([
                            html.Label('Quality (grid spacing)'),
                            dcc.Slider(id='quality', min=0, max=len(quality_values)-1, step=1,
                                       value=default_quality_index, vertical=True,
                                       marks=quality_marks, disabled=quality_slider_disabled,
                                       tooltip={'always_visible': True, 'placement': 'left'})  # type: ignore[arg-type]
                        ], style={'padding': '0 0.5em'}),
                        html.Div([
                            html.Label('Smooth (visual)'),
                            dcc.Slider(id='smooth', min=0, max=3, step=1,
                                       value=1, vertical=True,
                                       marks={0: '0', 1: '1', 2: '2', 3: '3'},
                                       tooltip={'always_visible': False, 'placement': 'left'})
                        ], style={'padding': '0 0.5em'}),
                        html.Div([
                            html.Label('Atom scale'),
                            dcc.Slider(id='atom-scale', min=0.4, max=1.6, step=0.05, value=1.0, vertical=True,
                                       marks={0.4: '0.4', 0.6: '0.6', 1.0: '1.0', 1.6: '1.6'}, tooltip={'always_visible': False, 'placement': 'left'})
                        ], style={'padding': '0 0.5em'}),
                        html.Div([
                            html.Label('Bond width'),
                            dcc.Slider(id='bond-width', min=2, max=18, step=1, value=10, vertical=True,
                                       marks={2: '2', 6: '6', 10: '10', 14: '14', 18: '18'}, tooltip={'always_visible': False, 'placement': 'left'})
                        ], style={'padding': '0 0.5em'}),
                        html.Div([
                            html.Label('Opacity'),
                            dcc.Slider(id='orbital-opacity', min=0.1, max=1.0, step=0.05, value=_ORBITAL_OPACITY,
                                       vertical=True, marks={0.1: '0.1', _ORBITAL_OPACITY: str(_ORBITAL_OPACITY), 1.0: '1'},
                                       tooltip={'always_visible': False, 'placement': 'left'})
                        ], style={'padding': '0 0.5em'})
                    ], style={'display': 'flex', 'flexDirection': 'row', 'height': f'{fig_height - 220}px', 'marginTop': '0.35em'})
                ], style={'width': '500px', 'paddingLeft': '0.4em'})
            ], style={'display': 'flex', 'flexDirection': 'row', 'alignItems': 'flex-start'}),
            html.Div(id='orbital-info', style={'marginTop': '0.5em'})
        ], style={
            'backgroundColor': 'white',
            'color': '#111',
            'minHeight': '100vh',
            'padding': '0.25rem 0.5rem',
        })

    # Server: one bundle per change of settings. Frame changes are handled in the browser,
    # so scrubbing and playback never wait for the server.
    bundle_inputs = [Input('orbital-idx', 'value'), Input('iso-frac', 'value'), Input('quality', 'value')]
    if not use_minimal_ui:
        bundle_inputs += [Input('smooth', 'value'), Input('label-toggle', 'value'),
                          Input('bond-toggle', 'value'), Input('atom-scale', 'value'),
                          Input('bond-width', 'value')]

    @app.callback(Output('frame-bundle', 'data'), *bundle_inputs)
    def update_bundle(idx, iso_frac, quality_idx, *full_ui):  # type: ignore
        if full_ui:
            smooth, label_values, bond_values, atom_scale, bond_width = full_ui
            show_labels = 'labels' in (label_values or [])
            show_bonds = 'bonds' in (bond_values or [])
        else:
            smooth, show_labels, show_bonds, atom_scale, bond_width = 1, True, True, 1.0, 10
        bundle = _make_bundle(idx, iso_frac, quality_idx, smooth, show_labels, show_bonds, atom_scale, bond_width)
        # One JSON string: much cheaper for Dash to send than a nested dict, parsed once in the browser.
        return json.dumps(bundle, separators=(',', ':'))

    # Browser: draw the selected frame from the bundle.
    render_inputs = [Input('frame-bundle', 'data')]
    if trajectory_mode:
        render_inputs.append(Input('frame-idx', 'value'))
    if not use_minimal_ui:
        render_inputs.append(Input('orbital-opacity', 'value'))  # clientside only: no new bundle
    app.clientside_callback(
        _render_js(with_frame=trajectory_mode, with_opacity=not use_minimal_ui),
        Output('orbital-plot', 'figure'),
        Output('orbital-info', 'children'),
        *render_inputs,
        State('viewer-static', 'data'),
    )

    if trajectory_mode:
        if show_pes:
            app.clientside_callback(
                _PES_JS,
                Output('pes-plot', 'figure'),
                Input('frame-idx', 'value'),
                State('pes-plot', 'figure'),
                prevent_initial_call=True,
            )
        app.clientside_callback(
            _MARKS_JS,
            Output('orbital-idx', 'marks'),
            Input('frame-idx', 'value'),
            State('orbital-marks-store', 'data'),
            prevent_initial_call=True,
        )

        app.clientside_callback(
            _PLAY_JS,
            Output('frame-play-state', 'data'),
            Output('play-frames', 'children'),
            Input('play-frames', 'n_clicks'),
            Input('frame-speed', 'value'),
            State('frame-play-state', 'data'),
            prevent_initial_call=True,
        )

    # Always print a user-friendly URL
    display_host = '127.0.0.1' if str(host) in (
        '0.0.0.0', '::') else str(host)
    url = f"http://{display_host}:{port}/"
    if auto_run:
        print(f"OrbitalDash running at: {url}", flush=True)
    else:
        print(
            f"OrbitalDash app initialized. Start the server to open: {url}", flush=True)

    # Dash >= (deprecation release) replaced run_server with run()/r
    # Provide broad compatibility across versions.
    if auto_run:
        if hasattr(app, 'run'):
            # In Dash versions that support notebooks, app.run accepts jupyter_mode.
            try:
                sig = inspect.signature(app.run)  # type: ignore[misc]
                supports_jupyter_mode = 'jupyter_mode' in sig.parameters
            except Exception:
                supports_jupyter_mode = False

            if use_jupyter and supports_jupyter_mode:
                app.run(debug=False, host=host, port=port,
                        jupyter_mode=str(jupyter_mode))
            else:
                # Fall back to standard server run if not in a notebook, or if the
                # installed Dash doesn't support notebook embedding.
                app.run(debug=False, host=host, port=port)
        elif hasattr(app, 'r'):
            # type: ignore[attr-defined]
            app.r(debug=False, host=host, port=port)
        else:  # fallback for older Dash
            # type: ignore[attr-defined]
            app.run_server(debug=False, host=host, port=port)
    return app


__all__ = ["launch_app"]
