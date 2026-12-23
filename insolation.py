"""
SPiBlender - Insolation map
===========================

Colour a 3D model according to how much sunlight each of its faces
receives over a period of time, using SPICE geometry.

For every face of the model and every time sample the script computes:

    flux = S0 / d_au**2 * max(0, n . s) * shadow * eclipse

where
    S0       solar constant at 1 AU [W/m2]
    d_au     Sun - target distance [AU]
    n        face normal (in the target body-fixed frame)
    s        unit vector towards the Sun (in the same frame)
    shadow   0 if the face is shadowed by another part of the model
             (ray casting), 1 otherwise
    eclipse  fraction of the solar disc that is not hidden by other
             bodies (e.g. Jupiter, Ganymede, the Earth)

The flux is then integrated in time (trapezoidal rule), so the result is
the energy received per unit area [J/m2] over the period. The mean flux
[W/m2], the peak flux [W/m2] and the fraction of time each face is lit
are also produced, and any of them can be used to colour the model.

Usage (plain Python, no Blender needed):

    python insolation.py config_insolation.json

The coloured model is written as PLY and GLB (per-face colours), together
with a NumPy archive with the raw values, a preview image and a colour bar.
``insolation_blender.py`` renders the coloured model with Blender.
"""

import argparse
import json
import math
import os
import numpy as np

SOLAR_CONSTANT = 1361.0  # W/m2 at 1 AU
SUN_RADIUS_KM = 695700.0
AU_KM = 149597870.7

QUANTITIES = {
    'energy': ('Insolation', 'J/m$^2$'),
    'mean_flux': ('Mean solar flux', 'W/m$^2$'),
    'max_flux': ('Peak solar flux', 'W/m$^2$'),
    'sunlit_fraction': ('Fraction of time lit', ''),
}

# Rotation from model (OBJ) coordinates to the SPICE body-fixed frame:
# frame_vector = M @ model_vector
MODEL_AXES = {
    # Model coordinates are already the body-fixed frame coordinates.
    'identity': np.eye(3),
    # OBJ exported from Blender with the default "Y up / -Z forward"
    # setting: Blender (x, y, z) was written as (x, z, -y).
    'blender_y_up': np.array([[1.0, 0.0, 0.0],
                              [0.0, 0.0, -1.0],
                              [0.0, 1.0, 0.0]]),
}


# ---------------------------------------------------------------------------
# Geometry helpers (independent of SPICE)
# ---------------------------------------------------------------------------

def visible_disc_fraction(alpha_sun, alpha_body, separation):
    """
    Fraction of the solar disc that is visible when a body of angular
    radius ``alpha_body`` is at an angular distance ``separation`` from
    the centre of the solar disc of angular radius ``alpha_sun``.
    All angles in radians. Small-angle (planar) approximation of the
    overlap of two circles.
    """
    r1, r2, d = alpha_sun, alpha_body, separation
    if d >= r1 + r2:
        return 1.0
    if d <= abs(r1 - r2):
        if r2 >= r1:
            return 0.0  # total eclipse
        return 1.0 - (r2 / r1) ** 2  # annular / transit
    # partial overlap (lens area)
    a1 = r1 ** 2 * math.acos(np.clip((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1), -1, 1))
    a2 = r2 ** 2 * math.acos(np.clip((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2), -1, 1))
    a3 = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    overlap = a1 + a2 - a3
    return float(np.clip(1.0 - overlap / (math.pi * r1 ** 2), 0.0, 1.0))


def trapezoid_weights(times):
    """Integration weights [s] for the trapezoidal rule on ``times``."""
    times = np.asarray(times, dtype=float)
    if times.size < 2:
        return np.ones_like(times)
    dt = np.diff(times)
    w = np.zeros_like(times)
    w[:-1] += dt / 2
    w[1:] += dt / 2
    return w


def compute_insolation(mesh, times, sun_dirs, sun_flux, self_shadowing=True,
                       two_sided=False, occluders=None, weights=None, progress=True):
    """
    Accumulate the solar energy received by every face of ``mesh``.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Model, in model coordinates.
    times : (T,) array
        Sample times [s] (only differences are used).
    sun_dirs : (T, 3) array
        Unit vectors towards the Sun in model coordinates.
    sun_flux : (T,) array
        Solar flux reaching the target at each sample [W/m2], already
        including distance and eclipse effects.
    self_shadowing : bool
        Cast rays to find faces shadowed by other parts of the model.
    two_sided : bool
        Treat faces as two-sided (useful for thin panels modelled as a
        single sheet of triangles).
    occluders : callable, optional
        ``occluders(k)`` returns a trimesh.Trimesh or a list of them (in model coordinates)
        with other objects that can cast shadows on the model at sample
        ``k``, or None. Used for parts that move with respect to the model
        (e.g. the spacecraft bus seen from an instrument on a boom).
    weights : (T,) array, optional
        Integration weights [s]; default: trapezoidal rule on ``times``.
        Samples with zero weight are skipped (used to select a subset).

    Returns
    -------
    dict of (F,) arrays: energy [J/m2], mean_flux [W/m2], max_flux [W/m2],
    sunlit_fraction [0-1].
    """
    import trimesh

    times = np.asarray(times, dtype=float)
    sun_dirs = np.asarray(sun_dirs, dtype=float)
    sun_flux = np.asarray(sun_flux, dtype=float)
    weights = trapezoid_weights(times) if weights is None else np.asarray(weights, float)
    duration = float(weights.sum())

    normals = mesh.face_normals
    centers = mesh.triangles_center
    nfaces = len(mesh.faces)
    eps = 1e-5 * float(np.linalg.norm(mesh.extents))

    intersector = None
    if self_shadowing:
        intersector = mesh.ray

    energy = np.zeros(nfaces)
    lit_time = np.zeros(nfaces)
    max_flux = np.zeros(nfaces)

    for k, (s, f, w) in enumerate(zip(sun_dirs, sun_flux, weights)):
        if progress and (k + 1) % max(1, len(times) // 10) == 0:
            print('  sample {}/{}'.format(k + 1, len(times)), flush=True)
        if f <= 0.0 or w <= 0.0:
            continue
        cos = normals @ s
        if two_sided:
            side = np.sign(cos)
            cos = np.abs(cos)
        else:
            side = np.ones(nfaces)
        lit = np.flatnonzero(cos > 0.0)
        if lit.size and (intersector is not None or occluders is not None):
            origins = centers[lit] + eps * side[lit, None] * normals[lit]
            dirs = np.broadcast_to(s, origins.shape)
            blocked = np.zeros(lit.size, dtype=bool)
            if intersector is not None:
                blocked |= intersector.intersects_any(origins, dirs)
            occ = occluders(k) if occluders is not None else None
            if isinstance(occ, trimesh.Trimesh):
                occ = [occ]
            for o in occ or []:
                free = np.flatnonzero(~blocked)
                if free.size and len(o.faces):
                    blocked[free] = o.ray.intersects_any(origins[free], dirs[free])
            lit = lit[~blocked]
        face_flux = f * cos[lit]
        energy[lit] += face_flux * w
        lit_time[lit] += w
        np.maximum.at(max_flux, lit, face_flux)

    if duration > 0 and np.count_nonzero(weights) > 1:
        mean_flux = energy / duration
        sunlit_fraction = lit_time / duration
    else:  # single epoch: instantaneous values
        mean_flux = energy.copy()
        sunlit_fraction = (lit_time > 0).astype(float)
        energy = np.zeros(nfaces)

    return {
        'energy': energy,
        'mean_flux': mean_flux,
        'max_flux': max_flux,
        'sunlit_fraction': sunlit_fraction,
    }


# ---------------------------------------------------------------------------
# SPICE geometry
# ---------------------------------------------------------------------------

def sun_geometry(spice, times, target, target_frame, lt, eclipse_bodies=(),
                 solar_constant=SOLAR_CONSTANT):
    """
    Sun direction (unit, in ``target_frame``) and solar flux at ``target``
    [W/m2] for each epoch, accounting for eclipses by ``eclipse_bodies``.
    """
    radii = {}
    for body in eclipse_bodies:
        _, r = spice.bodvrd(body, 'RADII', 3)
        radii[body] = float(np.mean(r))

    dirs = np.zeros((len(times), 3))
    flux = np.zeros(len(times))
    eclipse = np.ones(len(times))
    dist_au = np.zeros(len(times))

    for k, et in enumerate(times):
        rsun = spice.spkpos('SUN', et, target_frame, lt, target)[0]
        dsun = np.linalg.norm(rsun)
        dirs[k] = rsun / dsun
        dist_au[k] = dsun / AU_KM
        visible = 1.0
        if eclipse_bodies:
            alpha_sun = math.asin(min(1.0, SUN_RADIUS_KM / dsun))
            for body in eclipse_bodies:
                rb = spice.spkpos(body, et, target_frame, lt, target)[0]
                db = np.linalg.norm(rb)
                if db >= dsun or db <= radii[body]:
                    continue
                alpha_b = math.asin(radii[body] / db)
                sep = spice.vsep(rsun, rb)
                visible = min(visible, visible_disc_fraction(alpha_sun, alpha_b, sep))
        eclipse[k] = visible
        flux[k] = solar_constant / dist_au[k] ** 2 * visible

    return dirs, flux, eclipse, dist_au


def sun_angles(spice, times, axis, frame, observer, lt):
    """Angle [deg] between the Sun direction and ``axis`` (in ``frame``)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    out = np.zeros(len(times))
    for k, et in enumerate(times):
        r = spice.spkpos('SUN', et, frame, lt, observer)[0]
        out[k] = math.degrees(math.acos(np.clip(r @ axis / np.linalg.norm(r), -1, 1)))
    return out


def mask_intervals(mask, times, utc_times):
    """
    Contiguous runs of ``mask`` as (utc_first_sample, utc_last_sample, hours),
    where hours is the time the samples of the run represent (trapezoidal weights).
    """
    w = trapezoid_weights(times)
    out = []
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for a, b in zip(idx[::2], idx[1::2] - 1):
        out.append((utc_times[a], utc_times[b], float(w[a:b + 1].sum() / 3600)))
    return out


def sample_times(spice, config):
    et0 = spice.utc2et(config['utc0'])
    etf = spice.utc2et(config['utcf'])
    step = config.get('step')
    if step:
        n = int(math.floor((etf - et0) / float(step))) + 1
        times = et0 + float(step) * np.arange(n)
        if times[-1] < etf:
            times = np.append(times, etf)
    else:
        times = np.linspace(et0, etf, int(config.get('tsamples', 2)))
    return times


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def face_colors(values, colormap='inferno', vmin=None, vmax=None, log=False):
    """Map per-face values to RGBA (uint8) with a matplotlib colour map."""
    from matplotlib import colormaps, colors

    values = np.asarray(values, dtype=float)
    if log:
        positive = values[values > 0]
        lo = vmin if vmin is not None else (positive.min() if positive.size else 1.0)
        hi = vmax if vmax is not None else (positive.max() if positive.size else 10.0)
        norm = colors.LogNorm(vmin=lo, vmax=max(hi, lo * 1.0001), clip=True)
        values = np.where(values > 0, values, lo)
    else:
        lo = vmin if vmin is not None else float(values.min())
        hi = vmax if vmax is not None else float(values.max())
        if hi <= lo:
            hi = lo + 1.0
        norm = colors.Normalize(vmin=lo, vmax=hi, clip=True)
    rgba = colormaps[colormap](norm(values))
    return (rgba * 255).round().astype(np.uint8), norm


def coloured_mesh(mesh, rgba):
    """Copy of ``mesh`` with flat per-face colours stored as vertex colours."""
    import trimesh

    tris = mesh.triangles.reshape(-1, 3)
    faces = np.arange(len(tris)).reshape(-1, 3)
    out = trimesh.Trimesh(vertices=tris, faces=faces, process=False)
    out.visual.vertex_colors = np.repeat(rgba, 3, axis=0)
    return out


def save_colorbar(norm, colormap, label, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm

    fig, ax = plt.subplots(figsize=(6, 1.1))
    fig.subplots_adjust(bottom=0.5, top=0.9, left=0.05, right=0.95)
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=colormap), cax=ax,
                 orientation='horizontal', label=label)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_preview(mesh, rgba, norm, colormap, label, title, sun_dir, path,
                 max_faces=200000):
    """Three views of the coloured model (matplotlib, no GPU needed)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tris = mesh.triangles
    cols = rgba / 255.0
    if len(tris) > max_faces:
        idx = np.random.default_rng(0).choice(len(tris), max_faces, replace=False)
        tris, cols = tris[idx], cols[idx]

    # view directions: from the mean Sun direction, and two side views
    s = sun_dir / np.linalg.norm(sun_dir)
    az_sun = math.degrees(math.atan2(s[1], s[0]))
    el_sun = math.degrees(math.asin(np.clip(s[2], -1, 1)))
    views = [('View from the Sun', el_sun, az_sun),
             ('Opposite side', -el_sun, az_sun + 180),
             ('Side view', 20, az_sun + 90)]

    center = mesh.bounds.mean(axis=0)
    half = mesh.extents.max() / 2
    fig = plt.figure(figsize=(15, 5.8))
    for i, (name, el, az) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors='none',
                                             linewidths=0))
        for setlim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setlim(c - half, c + half)
        ax.set_proj_type('ortho')
        ax.set_box_aspect((1, 1, 1), zoom=1.4)
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(name)
    fig.suptitle(title)
    cax = fig.add_axes([0.3, 0.1, 0.4, 0.03])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=colormap), cax=cax,
                 orientation='horizontal', label=label)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def is_dsk(path):
    return os.path.splitext(path)[1].lower() in ('.bds', '.dsk')


def load_dsk(spice, path):
    """
    Read all type 2 (plate model) segments of a DSK file. Returns the mesh
    (in km, in the segment frame) and the names of its frame and centre.
    """
    import trimesh

    handle = spice.dasopr(path)
    verts, plates, frames, centers = [], [], set(), set()
    offset = 0
    try:
        with spice.no_found_check():
            dladsc, found = spice.dlabfs(handle)
        while found:
            descr = spice.dskgd(handle, dladsc)
            if descr.dtype == 2:
                nv, np_ = spice.dskz02(handle, dladsc)
                v = np.array(spice.dskv02(handle, dladsc, 1, nv))
                p = np.array(spice.dskp02(handle, dladsc, 1, np_)) - 1
                verts.append(v)
                plates.append(p + offset)
                offset += nv
                frames.add(spice.frmnam(descr.frmcde))
                centers.add(spice.bodc2s(descr.center))
            with spice.no_found_check():
                dladsc, found = spice.dlafns(handle, dladsc)
    finally:
        spice.dascls(handle)
    if not verts:
        raise ValueError('No type 2 DSK segments in {}'.format(path))
    if len(frames) > 1 or len(centers) > 1:
        raise ValueError('DSK segments of {} use several frames/centres'.format(path))
    mesh = trimesh.Trimesh(vertices=np.vstack(verts), faces=np.vstack(plates),
                           process=False)
    return mesh, frames.pop(), centers.pop()


def load_model(path, model_axes='identity', spice=None):
    """
    Load an OBJ/PLY/... (trimesh) or DSK (SPICE) model. Returns the mesh,
    the model-to-frame rotation, and the DSK frame and centre (or None).
    """
    import trimesh

    if isinstance(model_axes, str):
        M = MODEL_AXES[model_axes]
    else:
        M = np.asarray(model_axes, dtype=float)
    if is_dsk(path):
        mesh, frame, center = load_dsk(spice, path)
        return mesh, np.eye(3), frame, center
    mesh = trimesh.load(path, force='mesh', process=False)
    return mesh, M, None, None


def check_orientation(mesh, two_sided):
    """Warn when face winding is inconsistent (some normals point inwards)."""
    merged = mesh.copy()
    merged.merge_vertices()
    degenerate = int((mesh.area_faces == 0).sum())
    if degenerate:
        print('  note: {} zero-area faces (they receive no energy)'.format(degenerate))
    if not merged.is_winding_consistent and not two_sided:
        print('  WARNING: face winding is not consistent, some normals may point '
              'inwards. Consider "two_sided": true.')


def occluder_meshes(spice, entries, times, target, target_frame, M, path):
    """
    Returns ``at(k)``: the occluding objects at sample ``k``, in model
    coordinates (the kernels must stay loaded while it is used).
    Each entry: {"model": file, "frame": ..., "center": ..., "model_axes": ...};
    frame and centre default to the DSK ones.
    """
    import trimesh

    parts = []
    for e in entries:
        mesh, Mo, frame, center = load_model(path(e['model']), e.get('model_axes', 'identity'),
                                             spice)
        frame = e.get('frame') or frame
        center = e.get('center') or center
        if not frame or not center:
            raise ValueError('occluder {} needs "frame" and "center"'.format(e['model']))
        v = mesh.vertices @ Mo.T  # into the occluder frame
        parts.append((v, mesh.faces, frame, center))
        print('Occluder {}: {} faces ({}, {})'.format(e['model'], len(mesh.faces), frame, center))

    cache = [None] * len(parts)

    def at(k):
        et = times[k]
        meshes = []
        for i, (v, f, frame, center) in enumerate(parts):
            R = spice.pxform(frame, target_frame, et)
            t = spice.spkpos(center, et, target_frame, 'NONE', target)[0]
            c = cache[i]
            # rebuild only the parts that moved (keeps the ray scenes of fixed parts)
            if c is None or not (np.allclose(R, c[0], atol=1e-10) and np.allclose(t, c[1], atol=1e-9)):
                vm = (v @ R.T + t) @ M  # occluder frame -> target frame -> model
                c = cache[i] = (R, t, trimesh.Trimesh(vertices=vm, faces=f, process=False))
            meshes.append(c[2])
        return meshes

    return at


def run(config, base_dir='.'):
    import spiceypy as spice

    def path(p):
        return p if os.path.isabs(p) else os.path.join(base_dir, p)

    spice.furnsh(path(config['metakernel']))
    try:
        for k in config.get('kernels', []):
            spice.furnsh(path(k))
        times = sample_times(spice, config)
        mesh, M, dsk_frame, dsk_center = load_model(
            path(config['model']), config.get('model_axes', 'identity'), spice)
        target = config.get('target') or dsk_center
        frame = config.get('target_frame') or dsk_frame
        config['target'], config['target_frame'] = target, frame
        lt = config.get('lt', 'LT+S')
        print('Target {} ({}), {} samples from {} to {}'.format(
            target, frame, len(times), config['utc0'], config['utcf']))

        dirs, flux, eclipse, dist_au = sun_geometry(
            spice, times, target, frame, lt,
            eclipse_bodies=config.get('eclipse_bodies', []),
            solar_constant=config.get('solar_constant', SOLAR_CONSTANT))
        utc_times = [spice.et2utc(et, 'ISOC', 0) for et in times]
        occ = None
        if config.get('occluders'):
            occ = occluder_meshes(spice, config['occluders'], times, target, frame, M, path)

        dirs_model = dirs @ M  # (M.T @ s) for each row
        print('Model {}: {} faces'.format(config['model'], len(mesh.faces)))
        check_orientation(mesh, config.get('two_sided', False))
        options = dict(self_shadowing=config.get('self_shadowing', True),
                       two_sided=config.get('two_sided', False), occluders=occ)

        bins = config.get('sun_angle_bins')
        if not bins:
            result = compute_insolation(mesh, times, dirs_model, flux, **options)
        else:
            angles = sun_angles(spice, times, bins['axis'], bins.get('frame', frame),
                                bins.get('observer', target), lt)
            base_w = trapezoid_weights(times)
            edges = bins['edges']
            results = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mask = (angles >= lo) & (angles < hi if hi < edges[-1] else angles <= hi)
                hours = float((base_w * mask).sum() / 3600)
                print('Sun angle {}-{} deg: {} samples, {:.1f} h'.format(lo, hi, int(mask.sum()), hours))
                res = compute_insolation(mesh, times, dirs_model, flux,
                                         weights=base_w * mask, **options) if mask.any() else None
                results.append((lo, hi, mask, hours, res))
    finally:
        spice.kclear()

    if not bins:
        write_outputs(config, mesh, result, times, utc_times, dirs_model, flux,
                      eclipse, dist_au, path(config['output']))
        return result

    # one set of outputs per angle range, with a common colour scale
    quantity = bins.get('quantity', 'mean_flux')
    vmax = config.get('vmax')
    if vmax is None:
        vmax = max(float(r[quantity].max()) for *_, r in results if r is not None)
    if quantity == 'energy':
        vmax /= 1e6
    name = config.get('name') or os.path.splitext(os.path.basename(config['model']))[0]
    summary = []
    for lo, hi, mask, hours, res in results:
        if res is None:
            continue
        cfg = dict(config, name='{}_sun{:03d}-{:03d}'.format(name, int(lo), int(hi)),
                   quantity=quantity, vmin=config.get('vmin', 0.0) or 0.0, vmax=vmax)
        idx = np.flatnonzero(mask)
        write_outputs(cfg, mesh, res, times[idx], [utc_times[i] for i in idx],
                      dirs_model[idx], flux[idx], eclipse[idx], dist_au[idx],
                      path(config['output']))
        summary.append({'range_deg': [lo, hi], 'hours': hours, 'samples': int(mask.sum()),
                        'name': cfg['name'],
                        'intervals': [{'start': a, 'end': b, 'hours': round(h, 3)}
                                      for a, b, h in mask_intervals(mask, times, utc_times)]})
    with open(os.path.join(path(config['output']), name + '_sun_bins.json'), 'w') as f:
        json.dump({'axis': bins['axis'], 'frame': bins.get('frame', frame),
                   'quantity': quantity, 'vmax': vmax, 'bins': summary}, f, indent=2)
    # Sun angle per sample, to plot the timeline
    with open(os.path.join(path(config['output']), name + '_sun_angle.csv'), 'w') as f:
        f.write('utc,sun_angle_deg\n')
        for u, a in zip(utc_times, angles):
            f.write('{},{:.3f}\n'.format(u, a))
    return results


def write_outputs(config, mesh, result, times, utc_times, dirs_model, flux,
                  eclipse, dist_au, outdir):
    os.makedirs(outdir, exist_ok=True)
    name = config.get('name') or os.path.splitext(os.path.basename(config['model']))[0]
    quantity = config.get('quantity', 'energy')
    if quantity == 'energy' and len(times) < 2:
        quantity = 'mean_flux'  # a single epoch has no duration
    label, unit = QUANTITIES[quantity]
    values = result[quantity]
    if quantity == 'energy' and config.get('energy_unit', 'MJ') == 'MJ':
        values = values / 1e6
        unit = 'MJ/m$^2$'

    rgba, norm = face_colors(values, config.get('colormap', 'inferno'),
                             config.get('vmin'), config.get('vmax'),
                             config.get('log_scale', False))
    full_label = '{} [{}]'.format(label, unit) if unit else label

    base = os.path.join(outdir, name + '_insolation')
    np.savez_compressed(base + '.npz', times_et=times, utc=np.array(utc_times),
                        sun_dirs=dirs_model, sun_flux=flux, eclipse=eclipse,
                        sun_distance_au=dist_au, face_normals=mesh.face_normals,
                        face_centers=mesh.triangles_center, quantity=quantity,
                        **result)
    cm = coloured_mesh(mesh, rgba)
    cm.export(base + '.ply')
    cm.export(base + '.glb')
    save_colorbar(norm, config.get('colormap', 'inferno'), full_label,
                  base + '_colorbar.png')
    title = '{}  {} - {}'.format(name, utc_times[0], utc_times[-1])
    weights = trapezoid_weights(times) * flux
    mean_dir = (dirs_model * weights[:, None]).sum(axis=0)
    if np.linalg.norm(mean_dir) == 0:
        mean_dir = dirs_model[0]
    save_preview(mesh, rgba, norm, config.get('colormap', 'inferno'), full_label,
                 title, mean_dir, base + '_preview.png')

    with open(base + '_summary.json', 'w') as f:
        area = mesh.area_faces
        json.dump({
            'model': config['model'],
            'target': config['target'],
            'target_frame': config['target_frame'],
            'utc0': utc_times[0],
            'utcf': utc_times[-1],
            'samples': len(times),
            'faces': int(len(mesh.faces)),
            'quantity': quantity,
            'min': float(values.min()),
            'max': float(values.max()),
            'area_weighted_mean': float((values * area).sum() / area.sum()),
            'time_in_eclipse_fraction': float(1 - np.average(eclipse, weights=trapezoid_weights(times))) if len(times) > 1 else float(1 - eclipse[0]),
            'sun_distance_au_range': [float(dist_au.min()), float(dist_au.max())],
        }, f, indent=2)
    print('Outputs written to {}'.format(outdir))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument('config', nargs='?', default='config_insolation.json')
    args = parser.parse_args(argv)
    with open(args.config) as f:
        config = json.load(f)
    run(config, base_dir=os.path.dirname(os.path.abspath(args.config)))


if __name__ == '__main__':
    main()
