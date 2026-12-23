"""
SPiBlender - Render an insolation map with Blender
==================================================

Renders the coloured model written by ``insolation.py`` (``*_insolation.ply``)
from several directions with Cycles. The colours are shown unlit (emission
shader, "Standard" view transform) so that they match the colour bar.

Usage:

    blender -b -P insolation_blender.py -- SIM/insolation/juice_insolation.ply
    python insolation_blender.py SIM/insolation/juice_insolation.ply   # bpy module

Options (after ``--`` when running inside Blender):

    --views sun,anti,side   views to render: sun (from the mean Sun direction),
                            anti (opposite side), side, +x, -x, +y, -y, +z, -z
    --resolution 1024       image size in pixels
    --samples 16            Cycles samples
    --output DIR            output directory (default: next to the PLY)
    --zoom 1.0              zoom factor around the model centre (close-ups)
    --suffix TEXT           text added to the image names
    --view-vector x,y,z     fixed direction for the sun/anti/side views
    --save-blend            also save the scene as a .blend file
"""

import argparse
import math
import os
import sys

import bpy
import mathutils
import numpy as np


def parse_args():
    argv = sys.argv
    argv = argv[argv.index('--') + 1:] if '--' in argv else argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument('ply')
    p.add_argument('--views', default='sun,anti,side')
    p.add_argument('--resolution', type=int, default=1024)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--output', default=None)
    p.add_argument('--zoom', type=float, default=1.0,
                   help='zoom factor around the model centre (e.g. 5 for a close-up)')
    p.add_argument('--suffix', default='', help='text added to the image names')
    p.add_argument('--view-vector', default=None,
                   help='x,y,z: fixed direction used for the "sun"/"anti"/"side" views '
                        '(e.g. to render several maps from the same point of view)')
    p.add_argument('--save-blend', action='store_true')
    return p.parse_args(argv)


def mean_sun_direction(ply_path):
    """Flux-weighted mean Sun direction from the matching .npz, if present."""
    npz = os.path.splitext(ply_path)[0] + '.npz'
    if not os.path.exists(npz):
        return np.array([1.0, 0.0, 0.0])
    data = np.load(npz)
    dirs, flux, t = data['sun_dirs'], data['sun_flux'], data['times_et']
    w = np.gradient(t) if len(t) > 1 else np.ones(len(t))
    d = (dirs * (w * flux)[:, None]).sum(axis=0)
    if np.linalg.norm(d) == 0:
        d = dirs[0]
    return d / np.linalg.norm(d)


def view_direction(name, sun):
    axes = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0),
            '-y': (0, -1, 0), '+z': (0, 0, 1), '-z': (0, 0, -1)}
    if name == 'sun':
        return sun
    if name == 'anti':
        return -sun
    if name == 'side':
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(up, sun)) > 0.95:
            up = np.array([0.0, 1.0, 0.0])
        side = np.cross(up, sun)
        return side / np.linalg.norm(side)
    return np.array(axes[name], dtype=float)


def setup_scene(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    world = bpy.data.worlds.new('World')
    world.color = (0, 0, 0)
    scene.world = world
    return scene


def import_model(path):
    bpy.ops.wm.ply_import(filepath=path)
    obj = bpy.context.selected_objects[0]
    mesh = obj.data
    mat = bpy.data.materials.new('Insolation')
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    attr = nodes.new('ShaderNodeVertexColor')
    if mesh.color_attributes:
        attr.layer_name = mesh.color_attributes[0].name
    emit = nodes.new('ShaderNodeEmission')
    out = nodes.new('ShaderNodeOutputMaterial')
    links.new(attr.outputs['Color'], emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    mesh.materials.append(mat)
    return obj


def add_camera(scene, obj, zoom=1.0):
    corners = np.array([obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box])
    center = corners.mean(axis=0)
    radius = np.linalg.norm(corners - center, axis=1).max()
    cam_data = bpy.data.cameras.new('Camera')
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 2.05 * radius / zoom
    cam_data.clip_start = radius * 1e-3
    cam_data.clip_end = radius * 10
    cam = bpy.data.objects.new('Camera', cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam, center, radius


def point_camera(cam, center, radius, direction):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    cam.location = mathutils.Vector(center + 3 * radius * direction)
    up = 'Z' if abs(direction[2]) < 0.95 else 'Y'
    cam.rotation_euler = mathutils.Vector(-direction).to_track_quat('-Z', up).to_euler()


def main():
    args = parse_args()
    ply = os.path.abspath(args.ply)
    outdir = args.output or os.path.dirname(ply)
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, os.path.splitext(os.path.basename(ply))[0])

    scene = setup_scene(args)
    obj = import_model(ply)
    cam, center, radius = add_camera(scene, obj, args.zoom)
    sun = mean_sun_direction(ply)
    if args.view_vector:
        sun = np.array([float(x) for x in args.view_vector.split(',')])
        sun /= np.linalg.norm(sun)

    for view in args.views.split(','):
        view = view.strip()
        point_camera(cam, center, radius, view_direction(view, sun))
        scene.render.filepath = '{}_render_{}{}.png'.format(
            base, view.replace('+', 'p').replace('-', 'm'), args.suffix)
        bpy.ops.render.render(write_still=True)
        print('Rendered', scene.render.filepath)

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=base + '.blend')


if __name__ == '__main__':
    main()
