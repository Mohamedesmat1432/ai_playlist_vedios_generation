"""Headless Blender CLI utility to bake .glb/.vrm 3D characters into transparent PNG/WebM clips.

Usage (requires Blender installed locally):
  blender --background --python tools/blender_bake_actor.py -- \\
    --input my_avatar.glb --out assets/repo/characters/my_3d_actor --mood explaining --frames 48
"""

import argparse
import os
import sys


def _parse_args():
  argv = sys.argv
  if "--" in argv:
    argv = argv[argv.index("--") + 1 :]
  else:
    argv = []
  p = argparse.ArgumentParser(description="Bake a 3D GLB/FBX actor into transparent studio frames")
  p.add_argument("--input", required=True, help="Path to .glb/.gltf/.fbx actor file")
  p.add_argument("--out", required=True, help="Output directory under assets/repo/characters/<id>")
  p.add_argument("--mood", default="explaining")
  p.add_argument("--frames", type=int, default=48)
  p.add_argument("--size", type=int, default=512)
  return p.parse_args(argv)


def main():
  try:
    import bpy  # type: ignore
  except ImportError:
    print("This utility must be executed inside Blender (`blender --background --python tools/blender_bake_actor.py -- ...`).")
    return 1

  args = _parse_args()
  bpy.ops.wm.read_factory_settings(use_empty=True)
  ext = os.path.splitext(args.input)[1].lower()
  if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=args.input)
  elif ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=args.input)
  else:
    raise ValueError(f"Unsupported 3D model format: {ext}")

  scene = bpy.context.scene
  scene.render.engine = "BLENDER_EEVEE"
  scene.render.film_transparent = True
  scene.render.resolution_x = args.size
  scene.render.resolution_y = args.size
  scene.render.image_settings.file_format = "PNG"
  scene.render.image_settings.color_mode = "RGBA"
  scene.frame_start = 1
  scene.frame_end = max(1, int(args.frames))

  # Add key + rim studio lights and camera
  cam_data = bpy.data.cameras.new("StudioCam")
  cam_obj = bpy.data.objects.new("StudioCam", cam_data)
  scene.collection.objects.link(cam_obj)
  cam_obj.location = (0.0, -2.4, 1.35)
  cam_obj.rotation_euler = (1.48, 0.0, 0.0)
  scene.camera = cam_obj

  light_data = bpy.data.lights.new("KeyLight", type="AREA")
  light_data.energy = 180.0
  light_obj = bpy.data.objects.new("KeyLight", light_data)
  scene.collection.objects.link(light_obj)
  light_obj.location = (1.6, -1.8, 2.2)

  out_dir = os.path.join(args.out, "frames", args.mood)
  os.makedirs(out_dir, exist_ok=True)
  scene.render.filepath = os.path.join(out_dir, "frame_")
  bpy.ops.render.render(animation=True)
  print(f"Baked {args.frames} transparent RGBA frames -> {out_dir}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
