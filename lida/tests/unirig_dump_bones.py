import sys, json, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
out = {}
for f in sys.argv[1:-1]:
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.armatures): bpy.data.armatures.remove(a)
    bpy.ops.import_scene.fbx(filepath=f)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = arm.matrix_world
    bones = arm.data.bones
    names = [b.name for b in bones]
    out[f.split("/")[-2]] = {"head": [list(M @ b.head_local) for b in bones], "tail": [list(M @ b.tail_local) for b in bones],
                             "parent": [names.index(b.parent.name) if b.parent else -1 for b in bones]}
json.dump(out, open(sys.argv[-1], "w"))
print("dumped", list(out))
