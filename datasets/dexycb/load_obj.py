def split_obj_from_mesh(objMesh):
    # objMesh = trimesh.load(mesh_path, process=False)
    object_points1, _ = trimesh.sample.sample_surface(objMesh, 128)
    object_points2, _ = trimesh.sample.sample_surface(objMesh, 384)
    object_points3, _ = trimesh.sample.sample_surface(objMesh, 512)
    obj_pc = np.concatenate((object_points1,object_points2,object_points3), axis=0)
    return obj_pc