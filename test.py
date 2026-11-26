import open3d as o3d
import numpy as np

mesh = o3d.io.read_triangle_mesh(
    "C01-10/C03/template/frame000001_cam001.ply"
)

mesh.compute_vertex_normals()

# o3d.visualization.draw_geometries([mesh])


mesh.translate(-mesh.get_center())

R = mesh.get_rotation_matrix_from_xyz((0, 0, np.pi / 2))
mesh.rotate(R, center=mesh.get_center())

mesh.scale(1.2, center=mesh.get_center())

o3d.visualization.draw_geometries([mesh])

# Check the mesh after transformations

print("Center:")
print(mesh.get_center())

print("\nDimensions:")
print(mesh.get_axis_aligned_bounding_box().get_extent())