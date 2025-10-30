import os


def out_property_ply(out_root, position_np, property_name, data_col, data_normal=[]):
    ply_filename = out_root.joinpath(f"point_cloud_{property_name}.ply")
    with open(ply_filename, "w") as ply_file:
        ply_file.write("ply\n")
        ply_file.write("format ascii 1.0\n")
        ply_file.write(f"element vertex {len(position_np)}\n")
        ply_file.write("property float x\n")
        ply_file.write("property float y\n")
        ply_file.write("property float z\n")
        ply_file.write("property uchar red\n")
        ply_file.write("property uchar green\n")
        ply_file.write("property uchar blue\n")
        if len(data_normal) > 0:
            ply_file.write("property float nx\n")
            ply_file.write("property float ny\n")
            ply_file.write("property float nz\n")
        ply_file.write("end_header\n")

        for i in range(len(position_np)):
            for c in range(0, 3):
                ply_file.write(str(position_np[i][c]))
                ply_file.write(" ")
            for c in range(0, 3):
                ply_file.write(str(int(data_col[i][c] * 255.99)))
                ply_file.write(" ")
            if len(data_normal) > 0:
                for c in range(0, 3):
                    ply_file.write(str(data_normal[i][c]))
                    ply_file.write(" ")
            ply_file.write("\n")

    print(f"Write property \'{property_name}\' to: {ply_filename}")
