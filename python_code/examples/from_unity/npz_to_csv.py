from pathlib import Path
import numpy as np
import csv


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

HERE = Path(__file__).resolve()
DATA_DIR = HERE.parents[2] / "data"

input_file = DATA_DIR / "traj_mantel_new2_smooth_cropped.npz"
output_dir = DATA_DIR / "csv_files" / (input_file.stem + "_csv")

data = np.load(input_file)

# print(data.files)

# print(positions[0, 1]) # Left gripper: 0, Right gripper: 1
# print(data["gripper_order"])
# print(data["quaternion_order"]) # qw, qx, qy, qz

output_dir.mkdir(parents=True, exist_ok=True)

## Export gripper trajectories

times = data["times"]
positions = data["gripper_positions"]
quaternions = data["gripper_quaternions"]
jaw_status = data["jaw_status"]

n_frames = len(times)

with open(output_dir / "gripper_poses.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["frame", "time",
        "left_x", "left_y", "left_z",
        "left_qw", "left_qx", "left_qy", "left_qz",
        "left_jaw_status",
        "right_x", "right_y", "right_z",
        "right_qw", "right_qx", "right_qy", "right_qz",
        "right_jaw_status"])
    
    for i in range(n_frames):
        writer.writerow([
            i, times[i],
            *positions[i, 0],
            *quaternions[i, 0],
            int(jaw_status[i, 0]),
            *positions[i, 1],
            *quaternions[i, 1],
            int(jaw_status[i, 1])
        ])
        
## Export cloth motion
        
cloth_frames = data["cloth_frames"]
print(cloth_frames.shape)

n_vertices = cloth_frames.shape[1]

with open(output_dir / "cloth_frames.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "frame", "time", "vertex_id", "x", "y", "z"
    ])
    
    for i in range(n_frames):
        for j in range(n_vertices):
            writer.writerow([
                i, times[i], j, *cloth_frames[i, j]
            ])

## Export mesh geometry and connectivity

vertices = data["mesh_vertices"]

with open(output_dir / "mesh_vertices.csv", "w", newline="") as file:
    
    writer = csv.writer(file)
    writer.writerow(["vertex_id", "x", "y", "z"])
    
    for i, vertex in enumerate(vertices):
        writer.writerow([i, *vertex])
        
## Export quadrilateral faces

faces = data["mesh_faces"]

with open(output_dir / "mesh_faces.csv", "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(["face_id", "v0", "v1", "v2", "v3"])
    
    for i, face in enumerate(faces):
        writer.writerow([i, *face])
        
## Export simulation parameters

names = data["sim_param_names"]
values = data["sim_params"]

with open(output_dir / "sim_params.csv", "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(["parameter", "value"])

    for name, value in zip(names, values):
        writer.writerow([name, value])

data.close()
print("Export completed:", output_dir)







