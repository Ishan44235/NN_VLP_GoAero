import os
import shutil
import re

# Base directory containing the folders
base_dir = r"C:\Users\ishan\gust\rmax\history"

# Output directory (same as base)
output_dir = r"C:\Users\ishan\Documents\NN_VLP_GoAero"

# Find the next available history number
def get_next_number():
    existing = []
    for f in os.listdir(output_dir):
        match = re.match(r"history(\d+)\.his", f)
        if match:
            existing.append(int(match.group(1)))
    return max(existing, default=0) + 1

counter = get_next_number()
counter = 33
# Collect subfolders first (so we can delete after)
subfolders = [
    os.path.join(base_dir, d)
    for d in os.listdir(base_dir)
    if os.path.isdir(os.path.join(base_dir, d))
]

for folder in subfolders:
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.endswith(".his"):
                src_path = os.path.join(root, file)
                new_name = f"history{counter}.his"
                dst_path = os.path.join(output_dir, new_name)

                shutil.move(src_path, dst_path)
                print(f"Moved: {src_path} → {dst_path}")
                counter += 1

    # Delete the folder after all .his files are moved out
    shutil.rmtree(folder)
    print(f"Deleted folder: {folder}")

print("Done!")