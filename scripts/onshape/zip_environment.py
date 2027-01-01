from scripts.onshape.onshape_to_mujoco import environment_name
import subprocess

subprocess.run(["zip", "-r", f"{environment_name}.zip", f"{environment_name}"])
