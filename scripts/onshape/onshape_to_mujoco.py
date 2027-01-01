import os
import shutil
import subprocess

environment_name = "actuator-sts3215"
os.makedirs(f"./{environment_name}", exist_ok=True)
shutil.copy("./scripts/onshape/config.json", f"./{environment_name}/config.json")
subprocess.run(["onshape-to-robot", f"{environment_name}"]) 
