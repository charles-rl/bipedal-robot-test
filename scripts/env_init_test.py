import time

import mujoco
import mujoco.viewer

m = mujoco.MjModel.from_xml_path('bipedal-robot/scene.xml')
d = mujoco.MjData(m)

floor_z = 0.0
clearance = 0.02  # 2 cm above the floor
right_foot_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot_contact")

mujoco.mj_forward(m, d)

# Example for a site frame; swap to d.xpos[right_foot_id] if it's a body ID
foot_z = d.site_xpos[right_foot_id][2]

# If foot_z is below floor_z, (floor_z - foot_z) is positive (lifts the robot up)
d.qpos[2] += (floor_z - foot_z) + clearance
mujoco.mj_forward(m, d)
m.opt.gravity[2] = m.opt.gravity[2] * 0.1

with mujoco.viewer.launch_passive(m, d) as viewer:
  start = time.time()
  while viewer.is_running() and time.time() - start < 300:
    step_start = time.time()

    # mj_step can be replaced with code that also evaluates
    # a policy and applies a control signal before stepping the physics.
    mujoco.mj_step(m, d)

    # Example modification of a viewer option: toggle contact points every two seconds.
    with viewer.lock():
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(d.time % 2)

    # Pick up changes to the physics state, apply perturbations, update options from GUI.
    viewer.sync()

    # Rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)