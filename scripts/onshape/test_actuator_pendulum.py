import time

import mujoco
import mujoco.viewer

m = mujoco.MjModel.from_xml_path('./actuator-sts3215/scene.xml')
d = mujoco.MjData(m)

FRAME_SKIP = 10

with mujoco.viewer.launch_passive(m, d) as viewer:
  # Close the viewer automatically after 200 wall-seconds.
  start = time.time()
  while viewer.is_running() and time.time() - start < 200:
    step_start = time.time()
    
    #####################

    # 1. Command target angle (rad) — replace with your test signal later
    # d.ctrl[0] = 0.0

    # 2. Step physics FRAME_SKIP times, so the effective simulation timestep is 200Hz (0.005s)
    for _ in range(FRAME_SKIP):
        mujoco.mj_step(m, d)

    # 3. Read observations (output shaft = actuator + backlash)
    q_out = d.qpos[0] + d.qpos[1]       # output position (rad)
    omega_out = d.qvel[0] + d.qvel[1]   # output velocity (rad/s)
    tau_sim = d.actuator_force[0]       # applied actuator torque (N*m)

    obs = [q_out, omega_out, tau_sim]
    print(obs)
    
    #####################

    # Example modification of a viewer option: toggle contact points every two seconds.
    with viewer.lock():
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(d.time % 2)

    # Pick up changes to the physics state, apply perturbations, update options from GUI.
    viewer.sync()

    # Rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)