# so101-real2sim-sysid

## Library

Library to control single or multiple STS3215 is from: https://github.com/Mickael-Roger/python-st3215.git

To install the library:
1. `git clone https://github.com/Mickael-Roger/python-st3215.git`
2. `cd python-st3215`
3. `uv sync`
4. `uv pip install -e .`

For now, the library has to be installed after `uv sync`

## Running the scripts

1. `python scripts/single_measure_latency.py`

## Virtual env from scratch

1. `uv venv`
2. `uv init --bare`
3. Use `uv add <package>` to install packages


## OnShape to MuJoCo

### Setting up `.env.` file to get OnShape model
```
# Obtained at https://dev-portal.onshape.com/keys
ONSHAPE_API=https://cad.onshape.com
ONSHAPE_ACCESS_KEY=Your_Access_Key
ONSHAPE_SECRET_KEY=Your_Secret_Key
```

### Onshape to Robot
- Copy paste the url from the assembly you want into `config.json` and update it
- Use `onshape_to_mujoco.py` to generate the environment
- Add the actuator STS3215 default class manually and also the backlash default class, right below this:
```
<mujoco model="Actuator-STS3215">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <default>
    <default class="Actuator-STS3215">
```
Replace this with the new code below:
```
      <joint frictionloss="0.1" armature="0.005"/>
      <position kp="50" dampratio="1"/>
```
Add this:
```
      <!-- Nominal values used for the STS3215 class is from https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.xml -->
      <default class="STS3215">
        <joint damping="0.60" frictionloss="0.052" armature="0.028"/>
        <position kp="998.22" kv="2.731" forcerange="-2.94 2.94"/>
      </default>
      <default class="backlash">
        <!-- +/- 0.87° of backlash -->
        <joint damping="0.01" frictionloss="0" armature="0.01" limited="true" range="-0.015184364492350668 0.015184364492350668"/>
      </default>
      <default class="passive_linkage">
        <joint damping="0.001" frictionloss="0" armature="0.0001"/>
      </default>
      <default class="silicone_foot">
        <geom group="3" condim="4" priority="1"
              friction="0.9 0.03 0.008"
              solref="0.012 1" solimp="0.85 0.95 0.002"/>
      </default>
```
- For every joint, add this line to introduce backlash, change the `name` for every joint:
```
<joint name="backlash_joint" class="backlash" axis="0 0 1" type="hinge"/>
```
- Add each `_wheel` or free rotating joint with the new class `passive_linkage`:
```
<joint axis="0 0 1" name="right_knee2linkage_wheel" type="hinge" class="passive_linkage"/>
```
- Replace the `class="collision"` to use the new `silicone_foot` class. **Only apply to `<geom`**. Also, add a name to it whether it is *right* or *left*.
```
<geom name="left_foot_collision" type="mesh" class="silicone_foot" pos="-0.0359121 0.0986677 -0.0125" quat="0.5 -0.5 -0.5 -0.5" mesh="foot_ball" material="foot_ball_material"/>
```
- Change the floor to be like this:
```
<geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane" material="groundplane"
              condim="4" friction="0.55 0.01 0.002" solref="0.004 1" solimp="0.9 0.95 0.001"/>
```
- Add IMU sensor right after `<worldbody` in `scene.xml`
```
<sensor>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
</sensor>
```
- (Didn't do this) Add this to stop contact between the base plate and pendulum. Place above the `<actuator>` declaration, make sure the body names are accurate.
```
<contact>
    <exclude body1="pendulum" body2="bottom_base_plate"/>
</contact>
```
- Run and pay attention to `patch_actuator_xml.py` it would check if you implemented everything correctly
- Include this line above `<include` in `scene.xml` to declare the desired timestep and the gravity. `implicitfast` is chosen for RL and robotics usage.
```
<option gravity="0 0 -9.80665" integrator="implicitfast" timestep="0.0005"/>
```
- Never change inertia values in the `.xml` files. Just override the mass used in Onshape and rely on its computed inertia values.

