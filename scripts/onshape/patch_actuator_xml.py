from lxml import etree
import numpy as np

BASE_PLATE_NAME = "bottom_base_plate"
PATH_TO_XML = "./actuator-sts3215/actuator_joint.xml"

def check_attrs(el, expected_nums=None, expected_strs=None, ctx=""):
    assert el is not None, f"Missing element: {ctx}"
    for k, val in (expected_nums or {}).items():
        raw = el.get(k)
        assert raw is not None, f"Missing '{k}' on {ctx}"
        got = np.fromstring(raw, sep=" ")
        exp = np.atleast_1d(val)
        assert got.shape == exp.shape and np.allclose(got, exp, rtol=1e-9, atol=1e-12), (
            f"{ctx}@{k}: expected {exp.tolist()}, got {got.tolist()}"
        )
    for k, val in (expected_strs or {}).items():
        assert el.get(k) == val, f"{ctx}@{k}: expected {val!r}, got {el.get(k)!r}"

parser = etree.XMLParser(remove_blank_text=True, remove_comments=False)
tree = etree.parse(f"{PATH_TO_XML}", parser)
root = tree.getroot()

# Raise the bottom baseplate by 0.2 units to avoid collision with the ground
base_plate = root.find(f".//body[@name='{BASE_PLATE_NAME}']")
base_plate.set("pos", "0 0 0.2")

# Remove the freejoint if it exists since we want it to be in a fixed place
freejoint = base_plate.find("freejoint")
if freejoint is not None:
    base_plate.remove(freejoint)

# This is specifically for the STS3215 actuator since the joint is free to move and there are no joint limits
act_joint = root.find(".//joint[@name='actuator']")
act_joint.set("limited", "false")

####### CHECKING IF IMPLEMENTATIONS ARE CORRECT #######

# 1. Check <default class="Actuator-STS3215"> exists
act_def = root.find(".//default[@class='Actuator-STS3215']")
assert act_def is not None, "Missing <default class='Actuator-STS3215'>"

# 2. Check <default class="STS3215"> inside it
sts_def = act_def.find("default[@class='STS3215']")
assert sts_def is not None, "Missing <default class='STS3215'>"
check_attrs(
    sts_def.find("joint"),
    expected_nums={"damping": 0.60, "frictionloss": 0.052, "armature": 0.028},
    ctx="STS3215/joint",
)
check_attrs(
    sts_def.find("position"),
    expected_nums={"kp": 998.22, "kv": 2.731, "forcerange": [-2.94, 2.94]},
    ctx="STS3215/position",
)

# 3. Check <default class="backlash"> inside it
bkl_def = act_def.find("default[@class='backlash']")
assert bkl_def is not None, "Missing <default class='backlash'>"
lim = np.deg2rad(0.87)  # 0.015184364492350668
check_attrs(
    bkl_def.find("joint"),
    expected_nums={"damping": 0.01, "frictionloss": 0.0, "armature": 0.01, "range": [-lim, lim]},
    expected_strs={"limited": "true"},
    ctx="backlash/joint",
)

# 4. Check <contact> block exists and has the correct <exclude> entry
contact_el = root.find("contact")
assert contact_el is not None, "Missing <contact> block"

check_attrs(
    contact_el.find("exclude[@body1='pendulum'][@body2='bottom_base_plate']"),
    expected_strs={"body1": "pendulum", "body2": "bottom_base_plate"},
    ctx="contact/exclude",
)

# 5. Check every STS3215 joint has limited="false" and a matching backlash joint in the same <body>
sts_joints = root.findall(".//joint[@class='STS3215']")
assert len(sts_joints) > 0, "No <joint class='STS3215'> found"

for act_joint in sts_joints:
    jname = act_joint.get("name", "<unnamed>")
    check_attrs(
        act_joint,
        expected_nums={"axis": [0, 0, 1]},
        expected_strs={"type": "hinge", "class": "STS3215", "limited": "false"},
        ctx=f"joint[@name='{jname}']",
    )

    body = act_joint.getparent()
    # Match backlash_joint (or any sibling joint[@class='backlash'] if you have multiple joints)
    bkl_joint = body.find("joint[@name='backlash_joint']")
    if bkl_joint is None:
        bkl_joint = body.find("joint[@class='backlash']")
    check_attrs(
        bkl_joint,
        expected_nums={"axis": [0, 0, 1]},
        expected_strs={"name": "backlash_joint", "type": "hinge", "class": "backlash"},
        ctx=f"body[@name='{body.get('name')}']/backlash_joint",
    )

# 6. Check <actuator>/<position> has ctrlrange (and optional forcerange override)
actuator_block = root.find("actuator")
assert actuator_block is not None, "Missing <actuator> block"

pos_act = actuator_block.find("position[@name='actuator']")
expected_pos_nums = {"ctrlrange": [-3.14159, 3.14159]}

check_attrs(
    pos_act,
    expected_nums=expected_pos_nums,
    expected_strs={"class": "STS3215", "name": "actuator", "joint": "actuator"},
    ctx="actuator/position[@name='actuator']",
)

xml_bytes = etree.tostring(
    tree,
    encoding="utf-8",
    xml_declaration=False,
    pretty_print=True,
)

# To preserve the XML declaration above
# usually encoding = "utf-8" comes out but we want to make sure it is exactly the same as before
with open(f"{PATH_TO_XML}", "wb") as f:
    f.write(b'<?xml version="1.0" ?>\n' + xml_bytes)

print(f"Patched {PATH_TO_XML} successfully.")
