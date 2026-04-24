from cyberwave import Cyberwave
import time

cw = Cyberwave(api_key="cw_bd727f1c01cef809cdfa6bb15c7f560d2c6376456dc5e0e5e083d9d1e471fc66")
robot = cw.twin(
    "the-robot-studio/so101",
    twin_id="b6f86099-3a43-4ece-b374-3ab4870aa300",
    environment_id="ecd49837-a13f-45d3-aa2c-53b880d6dc22"
)

time.sleep(3)

# 1. Check what joint names the SDK expects
print("=== controllable joints ===")
try:
    names = robot.get_controllable_joint_names()
    print(names)
except Exception as e:
    print(f"ERROR: {e}")

# 2. Try subscribing to joint updates
print("\n=== subscribe_joints ===")
try:
    def on_joint_update(data):
        print(f"  Joint update: {data}")
    
    robot.subscribe_joints(on_joint_update)
    print("Subscribed, waiting 10 seconds for updates...")
    time.sleep(10)
except Exception as e:
    print(f"ERROR: {e}")

# 3. Check robot._data (internal state)
print("\n=== robot._data ===")
try:
    print(type(robot._data))
    if hasattr(robot._data, '__dict__'):
        for k, v in vars(robot._data).items():
            print(f"  {k}: {v}")
    else:
        print(robot._data)
except Exception as e:
    print(f"ERROR: {e}")

# 4. Check _joint_states directly
print("\n=== joints._joint_states ===")
print(robot.joints._joint_states)

# 5. Try refresh
print("\n=== after refresh ===")
try:
    robot.joints.refresh()
    time.sleep(2)
    print("get_all:", robot.joints.get_all())
    print("list:", robot.joints.list())
except Exception as e:
    print(f"ERROR: {e}")

# 6. Try grip/release (these might work even if read doesn't)
print("\n=== capabilities ===")
print(robot.capabilities)

print("\n=== has_capability checks ===")
for cap in ["joints", "gripper", "camera", "navigation", "motion"]:
    print(f"  {cap}: {robot.has_capability(cap)}")