from cyberwave import Cyberwave
import time

cw = Cyberwave(api_key="cw_bd727f1c01cef809cdfa6bb15c7f560d2c6376456dc5e0e5e083d9d1e471fc66")
cw.affect("live")

robot = cw.twin(
    "the-robot-studio/so101",
    twin_id="b6f86099-3a43-4ece-b374-3ab4870aa300",
    environment_id="ecd49837-a13f-45d3-aa2c-53b880d6dc22"
)

time.sleep(5)

# Method 1: robot.get_latest_frame()
try:
    f = robot.get_latest_frame()
    print(f"Method 1 (get_latest_frame): {len(f) if f else 'None'} bytes")
except Exception as e:
    print(f"Method 1 failed: {e}")

# Method 2: robot.capture_frame()
try:
    f = robot.capture_frame()
    print(f"Method 2 (capture_frame): {f}")
except Exception as e:
    print(f"Method 2 failed: {e}")

# Method 3: robot.camera object
try:
    print(f"Method 3 (camera attrs): {dir(robot.camera)}")
    f = robot.camera.read()
    print(f"Method 3 (camera.read): {type(f)}, {len(f) if f else 'None'}")
except Exception as e:
    print(f"Method 3 failed: {e}")

# Method 4: connect to camera twin directly
try:
    cam = cw.twin(
        "the-robot-studio/so101",
        twin_id="0ae41b84-5df0-48ca-97cc-aa28fd29cdd6",
        environment_id="ecd49837-a13f-45d3-aa2c-53b880d6dc22"
    )
    time.sleep(3)
    f = cam.get_latest_frame()
    print(f"Method 4 (camera twin): {len(f) if f else 'None'} bytes")
except Exception as e:
    print(f"Method 4 failed: {e}")