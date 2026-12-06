import numpy as np
from ackermann_msgs.msg import AckermannDrive

from .settings import MAX_STEERING


def action_values(command):
    return np.array([command.speed, command.steering_angle], dtype=np.float32)


def as_ackermann(action):
    values = np.asarray(action, dtype=np.float32)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("행동은 유한한 [목표 속도(m/s), 조향각(rad)] 두 값이어야 합니다.")
    return AckermannDrive(
        speed=float(values[0]),
        steering_angle=float(np.clip(values[1], -MAX_STEERING, MAX_STEERING)),
    )


def predict_command(policy, sensors, receipt_ns):
    observation = sensors.observation_at(receipt_ns)
    if observation is None:
        return AckermannDrive()
    return as_ackermann(policy(observation))
