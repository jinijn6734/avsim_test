import math

LATERAL_ACCELERATION = 0.8
FINISH_SLOWDOWN = 8.0
FINISH_STOP = 1.0


def target_speed(cruise, curvature, remaining=math.inf):
    speed = min(cruise, math.sqrt(LATERAL_ACCELERATION / max(abs(curvature), 0.01)))
    if remaining < FINISH_SLOWDOWN:
        speed = min(speed, math.sqrt(max(0.0, 1.2 * (remaining - 0.8))))
    if remaining < FINISH_STOP:
        speed = 0.0
    return speed


def ramp(previous, target, step=0.06):
    return min(target, previous + step)


OFF_ROUTE = 2.0
STALE_ODOM = 0.4
LATCHED = ("OFF_ROUTE",)
SCHOOL_ZONE_SPEED = 10 / 3.6
SIGN_CONFIRMATION_DISTANCE = 30.0
ZONE_EXIT_CLEAR_DISTANCE = 4.0


def fault(lateral_error, odom_age):
    if lateral_error > OFF_ROUTE:
        return "OFF_ROUTE"
    if odom_age > STALE_ODOM:
        return "STALE_ODOM"
    return ""


class SchoolZone:
    def __init__(self):
        self.active = False
        self.sign_valid_until = -math.inf
        self.last_sign_visible = False
        self.clear_since = None

    def observe(self, sign_visible, red_pavement, crosswalk, progress, fresh_sequence=True):
        if not fresh_sequence:
            self.clear_since = None
            self.last_sign_visible = False
        if sign_visible and not self.active and (not self.last_sign_visible or progress <= self.sign_valid_until):
            self.sign_valid_until = progress + SIGN_CONFIRMATION_DISTANCE
        self.last_sign_visible = sign_visible

        if red_pavement is True and progress <= self.sign_valid_until:
            self.active = True
            self.sign_valid_until = -math.inf
        if not self.active or red_pavement is not False or crosswalk is not False:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = progress
        elif progress - self.clear_since >= ZONE_EXIT_CLEAR_DISTANCE:
            self.active = False
            self.clear_since = None

    def limit_speed(self, target):
        return min(target, SCHOOL_ZONE_SPEED) if self.active else target


class SignalApproach:
    def __init__(self):
        self.start_gate = True
        self.waiting = True
        self.braking = False
        self.line_at = None
        self.reference = None
        self.greens = 0

    def observe(self, view, progress, fresh_sequence=True):
        if self.line_at is not None and not self.waiting and self.line_at <= progress:
            self.line_at = None
        if view.bumper_distance is not None:
            measured = progress + view.bumper_distance
            if self.line_at is None or not self.waiting or abs(measured - self.line_at) < 2.0:
                self.line_at = measured
        if view.signal in ("red", "yellow") and (self.start_gate or self.line_at is not None):
            self.waiting = True
            self.reference = view.lamp
        if not self.waiting:
            return
        if view.signal != "green":
            self.greens = 0
            return
        _, y, _, h, center = view.lamp
        if self.reference is not None:
            _, prior_y, _, prior_h, prior_center = self.reference
            if h < prior_h * 0.55 or abs(center - prior_center) > max(20, 4 * h) or abs(y - prior_y) > max(16, 3 * h):
                self.greens = 0
                return
        self.greens = self.greens + 1 if fresh_sequence else 1
        self.reference = view.lamp
        if self.greens >= 2:
            self.start_gate = self.waiting = False
            self.braking = False
            self.reference = None
            self.greens = 0

    def limit_speed(self, target, speed, progress):
        if not self.waiting:
            return target
        if self.start_gate or self.braking:
            return 0.0
        distance = self.line_at - progress
        braking_distance = 0.8 + 0.08 * abs(speed) + 0.08 * speed ** 2
        if distance <= braking_distance:
            self.braking = True
            return 0.0
        return min(target, math.sqrt(2.0 * (distance - 0.8)))
