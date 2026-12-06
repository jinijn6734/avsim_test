import math

from team_07.control import LATCHED, SCHOOL_ZONE_SPEED, SchoolZone, fault, ramp, target_speed


def test_straight_road_runs_at_cruise():
    assert target_speed(5.0, 0.0, 500.0) == 5.0


def test_curve_slows_down():
    assert math.isclose(target_speed(5.0, 0.2, 500.0), 2.0)


def test_slows_and_stops_at_finish():
    assert target_speed(5.0, 0.0, 5.0) < 2.5
    assert target_speed(5.0, 0.0, 0.5) == 0.0


def test_ramp_limits_acceleration_but_not_braking():
    assert math.isclose(ramp(1.0, 5.0), 1.06)
    assert ramp(4.0, 0.0) == 0.0


def test_stale_odom_pauses_but_only_leaving_the_route_latches():
    assert fault(0.2, 0.1) == ""
    assert fault(0.2, 0.6) == "STALE_ODOM"
    assert fault(2.5, 0.1) == "OFF_ROUTE"
    assert fault(2.5, 0.6) == "OFF_ROUTE"
    assert "STALE_ODOM" not in LATCHED and "OFF_ROUTE" in LATCHED


def test_school_zone_needs_a_recent_sign_and_red_pavement():
    zone = SchoolZone()
    zone.observe(False, True, False, 0)
    zone.observe(True, False, False, 4)
    zone.observe(False, True, False, 45)
    assert not zone.active
    zone.observe(True, None, None, 46)
    assert not zone.active
    zone.observe(False, True, False, 48)
    assert zone.active
    assert zone.limit_speed(5) == SCHOOL_ZONE_SPEED
    assert zone.limit_speed(0) == 0


def test_school_zone_exits_on_confirmed_clear_road_and_ignores_a_lingering_sign():
    zone = SchoolZone()
    zone.observe(True, True, False, 0)
    for progress, red, crossing in [(3, False, False), (7, None, None), (8, False, False),
                                    (12, False, True), (15, False, False)]:
        zone.observe(False, red, crossing, progress)
        assert zone.active
    zone.observe(True, False, False, 22, fresh_sequence=False)
    assert zone.active
    zone.observe(True, False, False, 26)
    assert not zone.active
    zone.observe(True, True, False, 27)
    assert not zone.active
