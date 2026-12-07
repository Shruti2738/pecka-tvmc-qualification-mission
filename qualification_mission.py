#!/usr/bin/env python3
"""
qualification_mission.py  -  pecka_tvmc (ROS 2 Humble) autonomous qualification run

    INIT -> DIVE -> SURGE_OUT -> TURN (180 deg cw) -> SURGE_BACK -> HOLD -> DONE
                         any state --(fault)--> ABORTED


RUN
  ros2 run pecka_tvmc qualification_mission.py
  ros2 run pecka_tvmc qualification_mission.py --ros-args \
        -p depth:=0.8 -p surge_speed:=40 -p surge_time:=8 -p turn_direction:=cw \
        -p pid.heave.kp:=6.0 -p pid.yaw.kd:=0.2

  (add `install(PROGRAMS scripts/qualification_mission.py DESTINATION lib/${PROJECT_NAME})`
   to pecka_tvmc/CMakeLists.txt, rebuild, source.  Needs: pip install python-statemachine)

PRE-REQ: pecka_tvmc.launch.py + micro-ROS agent + Xsens driver already running.
"""
from __future__ import annotations

import math
import time
import types
from dataclasses import dataclass, fields
from enum import IntEnum
from functools import reduce
from operator import or_
from typing import Optional

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from statemachine import State, StateMachine

from pecka_tvmc.msg import Command, ControlMode, DoF as DoFMsg
from pecka_tvmc.msg import PidConstants, PidLimits, SensorData, TargetPoint, Thrust

# =============================================================================
#  1. SINGLE SOURCE OF TRUTH  -  edit ONLY this section to change the mission
# =============================================================================

# DoF indices come straight from the package's own DoF.msg (can never drift).
DoF = IntEnum("DoF", {n: getattr(DoFMsg, n) for n in ("SURGE", "SWAY", "HEAVE", "ROLL", "PITCH", "YAW")})


@dataclass(frozen=True)
class Cfg:
    # ---- mission geometry / speed ------------------------------------------
    depth: float = 0.5            # m, positive down. Dive depth AND depth held for the rest of the run
    surge_speed: float = 50.0     # normalised thrust %, -100..100 (sign = direction)
    surge_time: float = 5.0       # s, outbound leg duration
    return_scale: float = 1.0     # return leg duration = surge_time * return_scale (1.0 = mirror the outbound leg)
    turn_deg: float = 180.0       # magnitude of the turn
    turn_direction: str = "cw"    # "cw" | "ccw"   (cw = increasing compass yaw, NED)
    turn_rate_dps: float = 30.0   # deg/s yaw-setpoint slew (smooth turn; avoids shortest-path flip at exactly 180)
    hold_time: float = 0.0        # s to hold depth+heading at the end. 0 = hold until Ctrl-C
    start_delay: float = 5.0      # s countdown after sensors are alive, before moving

    # ---- phase-completion tolerances ---------------------------------------
    depth_tol: float = 0.05       # m
    yaw_tol: float = 3.0          # deg
    settle_s: float = 2.0         # s the DoF must stay inside tolerance to count as "reached"

    # ---- safety -------------------------------------------------------------
    dive_timeout: float = 30.0    # s, abort if depth not reached
    turn_margin: float = 15.0     # s, extra time allowed on top of the ideal turn time
    init_timeout: float = 20.0    # s, abort if no sensor data arrives
    max_depth: float = 3.0        # m, abort if exceeded
    sensor_timeout: float = 1.0   # s, abort if /pecka_tvmc/sensor_data goes silent

    # ---- runtime ------------------------------------------------------------
    rate_hz: float = 10.0         # control tick. Must be > 1/setpoint_timeout_sec (controller default 2 s)
    log_period: float = 1.0       # s between status lines

    # ---- derived (never set these by hand) ----------------------------------
    @property
    def turn_sign(self) -> int:
        return 1 if self.turn_direction.lower() == "cw" else -1

    @property
    def signed_turn(self) -> float:
        return self.turn_sign * self.turn_deg

    @property
    def turn_time(self) -> float:
        return abs(self.turn_deg) / self.turn_rate_dps if self.turn_rate_dps > 0 else 0.0

    @property
    def return_time(self) -> float:
        return self.surge_time * self.return_scale

    def tol(self, dof: DoF) -> float:
        return {DoF.HEAVE: self.depth_tol, DoF.YAW: self.yaw_tol}[dof]

    def validate(self) -> None:
        if self.turn_direction.lower() not in ("cw", "ccw"):
            raise ValueError("turn_direction must be 'cw' or 'ccw'")
        if self.rate_hz < 1.0:
            raise ValueError("rate_hz must be >= 1 (setpoint watchdog)")
        if not -100.0 <= self.surge_speed <= 100.0:
            raise ValueError("surge_speed must be within -100..100")
        if self.depth <= 0 or self.depth > self.max_depth:
            raise ValueError("need 0 < depth <= max_depth")


@dataclass(frozen=True)
class PID:
    kp: float
    ki: float
    kd: float
    ko: float = 0.0               # steady feed-forward (buoyancy trim for heave)
    acceptable_error: float = 0.0  # deadband (m for heave, deg for angles)
    output_min: float = -100.0
    output_max: float = 100.0
    integral_min: float = -20.0
    integral_max: float = 20.0


# Defaults mirror pecka_tvmc/config/pid_params.yaml. Convention: out = kp*(target-current) - kd*d(current)/dt
PID_DEFAULTS = {
    DoF.HEAVE: PID(kp=5.0, ki=0.5,  kd=0.2,  ko=5.0, acceptable_error=0.02, output_min=-80, output_max=80),
    DoF.YAW:   PID(kp=3.0, ki=0.1,  kd=0.15, acceptable_error=0.5, output_min=-80, output_max=80),
    DoF.PITCH: PID(kp=1.5, ki=0.05, kd=0.1,  acceptable_error=1.0, output_min=-60, output_max=60, integral_min=-15, integral_max=15),
    DoF.ROLL:  PID(kp=1.5, ki=0.05, kd=0.1,  acceptable_error=1.0, output_min=-60, output_max=60, integral_min=-15, integral_max=15),
}
LEVEL_TARGET = {DoF.PITCH: 0.0, DoF.ROLL: 0.0}   # attitude targets held all mission


# =============================================================================
#  2. MISSION AS DATA  -  one Phase per state. The machine is generated from this.
# =============================================================================

@dataclass(frozen=True)
class Phase:
    name: str
    desc: str
    depth: Optional[float] = None   # heave target (m). None = hold the depth captured at start
    yaw_from: float = 0.0           # heading offset (deg, + = cw) relative to start heading, at phase start
    yaw_to: float = 0.0             # heading offset at phase end
    yaw_rate: float = 0.0           # deg/s setpoint slew from yaw_from -> yaw_to (0 = step)
    surge: float = 0.0              # open-loop surge thrust %
    duration: float = 0.0           # s minimum time in phase
    reach: tuple = ()               # DoFs that must settle inside tolerance before the phase may end
    timeout: float = 0.0            # s, abort if phase not finished (0 = none)
    forever: bool = False           # never finishes on its own


def build_phases(c: Cfg) -> tuple:
    t = c.signed_turn
    return (
        Phase("INIT", f"sensors live, countdown {c.start_delay:.0f}s", duration=c.start_delay),
        Phase("DIVE", f"descend to {c.depth:.2f} m", depth=c.depth,
              reach=(DoF.HEAVE,), timeout=c.dive_timeout),
        Phase("SURGE_OUT", f"swim straight @ {c.surge_speed:+.0f}%", depth=c.depth,
              surge=c.surge_speed, duration=c.surge_time),
        Phase("TURN", f"yaw {c.turn_direction.upper()} {c.turn_deg:.0f} deg @ {c.turn_rate_dps:.0f} deg/s", depth=c.depth,
              yaw_to=t, yaw_rate=c.turn_rate_dps, duration=c.turn_time,
              reach=(DoF.YAW,), timeout=c.turn_time + c.turn_margin + c.settle_s),
        Phase("SURGE_BACK", f"swim back @ {c.surge_speed:+.0f}%", depth=c.depth, yaw_from=t, yaw_to=t,
              surge=c.surge_speed, duration=c.return_time),
        Phase("HOLD", "hold depth + heading", depth=c.depth, yaw_from=t, yaw_to=t,
              duration=c.hold_time, forever=c.hold_time <= 0),
    )


TERMINAL = ("DONE", "ABORTED")


def build_machine_class(phases: tuple):
    """Generate the StateMachine class from the phase table (no hand-written states)."""
    names = [p.name for p in phases] + list(TERMINAL)
    states = {n: State(n, value=n, initial=(i == 0), final=(n in TERMINAL)) for i, n in enumerate(names)}
    chain = [states[n] for n in names if n != "ABORTED"]                    # INIT ... DONE
    ns = {n.lower(): s for n, s in states.items()}
    ns["advance"] = reduce(or_, (a.to(b) for a, b in zip(chain, chain[1:])))
    ns["abort"] = reduce(or_, (s.to(states["ABORTED"]) for s in chain[:-1]))
    return types.new_class("MissionMachine", (StateMachine,), exec_body=lambda body: body.update(ns))


# =============================================================================
#  3. MISSION ENGINE  (ROS-free: talks to the vehicle only through `io`)
# =============================================================================

def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Telemetry:
    __slots__ = ("depth", "yaw", "pitch", "roll", "stamp")

    def __init__(self):
        self.depth = self.yaw = self.pitch = self.roll = 0.0
        self.stamp = None


class Mission:
    def __init__(self, cfg: Cfg, pids: dict, io):
        cfg.validate()
        self.c, self.pids, self.io = cfg, pids, io
        self.phases = build_phases(cfg)
        self.by_name = {p.name: p for p in self.phases}
        self.index = {p.name: i + 1 for i, p in enumerate(self.phases)}
        self.sm = build_machine_class(self.phases)()
        self.tel = Telemetry()
        self.heading0 = self.depth0 = None
        now = io.now()
        self.t_mission = self.t_state = self._last_log = now
        self.settled_since = None
        self.yaw_cmd = 0.0
        self._log_plan()
        self._enter(self.state)         # banner for INIT

    # -- state helpers ------------------------------------------------------
    @property
    def state(self) -> str:
        return self.sm.current_state_value

    @property
    def finished(self) -> bool:
        return self.state in TERMINAL

    def _planned(self, p: Phase) -> str:
        if p.forever:
            return "until Ctrl-C"
        parts = []
        if p.duration > 0:
            parts.append(f"{p.duration:.1f}s")
        if p.reach:
            parts.append("settle " + "+".join(d.name for d in p.reach) +
                         f" (+-{'/'.join(str(self.c.tol(d)) for d in p.reach)}, {self.c.settle_s:.1f}s)")
        if p.timeout > 0:
            parts.append(f"max {p.timeout:.0f}s")
        return ", ".join(parts) or "instant"

    def _log_plan(self):
        n = len(self.phases)
        known = sum(p.duration + (self.c.settle_s if p.reach else 0.0) for p in self.phases if not p.forever)
        lines = [f"MISSION PLAN ({n} phases, >= {known:.0f}s excluding dive time)"]
        lines += [f"  {i:>2}. {p.name:<10} {p.desc:<38} {self._planned(p)}" for i, p in enumerate(self.phases, 1)]
        self.io.log("\n".join(lines))

    # -- transitions --------------------------------------------------------
    def _enter(self, name: str):
        now = self.io.now()
        self.t_state, self.settled_since, self._last_log = now, None, now - self.c.log_period
        if name == "DONE":
            self.io.log(f"=== MISSION COMPLETE in {now - self.t_mission:.1f}s - releasing thrusters ===")
            self.io.safe_stop()
        elif name == "ABORTED":
            self.io.safe_stop()
        else:
            p = self.by_name[name]
            self.io.log(f">>> [{self.index[name]}/{len(self.phases)}] {name}: {p.desc} | planned: {self._planned(p)}")

    def _advance(self):
        prev, spent = self.state, self.io.now() - self.t_state
        self.io.log(f"<<< {prev} finished after {spent:.2f}s")
        self.sm.advance()
        self._enter(self.state)

    def abort(self, reason: str):
        if self.finished:
            return
        self.io.warn(f"!!! ABORT in {self.state} after {self.io.now() - self.t_state:.1f}s: {reason}")
        self.sm.abort()
        self._enter("ABORTED")

    # -- setup on first valid sensor frame -----------------------------------
    def _configure(self):
        t = self.tel
        self.heading0, self.depth0 = t.yaw, t.depth
        init_tgt = {DoF.HEAVE: self.depth0, DoF.YAW: self.heading0 % 360.0, **LEVEL_TARGET}
        for dof, pid in self.pids.items():
            self.io.configure_dof(dof, pid, init_tgt[dof])
        self.io.set_thrust(DoF.SWAY, 0.0)
        self.io.set_thrust(DoF.SURGE, 0.0)
        self.t_state = self.io.now()   # INIT countdown starts now
        self.io.log(f"Sensors live: depth {self.depth0:.2f} m, start heading {self.heading0:.1f} deg "
                    f"(all later headings are relative to this)")

    # -- 1 tick --------------------------------------------------------------
    def tick(self):
        if self.finished:
            return
        c, tel, now = self.c, self.tel, self.io.now()
        fresh = tel.stamp is not None and now - tel.stamp <= c.sensor_timeout

        if self.heading0 is None:                       # waiting for first sensor frame
            if fresh:
                self._configure()
            elif now - self.t_state > c.init_timeout:
                self.abort(f"no sensor data within {c.init_timeout:.0f}s (is pecka_tvmc running?)")
            elif now - self._last_log >= c.log_period:
                self._last_log = now
                self.io.log("INIT: waiting for /pecka_tvmc/sensor_data ...")
            return
        if not fresh:
            return self.abort(f"sensor data stale > {c.sensor_timeout:.1f}s")
        if tel.depth > c.max_depth:
            return self.abort(f"depth {tel.depth:.2f} m exceeds max_depth {c.max_depth:.2f} m")

        p, e = self.by_name[self.state], now - self.t_state
        if p.timeout > 0 and e > p.timeout:
            return self.abort(f"{p.name} timeout after {p.timeout:.0f}s")

        # ---- setpoints (all derived from the phase) ----
        d_tgt = self.depth0 if p.depth is None else p.depth
        off = p.yaw_to
        if p.yaw_rate > 0:
            delta = p.yaw_to - p.yaw_from
            off = p.yaw_from + math.copysign(min(abs(delta), p.yaw_rate * e), delta)
        self.yaw_cmd = (self.heading0 + off) % 360.0
        yaw_final = (self.heading0 + p.yaw_to) % 360.0
        self.io.set_target(DoF.HEAVE, d_tgt)
        self.io.set_target(DoF.YAW, self.yaw_cmd)
        self.io.set_thrust(DoF.SURGE, p.surge)           # also the setpoint-watchdog heartbeat

        # ---- completion ----
        err = {DoF.HEAVE: tel.depth - d_tgt, DoF.YAW: wrap180(tel.yaw - yaw_final)}
        in_band = all(abs(err[d]) <= c.tol(d) for d in p.reach)
        if in_band and p.reach:
            self.settled_since = self.settled_since or now
        else:
            self.settled_since = None
        settled = (not p.reach) or (self.settled_since is not None and now - self.settled_since >= c.settle_s)

        if now - self._last_log >= c.log_period:
            self._last_log = now
            self._log_status(p, e, now, d_tgt, wrap180(tel.yaw - self.yaw_cmd))

        if not p.forever and e >= p.duration and settled:
            self._advance()

    def _log_status(self, p: Phase, e: float, now: float, d_tgt: float, yaw_err: float):
        t = self.tel
        if p.forever:
            span = f"{e:5.1f}s / inf"
        elif p.duration > 0:
            span = f"{e:5.1f}s / {p.duration:.1f}s (ETA {max(0.0, p.duration - e):.1f}s)"
        else:
            span = f"{e:5.1f}s (max {p.timeout:.0f}s)"
        band = ""
        if p.reach:
            held = 0.0 if self.settled_since is None else now - self.settled_since
            band = f" | in-band {held:.1f}/{self.c.settle_s:.1f}s"
        self.io.log(
            f"[{self.index[p.name]}/{len(self.phases)} {p.name}] {span} | "
            f"depth {t.depth:+.2f}->{d_tgt:.2f} m | yaw {t.yaw:6.1f}->{self.yaw_cmd:6.1f} deg (err {yaw_err:+.1f}) | "
            f"pitch {t.pitch:+.1f} roll {t.roll:+.1f} | surge {p.surge:+.0f}%{band} | T+{now - self.t_mission:.0f}s")


# =============================================================================
#  4. ROS 2 ADAPTER  (the only code that touches topics / parameters)
# =============================================================================

CONST_FIELDS = ("kp", "ki", "kd", "ko", "acceptable_error")
LIMIT_FIELDS = ("output_min", "output_max", "integral_min", "integral_max")
assert set(CONST_FIELDS + LIMIT_FIELDS) == {f.name for f in fields(PID)}, "PID fields drifted from PidConstants/PidLimits"


class MissionNode(Node):
    def __init__(self):
        super().__init__("qualification_mission")
        cfg = Cfg(**{f.name: self._param(f.name, f.default) for f in fields(Cfg)})
        pids = {d: PID(**{f.name: self._param(f"pid.{d.name.lower()}.{f.name}", getattr(base, f.name))
                          for f in fields(PID)}) for d, base in PID_DEFAULTS.items()}

        sensor_qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                                reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        cmd_qos = QoSProfile(depth=50, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        pub = lambda typ, topic: self.create_publisher(typ, f"pecka_tvmc/control/{topic}", cmd_qos)
        self._p_thrust, self._p_mode, self._p_k = pub(Thrust, "thrust"), pub(ControlMode, "control_mode"), pub(PidConstants, "pid_constants")
        self._p_lim, self._p_tgt, self._p_cmd = pub(PidLimits, "pid_limits"), pub(TargetPoint, "target_point"), pub(Command, "command")

        # pre-allocated messages: no per-tick allocation
        self._thrust_msg = {d: Thrust(dof=int(d), thrust=0.0) for d in (DoF.SURGE, DoF.SWAY)}
        self._tgt_msg = {d: TargetPoint(dof=int(d), target=0.0) for d in PID_DEFAULTS}
        self._tgt_last = {}
        self._stopped = False

        self.mission = Mission(cfg, pids, self)
        self.create_subscription(SensorData, "/pecka_tvmc/sensor_data", self._on_sensor, sensor_qos)
        self.create_timer(1.0 / cfg.rate_hz, self.mission.tick)

    # -- parameters: every Cfg / PID field becomes a ROS parameter -------------
    def _param(self, name, default):
        self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True))
        return type(default)(self.get_parameter(name).value)

    # -- subscriber ------------------------------------------------------------
    def _on_sensor(self, m: SensorData):
        t = self.mission.tel
        t.depth, t.yaw, t.pitch, t.roll, t.stamp = m.depth, m.yaw, m.pitch, m.roll, self.now()

    # -- io port used by Mission -------------------------------------------------
    @staticmethod
    def now() -> float:
        return time.monotonic()

    def log(self, msg: str):
        self.get_logger().info(msg)

    def warn(self, msg: str):
        self.get_logger().warn(msg)

    def configure_dof(self, dof: DoF, pid: PID, target: float):
        self._p_k.publish(PidConstants(dof=int(dof), **{k: float(getattr(pid, k)) for k in CONST_FIELDS}))
        self._p_lim.publish(PidLimits(dof=int(dof), **{k: float(getattr(pid, k)) for k in LIMIT_FIELDS}))
        self.set_target(dof, target)
        self._p_mode.publish(ControlMode(dof=int(dof), mode=ControlMode.CLOSED_LOOP))

    def set_target(self, dof: DoF, value: float):
        if self._tgt_last.get(dof) == value:          # unchanged -> skip (heartbeat is the surge thrust)
            return
        self._tgt_last[dof] = value
        msg = self._tgt_msg[dof]
        msg.target = float(value)
        self._p_tgt.publish(msg)

    def set_thrust(self, dof: DoF, value: float):
        msg = self._thrust_msg[dof]
        msg.thrust = float(value)
        self._p_thrust.publish(msg)

    def safe_stop(self):
        """Open-loop every DoF, zero thrust, reset. Idempotent."""
        if self._stopped:
            return
        self._stopped = True
        for d in DoF:
            self._p_mode.publish(ControlMode(dof=int(d), mode=ControlMode.OPEN_LOOP))
        for d in DoF:
            self._p_thrust.publish(Thrust(dof=int(d), thrust=0.0))
        self._p_cmd.publish(Command(command=Command.RESET_THRUSTERS))
        self.get_logger().info("Thrusters released (all DoF open-loop, zero thrust).")


def main(args=None):
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)   # we stop thrusters ourselves on Ctrl-C
    except ImportError:
        rclpy.init(args=args)
    node = MissionNode()
    try:
        while rclpy.ok() and not node.mission.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.get_logger().warn("Ctrl-C - stopping")
    finally:
        node.safe_stop()
        for _ in range(5):                      # let the final zero-thrust messages flush
            rclpy.spin_once(node, timeout_sec=0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
