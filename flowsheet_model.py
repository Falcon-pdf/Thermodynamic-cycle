"""Steady-state flowsheet solver for thermodynamic cycles. No GUI code here.

    from flowsheet_model import example
    fs = example("Basic ORC")
    sol = fs.solve()
    print(sol.kpi)

Units: degC, bar, kg/s, kW, kJ/kg, kJ/kg-K. Needs: pip install CoolProp numpy

To add a component: add an entry to TYPES and a branch in Flowsheet._unit.
"""
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from CoolProp.CoolProp import PropsSI

K = 273.15
FLUIDS = ["R245fa", "R1233zd(E)", "R134a", "R1234yf", "R1234ze(E)", "IsoButane", "n-Pentane", "Isopentane",
          "Cyclopentane", "Toluene", "Propane", "Ammonia", "CO2", "Water", "Air", "Nitrogen"]
SOURCE = ["Saturated liquid at temperature", "Saturated vapour at temperature", "Temperature and pressure"]
PRESS = ["Pressure, bar", "Saturation temperature, °C", "Pressure ratio", "Match loop start"]
HEAT = ["Outlet temperature, °C", "Outlet vapour fraction, 0 to 1", "Outlet superheat, K", "Outlet subcooling, K", "Heat added, kW"]
HX = ["Minimum approach, K", "Effectiveness, %", "Cold outlet superheat, K", "Cold outlet temperature, °C",
      "Hot outlet vapour fraction, 0 to 1"]


def _src(fluid, state, t, p, m):
    return [("fluid", "Fluid", fluid, FLUIDS), ("state", "State", state, SOURCE), ("t", "Temperature, °C", t, None),
            ("p", "Pressure, bar", p, None), ("m", "Flow, kg/s", m, None)]


def _rot(mode, value, eta):
    return [("mode", "Outlet set by", mode, PRESS), ("value", "Value", value, None),
            ("eta", "Isentropic efficiency, %", eta, None)]


# type: label, inlets, outlets, parameters (key, label, default, choices or None for a number)
TYPES = {
    "feed": ("Feed", 0, 1, _src("Water", SOURCE[2], 20., 5., 10.)),
    "product": ("Product", 1, 0, []),
    "loop": ("Loop start", 1, 1, _src("R245fa", SOURCE[0], 35., 2., 10.)),
    "pump": ("Pump", 1, 1, _rot(PRESS[1], 80., 70.)),
    "compressor": ("Compressor", 1, 1, _rot(PRESS[2], 4., 80.)),
    "turbine": ("Turbine", 1, 1, _rot(PRESS[3], 2., 80.)),
    "valve": ("Valve", 1, 1, [("mode", "Outlet set by", PRESS[3], PRESS), ("value", "Value", 2., None)]),
    "heater": ("Heater", 1, 1, [("mode", "Set by", HEAT[2], HEAT), ("value", "Value", 5., None), ("dp", "Pressure drop, bar", 0., None)]),
    "cooler": ("Cooler", 1, 1, [("mode", "Set by", HEAT[1], HEAT), ("value", "Value", 0., None), ("dp", "Pressure drop, bar", 0., None)]),
    "hx": ("Heat exchanger", 2, 2, [("mode", "Set by", HX[0], HX), ("value", "Value", 5., None),
                                    ("dph", "Hot side pressure drop, bar", 0., None), ("dpc", "Cold side pressure drop, bar", 0., None)]),
    "mixer": ("Mixer", 2, 1, []),
    "splitter": ("Splitter", 1, 2, [("frac", "Flow to first outlet, %", 50., None)]),
    "separator": ("Separator", 1, 2, []),
}


class FlowError(Exception):
    """A problem the user can fix, shown against the component."""


@lru_cache(maxsize=60000)
def prop(out, k1, v1, k2, v2, f):
    try:
        r = PropsSI(out, k1, v1, k2, v2, f)
    except ValueError as e:
        raise FlowError(f"{f} has no valid state at these conditions") from e
    if not math.isfinite(r):
        raise FlowError(f"{f} has no valid state at these conditions")
    return r


@lru_cache(maxsize=200)
def crit(f):
    try:
        return PropsSI("Tcrit", f) - K, PropsSI("pcrit", f) / 1e5
    except ValueError as e:
        raise FlowError(f"Unknown fluid: {f}") from e


def psat(f, t, q=0):
    if t >= crit(f)[0]:
        raise FlowError(f"{t:.1f} °C is above the critical temperature of {f} ({crit(f)[0]:.1f} °C)")
    return prop("P", "T", t + K, "Q", q, f) / 1e5


def hsat(f, p, q):
    if p >= crit(f)[1]:
        raise FlowError(f"{p:.1f} bar is above the critical pressure of {f} ({crit(f)[1]:.1f} bar), so it can't boil or condense")
    return prop("H", "P", p * 1e5, "Q", q, f) / 1e3


def h_ps(f, p, s): return prop("H", "P", p * 1e5, "S", s * 1e3, f) / 1e3
def h_pt(f, p, t): return prop("H", "P", p * 1e5, "T", t + K, f) / 1e3
def t_ph(f, p, h): return prop("T", "P", p * 1e5, "H", h * 1e3, f) - K
def s_ph(f, p, h): return prop("S", "P", p * 1e5, "H", h * 1e3, f) / 1e3


@dataclass(frozen=True)
class Stream:
    fluid: str
    m: float
    p: float
    h: float

    @property
    def t(self): return t_ph(self.fluid, self.p, self.h)
    @property
    def s(self): return s_ph(self.fluid, self.p, self.h)

    @property
    def x(self):
        """Vapour fraction, or None outside the two-phase region (saturated states included)."""
        try:
            a, b = hsat(self.fluid, self.p, 0), hsat(self.fluid, self.p, 1)
        except FlowError:
            return None
        q = (self.h - a) / (b - a)
        return min(1., max(0., q)) if -1e-5 <= q <= 1 + 1e-5 else None

    @property
    def phase(self):
        x = self.x
        if x is not None:
            return "Saturated liquid" if x < 1e-4 else "Saturated vapour" if x > .9999 else f"{x:.0%} vapour"
        tc, pc = crit(self.fluid)
        if self.p >= pc:
            return "Supercritical" if self.t >= tc else "Liquid"
        try:
            return "Liquid" if self.h < hsat(self.fluid, self.p, 0) else "Vapour"
        except FlowError:
            return "Vapour"


@dataclass
class UnitResult:
    status: str = "ok"          # ok, warn, error
    message: str = ""
    power: float = 0.0          # kW, positive = produced
    duty: float = 0.0           # kW, positive = into the stream (exchangers: hot to cold)
    pinch: float = None         # K, exchangers
    paths: list = field(default_factory=list)   # (inlet, outlet, kind)


@dataclass
class Solution:
    streams: dict               # link index -> Stream
    outlets: dict               # (unit id, outlet port) -> Stream
    units: dict                 # unit id -> UnitResult
    kpi: dict
    ok: bool


class Flowsheet:
    def __init__(self):
        self.units, self.links, self._n = {}, [], 0

    # ---- editing
    def add(self, kind, x=0, y=0, flip=False, name=None, **params):
        self._n += 1
        uid = self._n
        label, *_, spec = TYPES[kind]
        names = {u["name"] for u in self.units.values()}
        if not name:
            name, n = label, 2
            while name in names:
                name, n = f"{label} {n}", n + 1
        p = {k: d for k, _, d, _ in spec}
        p.update(params)
        self.units[uid] = dict(type=kind, name=name, x=x, y=y, flip=flip, params=p)
        return uid

    def connect(self, a, b, out=0, inp=0):
        """Connect outlet `out` of unit a to inlet `inp` of unit b, replacing what was there."""
        self.links = [l for l in self.links if l[:2] != [a, out] and l[2:] != [b, inp]]
        self.links.append([a, out, b, inp])

    def remove(self, uid):
        self.units.pop(uid, None)
        self.links = [l for l in self.links if uid not in (l[0], l[2])]

    def to_json(self):
        return json.dumps(dict(format="orc-flowsheet", units={str(k): v for k, v in self.units.items()}, links=self.links), indent=1)

    @classmethod
    def from_json(cls, text):
        """Read a saved flowsheet. Raises ValueError if the file isn't one."""
        try:
            d, fs = json.loads(text), cls()
            if d["format"] != "orc-flowsheet":
                raise ValueError
            for k, u in d["units"].items():
                spec = TYPES[u["type"]][3]
                p = {}
                for key, _, default, choices in spec:
                    v = u["params"].get(key, default)
                    p[key] = float(v) if choices is None else str(v)
                fs.units[int(k)] = dict(type=u["type"], name=str(u["name"]), x=float(u["x"]), y=float(u["y"]), flip=bool(u["flip"]), params=p)
            for a, i, b, j in d["links"]:
                if not (0 <= i < TYPES[fs.units[a]["type"]][2] and 0 <= j < TYPES[fs.units[b]["type"]][1]):
                    raise ValueError
                fs.connect(a, b, i, j)
            fs._n = max(fs.units, default=0)
            return fs
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            raise ValueError("This file isn't a valid flowsheet") from e

    # ---- solving
    def _networks(self):
        """Group unit sides joined by piping. Returns {(unit, side): group}; exchangers have sides 0 hot, 1 cold."""
        parent = {}
        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                a = parent[a]
            return a
        side = lambda u, port: (u, port if self.units[u]["type"] == "hx" else 0)
        for u, d in self.units.items():
            for q in range(2 if d["type"] == "hx" else 1):
                find((u, q))
        for a, i, b, j in self.links:
            parent[find(side(a, i))] = find(side(b, j))
        return {k: find(k) for k in list(parent)}

    def solve(self, max_pass=100):
        """Pass through the flowsheet until every stream stops changing."""
        nets = self._networks()
        loops = {}
        for u, d in self.units.items():
            if d["type"] == "loop":
                loops.setdefault(nets[(u, 0)], u)
        into = {(b, j): (a, i) for a, i, b, j in self.links}
        outs, res, settled = {}, {}, False
        for _ in range(max_pass):
            old = dict(outs)
            for u, d in self.units.items():
                ins = [outs.get(into.get((u, j))) for j in range(TYPES[d["type"]][1])]
                start = self.units.get(loops.get(nets[(u, 0)]))
                r = UnitResult()
                try:
                    new = self._unit(d, ins, r, start)
                    for s in new:
                        if s:
                            s.t, s.s        # reject states outside the fluid's valid range here
                except FlowError as e:
                    new, r = [None] * TYPES[d["type"]][2], UnitResult("error", str(e))
                res[u] = r
                for i, s in enumerate(new):
                    if s:
                        outs[(u, i)] = s
                    else:
                        outs.pop((u, i), None)
            if outs.keys() == old.keys() and all(
                    s.fluid == old[k].fluid and abs(s.h - old[k].h) < 1e-6 * max(1, abs(s.h)) and abs(s.m - old[k].m) < 1e-8 * max(1, s.m)
                    and abs(s.p - old[k].p) < 1e-8 * s.p for k, s in outs.items()):
                settled = True
                break
        # explain units that never received a stream
        for u, d in self.units.items():
            n_in = TYPES[d["type"]][1]
            open_ports = [j for j in range(n_in) if (u, j) not in into]
            missing = [j for j in range(n_in) if j not in open_ports and into[(u, j)] not in outs]
            if res[u].status == "error":
                continue
            if open_ports:
                names = {"hx": ["hot inlet", "cold inlet"], "mixer": ["first inlet", "second inlet"]}.get(d["type"], ["inlet"])
                res[u] = UnitResult("error", "Connect the " + " and ".join(names[j] for j in open_ports))
            elif missing:
                res[u] = UnitResult("error", "Waiting for a stream. Fix the component before it, or add a Feed or Loop start")
        if not settled:
            for r in res.values():
                if r.status == "ok":
                    r.status, r.message = "warn", "The flowsheet didn't converge"
        ok = settled and bool(res) and all(r.status != "error" for r in res.values())
        streams = {n: outs[(a, i)] for n, (a, i, _, _) in enumerate(self.links) if (a, i) in outs}
        return Solution(streams, outs, res, self._kpi(res, nets, loops) if ok else {}, ok)

    @staticmethod
    def _source(p):
        f = p["fluid"]
        crit(f)
        if p["m"] <= 0:
            raise FlowError("Flow must be above 0")
        if p["state"] == SOURCE[2]:
            if p["p"] <= 0:
                raise FlowError("Pressure must be above 0")
            return Stream(f, p["m"], p["p"], h_pt(f, p["p"], p["t"]))
        q = SOURCE.index(p["state"])
        ps = psat(f, p["t"], q)
        return Stream(f, p["m"], ps, hsat(f, ps, q))

    def _p_out(self, p, s, start):
        mode, v = p["mode"], p["value"]
        if mode == PRESS[0]:
            r = v
        elif mode == PRESS[1]:
            r = psat(s.fluid, v)
        elif mode == PRESS[2]:
            r = s.p * v
        else:
            if not start:
                raise FlowError("There is no Loop start on this loop to match")
            r = self._source(start["params"]).p
        if r <= 0:
            raise FlowError("Outlet pressure must be above 0")
        return r

    def _unit(self, d, ins, r, start):
        """Outlet streams of one unit. Fills in the UnitResult r."""
        kind, p = d["type"], d["params"]
        n_out = TYPES[kind][2]
        def warn(msg):
            if r.status == "ok":
                r.status, r.message = "warn", msg

        if kind == "feed":
            return [self._source(p)]
        if kind == "loop":
            out, back = self._source(p), ins[0]
            if back:
                if back.fluid != out.fluid:
                    raise FlowError(f"{back.fluid} returns to a loop that starts with {out.fluid}")
                if abs(back.h - out.h) > .05 or abs(back.p / out.p - 1) > 1e-3 or abs(back.m / out.m - 1) > 1e-3:
                    # keep the outlet, so the rest of the flowsheet still solves and shows why
                    r.status, r.message = "error", (
                        f"Loop doesn't close. It starts at {out.t:.1f} °C, {out.p:.2f} bar, {out.m:.2f} kg/s, {out.phase.lower()}, "
                        f"but returns at {back.t:.1f} °C, {back.p:.2f} bar, {back.m:.2f} kg/s, {back.phase.lower()}")
            return [out]
        if kind == "hx":
            return self._hx(p, *ins, r, warn)
        if kind == "mixer":
            a, b = ins
            if not (a and b):
                return [a or b]
            if a.fluid != b.fluid:
                raise FlowError(f"Can't mix {a.fluid} with {b.fluid}")
            m = a.m + b.m
            out = Stream(a.fluid, m, min(a.p, b.p), (a.m * a.h + b.m * b.h) / m)
            if abs(a.p / b.p - 1) > .01:
                warn(f"Inlet pressures differ ({a.p:.2f} and {b.p:.2f} bar). The outlet uses the lower one")
            r.paths = [(a, out, "line"), (b, out, "line")]
            return [out]

        s = ins[0]
        if not s:
            return [None] * n_out
        f = s.fluid
        if kind == "product":
            return []
        if kind in ("pump", "compressor", "turbine"):
            if not 0 < p["eta"] <= 100:
                raise FlowError("Efficiency must be above 0 and at most 100%")
            p2, eta = self._p_out(p, s, start), p["eta"] / 100
            if kind == "turbine" and p2 > s.p * (1 + 1e-9):
                raise FlowError(f"Outlet pressure ({p2:.2f} bar) is above the inlet ({s.p:.2f} bar)")
            if kind != "turbine" and p2 < s.p * (1 - 1e-9):
                raise FlowError(f"Outlet pressure ({p2:.2f} bar) is below the inlet ({s.p:.2f} bar)")
            dhs = h_ps(f, p2, s.s) - s.h
            out = Stream(f, s.m, p2, s.h + (dhs * eta if kind == "turbine" else dhs / eta))
            r.power, r.paths = s.m * (s.h - out.h), [(s, out, "line")]
            x = s.x
            if kind == "pump" and (s.phase == "Vapour" or (x is not None and x > 1e-3)):
                warn("The inlet contains vapour. Pumps need liquid")
            if kind == "compressor" and (s.phase == "Liquid" or (x is not None and x < .999)):
                warn("The inlet contains liquid. Compressors need vapour")
            if kind == "turbine":
                if s.phase in ("Liquid", "Saturated liquid"):
                    warn("The inlet is liquid")
                elif out.x is not None and out.x < .9:
                    warn(f"Wet exhaust: {out.x:.0%} vapour can erode blades")
            return [out]
        if kind == "valve":
            p2 = self._p_out(p, s, start)
            if p2 > s.p * (1 + 1e-9):
                raise FlowError(f"Outlet pressure ({p2:.2f} bar) is above the inlet ({s.p:.2f} bar)")
            out = Stream(f, s.m, p2, s.h)
            r.paths = [(s, out, "curve")]
            return [out]
        if kind in ("heater", "cooler"):
            p2, mode, v = s.p - p["dp"], p["mode"], p["value"]
            if p["dp"] < 0 or p2 <= 0:
                raise FlowError("Pressure drop must be 0 or more, and below the inlet pressure")
            if mode == HEAT[0]:
                h = h_pt(f, p2, v)
            elif mode == HEAT[4]:
                h = s.h + v / s.m
            else:
                h = self._sat_spec(f, p2, HEAT.index(mode), v)
            out = Stream(f, s.m, p2, h)
            r.duty, r.paths = s.m * (h - s.h), [(s, out, "curve")]
            if r.duty * (1 if kind == "heater" else -1) < -1e-6:
                warn(f"This {kind} is {'removing' if kind == 'heater' else 'adding'} heat. Check its setting")
            return [out]
        if kind == "splitter":
            if not 0 < p["frac"] < 100:
                raise FlowError("The split must be between 0 and 100%")
            a = p["frac"] / 100
            return [Stream(f, s.m * a, s.p, s.h), Stream(f, s.m * (1 - a), s.p, s.h)]
        if kind == "separator":
            x = s.x
            if x is None or not 1e-6 < x < 1 - 1e-6:
                raise FlowError(f"The inlet must be a liquid and vapour mix. It is {s.phase.lower()}")
            v, l = Stream(f, s.m * x, s.p, hsat(f, s.p, 1)), Stream(f, s.m * (1 - x), s.p, hsat(f, s.p, 0))
            r.paths = [(s, v, "curve"), (s, l, "curve")]
            return [v, l]
        raise FlowError(f"Unknown component {kind}")

    @staticmethod
    def _sat_spec(f, p, n, v):
        """Enthalpy for a vapour fraction (n=1), superheat (2) or subcooling (3) setting."""
        if n == 1:
            if not 0 <= v <= 1:
                raise FlowError("Vapour fraction must be between 0 and 1")
            return hsat(f, p, v)
        q = 1 if n == 2 else 0
        if v < 0:
            raise FlowError("Superheat or subcooling can't be negative")
        h = hsat(f, p, q)
        return h if v < .01 else h_pt(f, p, prop("T", "P", p * 1e5, "Q", q, f) - K + (v if q else -v))

    def _hx(self, p, hot, cold, r, warn):
        """Counterflow exchanger. The pinch is searched along the whole length, including phase changes."""
        if p["dph"] < 0 or p["dpc"] < 0:
            raise FlowError("Pressure drops can't be negative")
        if not (hot and cold):          # first pass around a loop: let the known side through
            return [hot, cold]
        ph, pc, mode, v = hot.p - p["dph"], cold.p - p["dpc"], HX.index(p["mode"]), p["value"]
        if ph <= 0 or pc <= 0:
            raise FlowError("Pressure drop is larger than the inlet pressure")
        th, tc = hot.t, cold.t
        if th <= tc + .01:
            warn(f"No heat flows: the hot inlet ({th:.1f} °C) isn't hotter than the cold inlet ({tc:.1f} °C)")
            return [Stream(hot.fluid, hot.m, ph, hot.h), Stream(cold.fluid, cold.m, pc, cold.h)]

        def curve(s, p2, h_end):
            """Temperature along one side against heat transferred, with extra points at saturation."""
            hs = set(np.linspace(s.h, h_end, 60))
            for q in (0, 1):
                try:
                    hq = hsat(s.fluid, p2, q)
                    if min(s.h, h_end) < hq < max(s.h, h_end):
                        hs.add(hq)
                except FlowError:
                    pass
            hs = sorted(hs, key=lambda h: abs(h - s.h))
            return np.array([abs(h - s.h) * s.m for h in hs]), np.array([t_ph(s.fluid, p2, h) for h in hs])

        # At the limits each side reaches the other's inlet temperature. A pure fluid sitting exactly at
        # saturation there has no unique enthalpy, so step 0.001 K to the reachable side.
        def reach(f, pr, t, dt):
            try:
                return h_pt(f, pr, t)
            except FlowError:
                return h_pt(f, pr, t + dt)
        q_hot = hot.m * (hot.h - reach(hot.fluid, ph, tc, 1e-3))
        q_cold = cold.m * (reach(cold.fluid, pc, th, -1e-3) - cold.h)
        q_max = min(q_hot, q_cold)
        if q_max <= 0:
            warn("No heat flows between these streams")
            return [Stream(hot.fluid, hot.m, ph, hot.h), Stream(cold.fluid, cold.m, pc, cold.h)]
        qh, tth = curve(hot, ph, hot.h - q_hot / hot.m)
        qc, ttc = curve(cold, pc, cold.h + q_cold / cold.m)

        def pinch(q):                   # position measured from the cold inlet
            z = np.unique(np.concatenate([[0, q], qc[qc < q], q - qh[qh < q]]))
            return float(np.min(np.interp(q - z, qh, tth) - np.interp(z, qc, ttc)))

        def limit(dt):                  # largest duty that keeps the approach
            lo, hi = 0., q_max
            if pinch(hi) >= dt:
                return hi
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if pinch(mid) >= dt else (lo, mid)
            return lo

        if mode == 0:
            if v <= 0:
                raise FlowError("The approach must be above 0")
            q = limit(v)
            if q <= 0:
                warn(f"No heat flows: the inlets are only {th - tc:.1f} K apart")
        elif mode == 1:
            if not 0 <= v <= 100:
                raise FlowError("Effectiveness must be between 0 and 100%")
            q = limit(0.) * v / 100
        elif mode == 4:
            q = hot.m * (hot.h - self._sat_spec(hot.fluid, ph, 1, v))
        else:
            h = self._sat_spec(cold.fluid, pc, 2, v) if mode == 2 else h_pt(cold.fluid, pc, v)
            q = cold.m * (h - cold.h)
        if q < 0:
            raise FlowError("This setting would move heat from the cold side to the hot side")
        if q > q_max * (1 + 1e-9):
            raise FlowError(f"This setting needs {q:.0f} kW, but at most {q_max:.0f} kW can be exchanged")
        r.duty, r.pinch = q, pinch(q) if q > 0 else th - tc
        if r.pinch < 0:
            raise FlowError(f"Temperatures cross inside the exchanger by {-r.pinch:.1f} K. Reduce the duty or increase the other flow")
        if q > 0 and r.pinch < 1:
            warn(f"The closest approach is only {r.pinch:.1f} K, so the exchanger would be very large")
        a = Stream(hot.fluid, hot.m, ph, hot.h - q / hot.m)
        b = Stream(cold.fluid, cold.m, pc, cold.h + q / cold.m)
        r.paths = [(hot, a, "curve"), (cold, b, "curve")]
        return [a, b]

    def _kpi(self, res, nets, loops):
        """Totals. With a closed loop, heat counts only where it crosses into or out of a loop."""
        t = lambda *k: sum(res[u].power for u, d in self.units.items() if d["type"] in k)
        gen, use = t("turbine"), -t("pump", "compressor")
        q_in = q_out = 0.
        closed = set(loops)
        for u, d in self.units.items():
            q = res[u].duty
            if d["type"] in ("heater", "cooler") and (not closed or nets[(u, 0)] in closed):
                q_in, q_out = q_in + max(q, 0), q_out + max(-q, 0)
            elif d["type"] == "hx" and closed:
                a, b = nets[(u, 0)] in closed, nets[(u, 1)] in closed
                q_in += q if b and not a else 0
                q_out += q if a and not b else 0
        k = {"Net power, kW": gen - use, "Turbine power, kW": gen, "Pump and compressor power, kW": use,
             "Heat in, kW": q_in, "Heat out, kW": q_out}
        if gen > use and q_in > 0:
            k["Thermal efficiency, %"] = (gen - use) / q_in * 100
        elif use > gen and closed and q_in > 0:
            k["Cooling COP"], k["Heating COP"] = q_in / (use - gen), q_out / (use - gen)
        return k


def path_points(a, b, kind, n=40):
    """(s, T, h, p) points from stream a to b, for property diagrams."""
    if kind == "line":
        return [(q.s, q.t, q.h, q.p) for q in (a, b)]
    pts = []
    for k in range(n + 1):
        z = k / n
        h, p = a.h + (b.h - a.h) * z, a.p * (b.p / a.p) ** z
        pts.append((s_ph(a.fluid, p, h), t_ph(a.fluid, p, h), h, p))
    return pts


def dome(f, t_min, n=60):
    """(s, T, h, p) points along the saturation curve."""
    tc = crit(f)[0] - .3
    t0 = max(t_min, PropsSI("Ttriple", f) - K + .5)
    if t0 >= tc:
        return []
    ts = [t0 + (tc - t0) * math.sin(k / (n - 1) * math.pi / 2) for k in range(n)]
    g = lambda t, q: (prop("S", "T", t + K, "Q", q, f) / 1e3, t, prop("H", "T", t + K, "Q", q, f) / 1e3, prop("P", "T", t + K, "Q", q, f) / 1e5)
    return [g(t, 0) for t in ts] + [g(t, 1) for t in reversed(ts)]


# ---- ready-made flowsheets
def _basic():
    fs = Flowsheet()
    e, t = fs.add("heater", 250, 95, name="Evaporator"), fs.add("turbine", 520, 95)
    c = fs.add("cooler", 560, 310, True, name="Condenser")
    l, p = fs.add("loop", 385, 310, True, m=9.283), fs.add("pump", 210, 310, True)
    for a, b in ((l, p), (p, e), (e, t), (t, c), (c, l)):
        fs.connect(a, b)
    return fs


def _recuperated():
    fs = Flowsheet()
    l, p = fs.add("loop", 330, 375, True, fluid="n-Pentane", m=5.), fs.add("pump", 160, 375, True, value=110.)
    x = fs.add("hx", 330, 215, True, name="Recuperator", mode=HX[0], value=8.)
    e, t = fs.add("heater", 420, 85, name="Evaporator", value=10.), fs.add("turbine", 640, 85)
    c = fs.add("cooler", 520, 375, True, name="Condenser")
    fs.connect(l, p); fs.connect(p, x, 0, 1); fs.connect(x, e, 1, 0); fs.connect(e, t)
    fs.connect(t, x, 0, 0); fs.connect(x, c, 0, 0); fs.connect(c, l)
    return fs


def _water_orc():
    fs = Flowsheet()
    hw, hp = fs.add("feed", 500, 81, True, name="Hot water", t=120., m=10.), fs.add("product", 90, 81, True, name="Hot water out")
    e, t = fs.add("hx", 290, 95, True, name="Evaporator", mode=HX[2], value=5.), fs.add("turbine", 620, 170)
    c = fs.add("hx", 500, 304, True, name="Condenser", mode=HX[4], value=0.)
    l, p = fs.add("loop", 310, 290, True, m=9.28), fs.add("pump", 140, 290, True)
    cw, cp = fs.add("feed", 310, 385, name="Cooling water", t=20., p=3., m=45.1), fs.add("product", 700, 385, name="Cooling water out")
    fs.connect(hw, e, 0, 0); fs.connect(e, hp, 0, 0); fs.connect(p, e, 0, 1); fs.connect(e, t, 1, 0)
    fs.connect(t, c, 0, 0); fs.connect(c, l, 0, 0); fs.connect(l, p); fs.connect(cw, c, 0, 1); fs.connect(c, cp, 1, 0)
    return fs


def _heat_pump():
    fs = Flowsheet()
    l = fs.add("loop", 200, 310, fluid="R134a", state=SOURCE[1], t=0., m=1.)
    k = fs.add("compressor", 400, 310, mode=PRESS[1], value=50.)
    c, v = fs.add("cooler", 520, 95, True, name="Condenser"), fs.add("valve", 330, 95, True)
    e = fs.add("heater", 140, 180, name="Evaporator", mode=HEAT[1], value=1.)
    for a, b in ((l, k), (k, c), (c, v), (v, e), (e, l)):
        fs.connect(a, b)
    return fs


def _gas_turbine():
    fs = Flowsheet()
    a = fs.add("feed", 80, 200, name="Air inlet", fluid="Air", t=15., p=1.013, m=20.)
    k, h = fs.add("compressor", 230, 200, value=12., eta=85.), fs.add("heater", 390, 200, name="Combustor", mode=HEAT[0], value=1100., dp=.4)
    t, x = fs.add("turbine", 550, 200, mode=PRESS[0], value=1.03, eta=88.), fs.add("product", 700, 200, name="Exhaust")
    for i, j in ((a, k), (k, h), (h, t), (t, x)):
        fs.connect(i, j)
    return fs


EXAMPLES = {"Basic ORC": _basic, "ORC with hot and cooling water": _water_orc, "ORC with recuperator": _recuperated,
            "Heat pump or refrigerator": _heat_pump, "Gas turbine": _gas_turbine}


def example(name):
    return EXAMPLES[name]()


if __name__ == "__main__":
    for name in EXAMPLES:
        sol = example(name).solve()
        print(name, "|", ", ".join(f"{k}: {v:.2f}" for k, v in sol.kpi.items()) or [r.message for r in sol.units.values() if r.message])
