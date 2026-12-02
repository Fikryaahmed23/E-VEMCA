"""One SUMO run of the El-Tahrir network with incidents injected through TraCI (ground truth by construction).
Used by stage2_step1_watch_sumo.py (with --gui) and stage2_step2_simulate_all.py.

Event types:
  1 = accident : a running passenger vehicle is forced to stop for D seconds.
  2 = hazard   : one lane of an edge is slowed to 2 m/s for D seconds (road works / obstacle).

Outputs (in --out):
  fcd.parquet        time,id,x,y,speed,edge  (1 Hz, all vehicles)
  incidents.csv      inc_id,type,x,y,t_start,t_end,edge,lane,vehicle
  summary.csv        per-second running vehicles / mean speed / halting / teleports
"""
import argparse, os, random, subprocess, sys
import numpy as np, pandas as pd
import sumo                      # pip package eclipse-sumo
SUMO_HOME = sumo.SUMO_HOME
os.environ["SUMO_HOME"] = SUMO_HOME
import traci  # noqa: E402
import sumolib  # noqa: E402


def make_trips(net, out, seed, period, end, fringe):
    rt = os.path.join(SUMO_HOME, "tools", "randomTrips.py")
    rou = os.path.join(out, "routes.rou.xml")
    cmd = [sys.executable, rt, "-n", net, "-o", os.path.join(out, "trips.trips.xml"), "-r", rou,
           "-b", "0", "-e", str(end), "-p", str(period), "--seed", str(seed),
           "--fringe-factor", str(fringe), "--min-distance", "300", "--validate",
           "--vehicle-class", "passenger", "--trip-attributes", 'departLane="best" departSpeed="max"']
    subprocess.run(cmd, check=True, capture_output=True)
    return rou


def run(args):
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    net = sumolib.net.readNet(args.net)
    cand_edges = [e for e in net.getEdges() if e.allows("passenger") and e.getLength() > 60
                  and e.getFunction() == "" and e.getLaneNumber() >= args.min_lanes]
    cand_ids = {e.getID() for e in cand_edges}
    rou = make_trips(args.net, args.out, args.seed, args.period, args.end, args.fringe)
    sumo_bin = sumolib.checkBinary("sumo-gui" if args.gui else "sumo")
    gui = ["--start", "true", "--quit-on-end", "true", "--delay", str(args.delay)] if args.gui else []
    traci.start([sumo_bin] + gui + ["-n", args.net, "-r", rou, "--seed", str(args.seed), "--step-length", "1",
                 "--no-step-log", "true", "--time-to-teleport", str(args.ttt), "--max-depart-delay", str(args.mdd), "--ignore-route-errors", "true",
                 "--collision.action", "warn", "--no-warnings", "true", "--end", str(args.end)])
    # schedule incidents uniformly in [warmup, end - dur_max]
    n = args.incidents
    starts = sorted(rng.uniform(args.warmup, args.end - args.dur_max - 30) for _ in range(n))
    plan = [{"inc_id": i + 1, "type": 1 if rng.random() < args.p_accident else 2, "t_plan": s,
             "dur": rng.uniform(args.dur_min, args.dur_max)} for i, s in enumerate(starts)]
    active, done, fcd, summ = [], [], [], []
    k = 0
    t = 0
    while t < args.end:
        traci.simulationStep()
        t = traci.simulation.getTime()
        # start planned incidents
        while k < len(plan) and plan[k]["t_plan"] <= t:
            p = plan[k]; k += 1
            if p["type"] == 1:
                vehs = [v for v in traci.vehicle.getIDList()
                        if traci.vehicle.getRoadID(v) in cand_ids
                        and traci.vehicle.getSpeed(v) > 3 and traci.vehicle.getVehicleClass(v) == "passenger"]
                if not vehs:
                    continue
                v = rng.choice(vehs)
                traci.vehicle.setSpeedMode(v, 0)      # ignore safe-speed so it stops where it is
                traci.vehicle.setSpeed(v, 0)
                traci.vehicle.setColor(v, (255, 0, 0, 255))
                p.update(vehicle=v, edge=traci.vehicle.getRoadID(v), lane=traci.vehicle.getLaneIndex(v),
                         t_start=t, t_end=t + p["dur"], x=None, y=None)
            else:
                e = rng.choice(cand_edges)
                li = rng.randrange(e.getLaneNumber())
                lid = f"{e.getID()}_{li}"
                p["orig_speed"] = traci.lane.getMaxSpeed(lid)
                traci.lane.setMaxSpeed(lid, 2.0)
                xs, ys = zip(*e.getLanes()[li].getShape())
                shape = e.getLanes()[li].getShape()
                mid = sumolib.geomhelper.positionAtShapeOffset(shape, e.getLength() / 2)
                p.update(vehicle="", edge=e.getID(), lane=li, lane_id=lid, t_start=t, t_end=t + p["dur"],
                         x=mid[0], y=mid[1])
            active.append(p)
        # accident location = where the vehicle has actually stopped
        for p in active:
            if p["type"] == 1 and p["x"] is None and p["vehicle"] in traci.vehicle.getIDList():
                if traci.vehicle.getSpeed(p["vehicle"]) < 0.1:
                    p["x"], p["y"] = traci.vehicle.getPosition(p["vehicle"])
                    p["t_start"] = t
        # end incidents
        for p in list(active):
            if t >= p["t_end"]:
                if p["type"] == 1 and p["vehicle"] in traci.vehicle.getIDList():
                    traci.vehicle.setSpeed(p["vehicle"], -1); traci.vehicle.setSpeedMode(p["vehicle"], 31)
                elif p["type"] == 2:
                    traci.lane.setMaxSpeed(p["lane_id"], p["orig_speed"])
                active.remove(p); done.append(p)
        ids = traci.vehicle.getIDList()
        sp = []
        for v in ids:
            x, y = traci.vehicle.getPosition(v); s = traci.vehicle.getSpeed(v); sp.append(s)
            fcd.append((t, v, round(x, 2), round(y, 2), round(s, 2), traci.vehicle.getRoadID(v)))
        summ.append((t, len(ids), float(np.mean(sp)) if sp else 0.0, int(sum(s < 0.1 for s in sp)),
                     traci.simulation.getStartingTeleportNumber(), traci.simulation.getMinExpectedNumber()))
    traci.close()
    done += active
    inc = pd.DataFrame([{k2: p.get(k2) for k2 in ["inc_id", "type", "x", "y", "t_start", "t_end", "edge", "lane", "vehicle"]}
                        for p in done], columns=["inc_id", "type", "x", "y", "t_start", "t_end", "edge", "lane", "vehicle"]).dropna(subset=["x"])
    inc.to_csv(os.path.join(args.out, "incidents.csv"), index=False)
    pd.DataFrame(fcd, columns=["time", "id", "x", "y", "speed", "edge"]).to_parquet(os.path.join(args.out, "fcd.parquet"))
    pd.DataFrame(summ, columns=["time", "running", "mean_speed", "halting", "teleports_started", "expected"]
                 ).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    s = pd.DataFrame(summ, columns=["time", "running", "mean_speed", "halting", "tp", "exp"])
    print(f"seed={args.seed} vehicles_seen={len(set(r[1] for r in fcd))} incidents={len(inc)} "
          f"mean_running={s.running.mean():.0f} mean_speed={s.mean_speed.mean():.2f} "
          f"halting_share={(s.halting / s.running.clip(lower=1)).mean():.2f} teleports={s.tp.sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--period", type=float, default=2.0)
    ap.add_argument("--end", type=int, default=3600); ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--incidents", type=int, default=12); ap.add_argument("--p_accident", type=float, default=0.5)
    ap.add_argument("--dur_min", type=float, default=90); ap.add_argument("--dur_max", type=float, default=240)
    ap.add_argument("--fringe", type=float, default=5)
    ap.add_argument("--min_lanes", type=int, default=2); ap.add_argument("--ttt", type=int, default=90); ap.add_argument("--mdd", type=int, default=120)
    ap.add_argument("--gui", action="store_true", help="show the run in sumo-gui")
    ap.add_argument("--delay", type=int, default=50, help="sumo-gui delay per step in ms")
    run(ap.parse_args())
