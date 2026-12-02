"""Headless run of the original VEMCA Pygame simulator (github.com/sihyunglee26/Clustering-Simulation)
with a simulated clock, scheduled accidents and causal ground-truth labels.

Unchanged from the original: roads (Scenario 1: two 8-lane streets), car movement, traffic lights,
report generation rules (accident car reports EVENT_ACCIDENT once; a car that cannot move because it is
blocked - not at a red light - reports EVENT_STOP), report format (x, y, integer seconds, event).
Changed: (1) the wall clock is replaced by a simulated clock so runs are reproducible and fast;
(2) accidents are triggered on a schedule instead of mouse clicks; (3) the simulator's own clustering is
bypassed (reports are logged, not clustered); (4) each report is labelled with its cause:
   accident report  -> that accident;
   stop report      -> the head of the contiguous queue the reporter stands in (same lane, gaps <= GAP px):
                       an accident if the head is an accident car (or an active accident is ahead in the same
                       lane within D_AFF px), otherwise a congestion event = lane + CELL-px cell of the queue head.
Outputs: reports.csv, accidents.csv, beacons.csv (all cars, 1 Hz)."""
import argparse, os, random, sys, types
SHOW = "--show" in sys.argv
if not SHOW:
    os.environ["SDL_VIDEODRIVER"] = "dummy"   # headless unless --show
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vemca_sim"))
import pygame  # noqa: E402
import pandas as pd  # noqa: E402

SIM = {"t": 0.0}
LOG, BEACONS = [], []
D_AFF = 400  # px (20 car lengths)
CELL = 100
GAP = 60     # px, contiguous-queue gap (2 x CAR_SAFE_DISTANCE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration", type=int, default=600); ap.add_argument("--accidents", type=int, default=8)
    ap.add_argument("--acc_min", type=int, default=30); ap.add_argument("--acc_max", type=int, default=90)
    ap.add_argument("--batch_ms", type=int, default=30000)
    ap.add_argument("--gap", type=int, default=60); ap.add_argument("--cell", type=int, default=100)
    ap.add_argument("--show", action="store_true", help="open a window and show the simulation")
    ap.add_argument("--speed", type=float, default=1.0, help="with --show: 1 = real time, 4 = four times faster")
    a = ap.parse_args()
    random.seed(a.seed)
    global GAP, CELL
    GAP, CELL = a.gap, a.cell
    import traffic, report
    report.time = types.SimpleNamespace(time=lambda: SIM["t"])      # simulated clock for Report.time
    report.print = lambda *x, **k: None
    ids = {}
    accidents = []                                                    # dicts

    def cid(car):
        # stable vehicle number, stored on the car itself (id() can be reused by a new car after one leaves)
        if not hasattr(car, "vid"):
            ids[len(ids) + 1] = True
            car.vid = len(ids)
        return car.vid

    def cause_of(car, event):
        """Cause = head of the contiguous queue the reporter is standing in (same lane, gaps <= GAP px).
        If the head is an accident car -> that accident; otherwise -> a congestion event identified by the
        lane and the 100-px cell of the queue head (the bottleneck)."""
        for ac in accidents:
            if ac["car"] is car and ac["active"]:
                return f"A{ac['acc_id']}"
        lane = car.lane; cars = lane.cars
        try:
            i = cars.index(car)
        except ValueError:
            i = None
        horiz = lane.direction in (traffic.TO_LEFT, traffic.TO_RIGHT)
        pos = (lambda c: c.rect.centerx) if horiz else (lambda c: c.rect.centery)
        head = car
        if i is not None:
            j = i
            while j - 1 >= 0 and abs(pos(cars[j - 1]) - pos(cars[j])) <= GAP:
                j -= 1
            head = cars[j]
        if head.accident:
            for ac in accidents:
                if ac["car"] is head and ac["active"]:
                    return f"A{ac['acc_id']}"
        # accident in the same lane ahead but queue broken by lane changes
        d = lane.direction; x, y = car.rect.centerx, car.rect.centery
        for ac in accidents:
            c = ac["car"]
            if ac["active"] and c.lane is lane:
                ahead = {traffic.TO_LEFT: c.rect.centerx < x, traffic.TO_RIGHT: c.rect.centerx > x,
                         traffic.TO_BOTTOM: c.rect.centery > y, traffic.TO_TOP: c.rect.centery < y}[d]
                if ahead and abs(pos(c) - pos(car)) <= D_AFF:
                    return f"A{ac['acc_id']}"
        return f"J_{lane.road.name_str}_{d}_{int(lane.center)}_{pos(head) // CELL}"

    def rep(self, car, event):
        LOG.append(dict(sender=cid(car), x=car.rect.centerx, y=car.rect.centery, t=int(SIM["t"]),
                        t_exact=SIM["t"], type=event, cause=cause_of(car, event),
                        road=car.lane.road.name_str, direction=car.lane.direction,
                        lane=f"{car.lane.road.name_str}_{car.lane.direction}_{int(car.lane.center)}"))
    report.Batch.report = rep
    report.Batch.process_reports = lambda self: None

    pygame.init()
    screen = pygame.display.set_mode([traffic.SCREEN_WIDTH, traffic.SCREEN_HEIGHT])
    if a.show:
        pygame.display.set_caption(f"VEMCA simulator - run {a.seed} (close the window to stop)")
        clock = pygame.time.Clock(); info_font = pygame.font.SysFont(None, 26)
    font = pygame.font.SysFont(None, traffic.LANE_WIDTH)
    roads = [traffic.Road(pygame, "Street #1", font, 100, traffic.HORIZONTAL, [4, 4]),
             traffic.Road(pygame, "Street #2", font, 350, traffic.VERTICAL, [4, 4])]
    traffic.find_overlaps(roads)
    intersections = traffic.add_intersections(roads)
    traffic.find_lanes_for_new_cars(roads)
    base_roads = [r for r in roads if isinstance(r, traffic.Road)]
    max_signal_count = int(5000 / 1000); signal_count = 0
    batch = report.Batch(pygame, 1, a.batch_ms)
    plan = sorted(random.uniform(30, a.duration - a.acc_max - 10) for _ in range(a.accidents))
    plan = [dict(acc_id=i + 1, t_plan=t, dur=random.uniform(a.acc_min, a.acc_max)) for i, t in enumerate(plan)]
    k = 0
    for step in range(0, a.duration * 1000, 40):                     # 40 ms resolution
        SIM["t"] = step / 1000.0
        if step % 200 == 0:
            roads[random.randrange(0, len(roads))].add_newCar()
        if step % 80 == 0:
            for r in roads:
                r.move(batch)
        if step % 1000 == 0:                                          # traffic signals (as original)
            signal_count = (signal_count + 1) % max_signal_count
            if signal_count == max_signal_count - 1:
                for it in intersections:
                    for lane in it.signal_group[it.current_signal]:
                        lane.trafficLight = traffic.REDLIGHT
            elif signal_count == 0:
                for it in intersections:
                    it.current_signal = (it.current_signal + 1) % len(it.signal_group)
                    for lane in it.signal_group[it.current_signal]:
                        lane.trafficLight = traffic.GO
            for r in roads:                                           # 1 Hz beacons
                for lane in r.lanes:
                    for c in lane.cars:
                        BEACONS.append((int(SIM["t"]), cid(c), c.rect.centerx, c.rect.centery, f"{r.name_str}_{lane.direction}_{int(lane.center)}"))
        while k < len(plan) and plan[k]["t_plan"] <= SIM["t"]:
            p = plan[k]; k += 1
            cars = [c for r in base_roads for lane in r.lanes for c in lane.cars
                    if not c.accident and 50 < c.rect.centerx < traffic.SCREEN_WIDTH - 50
                    and 50 < c.rect.centery < traffic.SCREEN_HEIGHT - 50]
            if not cars:
                continue
            c = random.choice(cars)
            ac = dict(acc_id=p["acc_id"], car=c, active=True, t_start=SIM["t"], t_end=SIM["t"] + p["dur"])
            accidents.append(ac)
            c.toggle_accident(batch)
            ac.update(x=c.rect.centerx, y=c.rect.centery, road=c.lane.road.name_str, direction=c.lane.direction)
        for ac in accidents:
            if ac["active"] and SIM["t"] >= ac["t_end"]:
                ac["active"] = False
                if ac["car"].accident:
                    ac["car"].toggle_accident(batch)
        if step % a.batch_ms == 0 and step > 0:
            batch = report.Batch(pygame, batch.batch_num + 1, a.batch_ms)
        # The original simulator re-centres every car on its lane each time it draws the screen
        # (traffic.Lane.paint_cars_on), i.e. after a lane change. Do the same in headless mode,
        # so that the positions match the original program with its window open.
        for r in roads:
            for lane in r.lanes:
                for car in lane.cars:
                    if lane.direction in (traffic.TO_LEFT, traffic.TO_RIGHT):
                        car.rect.centery = lane.center
                    else:
                        car.rect.centerx = lane.center
        if a.show:
            if any(e.type == pygame.QUIT for e in pygame.event.get()):
                print("window closed: stopping early and saving what was simulated so far")
                break
            screen.fill(traffic.SCREEN_COLOR)
            for r in roads:
                r.paint_on(screen)
            for r in roads:
                r.paint_cars_on(screen)
            act = [ac for ac in accidents if ac["active"]]
            for ac in act:
                pygame.draw.circle(screen, (255, 60, 60), ac["car"].rect.center, 22, 3)
            txt = (f"time {SIM['t']:6.1f} s   batch {int(SIM['t'] * 1000 // a.batch_ms) + 1}   "
                   f"active accidents {len(act)}   messages {len(LOG)}")
            screen.blit(info_font.render(txt, True, (255, 255, 255)), (10, 8))
            pygame.display.flip()
            clock.tick(25 * a.speed)
    pygame.quit()
    os.makedirs(a.out, exist_ok=True)
    r = pd.DataFrame(LOG); r["batch"] = (r.t_exact * 1000 // a.batch_ms).astype(int) + 1
    r.to_csv(os.path.join(a.out, "reports.csv"), index=False)
    pd.DataFrame([{k2: v for k2, v in ac.items() if k2 != "car"} for ac in accidents]).to_csv(
        os.path.join(a.out, "accidents.csv"), index=False)
    pd.DataFrame(BEACONS, columns=["time", "id", "x", "y", "lane"]).to_csv(os.path.join(a.out, "beacons.csv"), index=False)
    print(f"seed={a.seed} cars={len(ids)} reports={len(r)} accident_reports={(r.type == 1).sum()} "
          f"stop_from_accident={((r.type == 2) & r.cause.str.startswith('A')).sum()} "
          f"stop_from_congestion={r.cause.str.startswith('J').sum()} batches={r.batch.nunique()}")


if __name__ == "__main__":
    main()
