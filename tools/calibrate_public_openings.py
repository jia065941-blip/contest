"""Exact public-target reachability probes for all official openings."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from calibrate_frontier import ROOT, probe, save


def project(point, polygon):
    best = None
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = max(0.0, min(1.0, ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy or 1.0)))
        candidate = [a[0]+t*dx, a[1]+t*dy]
        row = ((point[0]-candidate[0])**2+(point[1]-candidate[1])**2, candidate)
        if best is None or row[0] < best[0]:
            best = row
    return best[1]


def main():
    output = ROOT/"results"/"public_opening_calibration_20261128"
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for prefix, count in (("E", 6), ("M", 6), ("H", 8)):
        for index in range(1, count+1):
            name = f"{prefix}{index:02d}"
            profile = json.loads((ROOT/"scenarios"/f"{name}.json").read_text())["imagineProfile"]
            polygon = profile["redArea"]["coordinates"][0]
            area = profile["mapArea"]
            bounds = [area[key] for key in ("xMin", "xMax", "yMin", "yMax")]
            public = [wrapped["entity"] for wrapped in profile["entityList"]
                      if wrapped["entity"]["entityType"] in (9400, 9600)]
            mother = next(row["pos"] for row in public if row["entityType"] == 9400)
            anchor = [mother[key] for key in "xyz"]
            for target in public:
                goal = [target["pos"]["x"], target["pos"]["y"]]
                start = project(goal, polygon)
                for role in ("H", "M"):
                    cases.append({
                        "map": name, "role": role, "mode": "public_target",
                        "target_id": target["id"], "target_type": target["entityType"],
                        "start": start, "goal": goal,
                        "planned_distance_m": ((start[0]-goal[0])**2+(start[1]-goal[1])**2)**0.5,
                        "launch_anchor": anchor, "bounds": bounds,
                    })
    for index, case in enumerate(cases):
        case.update(index=index, folder=str(output/f"case_{index:03d}"))
    save(output/"protocol.json", {
        "scope": "opening-public mother/sentinel exact reachability only",
        "hidden_targets_used": False, "engine_modified": False, "cases": cases,
    })
    save(output/"status.json", {"status": "running", "total": len(cases), "completed": 0})
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(probe, case) for case in cases]
        for future in as_completed(futures):
            rows.append(future.result())
            save(output/"status.json", {"status": "running", "total": len(cases), "completed": len(rows)})
    rows.sort(key=lambda row: row["case"]["index"])
    save(output/"summary.json", {"status": "complete", "total": len(rows), "rows": rows})
    save(output/"status.json", {"status": "complete", "total": len(rows), "completed": len(rows)})
    failures = [row for row in rows if not row["arrival"]]
    print(json.dumps({"total": len(rows), "arrivals": len(rows)-len(failures),
                      "failures": len(failures)}), flush=True)


if __name__ == "__main__":
    main()
