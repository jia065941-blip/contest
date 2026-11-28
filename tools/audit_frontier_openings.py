"""Compile all 20 openings from the exact legal deployment-observation fields."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["CZ_ULTRA_FRONTIER_V1"] = "1"

from user_agents.cz_ppo.compat import CoordinateAdapter
from user_agents.cz_ppo.policy import _compile_from_deployment


def inside(point, polygon):
    x, y = point
    yes = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0])
        if abs(cross) < 1e-6 and min(a[0],b[0])-1e-6 <= x <= max(a[0],b[0])+1e-6 and min(a[1],b[1])-1e-6 <= y <= max(a[1],b[1])+1e-6:
            return True
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            yes = not yes
    return yes


def main():
    rows = []
    for prefix, count in (("E", 6), ("M", 6), ("H", 8)):
        for index in range(1, count+1):
            name = f"{prefix}{index:02d}"
            profile = json.loads((ROOT/"scenarios"/f"{name}.json").read_text())["imagineProfile"]
            entities, targets = {}, {}
            for wrapped in profile["entityList"]:
                entity = wrapped["entity"]
                kind = int(entity["entityType"])
                if kind in (21000, 21001, 21002):
                    entities[str(entity["id"])] = {"type": kind}
                elif kind in (9400, 9600):
                    targets[str(entity["id"])] = {
                        "type": kind, "pos": entity["pos"],
                        "health": entity["survivePoints"],
                        "visible": True,
                    }
            polygon = profile["redArea"]["coordinates"][0]
            observation = {"step": 0, "entities": entities,
                           "public_targets": targets, "coordinates": polygon, "seed": 2}
            compiled, deployment, _ = _compile_from_deployment(
                observation, name, CoordinateAdapter(name)
            )
            audit = compiled["frontier_plan"]
            illegal = [entity_id for entity_id, point in deployment.items() if not inside(point, polygon)]
            rows.append({
                "map": name, "units": len(entities), "public_targets": len(targets),
                "candidate_id": compiled["candidate_id"], "lane_count": audit["lane_count"],
                "all_hm_reachable": audit["all_hm_reachable"],
                "unreachable_hm": [row for row in audit["assignments"]
                                   if row["role"] in ("H", "M") and not row["verified_reachable"]],
                "illegal_deployment_ids": illegal,
                "l_unverified_tail_max_m": max(row.get("unverified_route_tail_m", 0)
                                                for row in audit["assignments"]),
                "satellite_trigger_s": audit["satellite_trigger_s"],
            })
    result = {
        "status": "passed" if all(not row["illegal_deployment_ids"] for row in rows) else "failed",
        "scope": "only fields present in official deployment observation",
        "uses_hidden_target_truth": False,
        "rows": rows,
    }
    output = ROOT/"results"/"frontier_opening_audit_20261128.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"status": result["status"], "maps": len(rows),
                      "unreachable_hm": sum(len(row["unreachable_hm"]) for row in rows),
                      "illegal": sum(len(row["illegal_deployment_ids"]) for row in rows)}))
    raise SystemExit(result["status"] != "passed")


if __name__ == "__main__":
    main()
