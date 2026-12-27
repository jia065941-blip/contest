"""J1 resumes progress on an existing protected game-search task."""


def proposed_index(lease, task, order):
    if (lease is None or task.get("kind") != "search"
            or order.get("kind") != "search" or not task.get("l_search_gap_repair")
            or task.get("target_id") is not None
            or task.get("l_search_gap_deadline_step") != lease.deadline_step):
        return None

    current = task.get("waypoint_index")
    proposed = order.get("waypoint_index")
    points = task.get("waypoints")
    if (not points or order.get("waypoints") != points or type(current) is not int
            or type(proposed) is not int or proposed != current + 1
            or not 0 <= current < proposed < len(points)):
        return None
    return proposed


def resume(lease, task, order):
    index = proposed_index(lease, task, order)
    if index is not None:
        task["waypoint_index"] = index
    return index
