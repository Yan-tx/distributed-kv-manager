"""Admission only. The native scheduler still checks every row and owned page."""

def earned_slots(pending, running, completions):
    """Count completions once, before vLLM consumes the finished-request set."""
    return min(16, pending + completions) if running else 0


def quota(rule, *, waiting, running, capacity, opening, earned, length, legacy):
    """No reservation or reordering. Never take away an active row."""
    if (rule == 'legacy' or not running or length < 98304
            or running + waiting <= 16 or waiting < 4):
        return legacy
    room = min(waiting, capacity - running)
    if room <= 0:
        return legacy
    if not opening:
        # Refill only what has already finished. No gate on the decode path.
        if rule == 'back' or (rule in ('refill','large','auto','steps') and length <= 131072):
            take = min(room, earned, 16 if rule == 'back' else 12)
            if take > 8:
                return running + take
        return legacy
    if rule in ('steps','back'):
        # Once a backlog is visible, divide available slots over at most
        # two further model steps. Allow for peers still arriving while
        # the first step is running. Never wait for a predicted arrival.
        if room <= 16:
            return running + room
        take = min(16, (capacity - running + 1) // 2)
        return running + min(take, room)
    if length <= 131072 or rule not in ('even', 'large', 'auto'):
        return legacy
    # Spread the outstanding suffixes across the fewest steps of this cap.
    # A short final group is expensive when every group reads the same KV.
    cap = 10 if rule == 'large' else 8
    steps = (room + cap - 1) // cap
    return running + (room + steps - 1) // steps
