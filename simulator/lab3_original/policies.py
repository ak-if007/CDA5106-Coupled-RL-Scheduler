def accept_trajectory(current_policy_version, trajectory_policy_version, max_staleness):
    """True iff current_policy_version - trajectory_policy_version <= max_staleness."""
    # TODO
    return (current_policy_version-trajectory_policy_version)<= max_staleness
    #raise NotImplementedError

def split_resources(total_workers, rollout_fraction):
    """Return (rollout_workers, trainer_workers), each >=1 and summing to total_workers."""
    # TODO
    raise NotImplementedError
