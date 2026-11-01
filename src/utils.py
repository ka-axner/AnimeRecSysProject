from git import Repo


def git_hash() -> str:
    try:
        repo = Repo(search_parent_directories=True)
        dirty = "-dirty" if repo.is_dirty(untracked_files=True) else ""
        return repo.head.object.hexsha[:8] + dirty
    except Exception:
        return "unknown"


def flatten_k_metrics(metrics: dict) -> dict:
    flat_metrics = {}
    for k, metric_dict in metrics.items():
        for metric_name, value in metric_dict.items():
            metric_key = metric_name.split("@")[0]
            flat_metrics[metric_key] = value
    return flat_metrics

def _group_cols(gid) -> dict:
    if isinstance(gid, tuple):
        return {"user_id": gid[0], "ts_week": gid[1]}
    return {"user_id": gid}