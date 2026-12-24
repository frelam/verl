"""Scoring worker process for RFT sampling.

Runs in its own process so a pathological output can wedge ONLY this process:
the supervisor restarts it after a timeout instead of the whole sampler hanging.
"""
import os, sys


def score_loop(in_q, out_q):
    ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
    sys.path.insert(0, os.path.join(ROOT, "opd_merge"))
    os.environ["RFT_SCORE_LOG"] = "off"
    # prime_code's checker spawns multiprocessing.Manager()+Process; inside a *spawn*-started
    # scorer child those nested spawns fail (returns False after a 5s timeout -> code rows
    # scored -0.02 even when correct).  Forcing fork in this (single-threaded) scorer makes
    # the nested Manager/Process use fork and the verdict is correct (verified 0.2s vs 6.1s).
    import multiprocessing as mp
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    import reward_mixed as R  # noqa: E402

    targets = os.path.join(ROOT, "opd_merge/length_targets_stage8.json")
    while True:
        item = in_q.get()
        if item is None:
            return
        key, data_source, out, gt, extra_info = item
        try:
            sc = R.compute_score(
                data_source=data_source, solution_str=out, ground_truth=str(gt),
                extra_info=extra_info,
                length_penalty_targets_path=targets,
                length_penalty_coef=0.18, length_penalty_max=0.3,
            )
            if isinstance(sc, dict):
                score = float(sc["score"])
                base = float(sc.get("base_score", score)) if "base_score" in sc else score
                lp = float(sc.get("length_penalty", 0.0))
                lt = float(sc.get("length_target", 0.0))
            else:
                score = base = float(sc); lp = lt = 0.0
            out_q.put((key, {"score": score, "base_score": base,
                             "length_penalty": lp, "length_target": lt}))
        except Exception as e:  # noqa: BLE001
            out_q.put((key, {"score": None, "base_score": None,
                             "length_penalty": None, "length_target": None,
                             "score_error": f"{type(e).__name__}: {str(e)[:160]}"}))
