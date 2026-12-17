"""ReplayBuffer with a *bounded* DAPO refill budget.

Two things this fixes:

1. **Unbounded refill blew the TransferQueue storage up.**  Enabling `algorithm.filter_groups` evicts
   every group whose reward is constant (all-wrong or all-right) and asks `refill_fn` for fresh
   prompts. On 2026-12-04 that grew a 512-prompt batch to 1,488 and the trainer died with
   `get_data failed ... num_samples=1488 ... RuntimeError`. Here the evictions are capped per step at
   `DAPO_REFILL_FRAC * train_batch_size` (default 0.25); once the budget is spent the remaining
   constant groups are admitted as-is (GRPO divides by the group std, so their advantage is 0 anyway).

2. **A custom sampler is not handed the filter config.**  `trainer_base._build_replay_buffer` only
   forwards `filter_groups_metric / train_batch_size / max_inflight_gen_batches` when the class *is*
   the built-in `ReplayBuffer` ("custom implementations own their filtering semantics"). With those
   left at None the filter silently does nothing — which is exactly what the first launch of this
   sampler did (no `filter_groups/*` metrics, no evictions). So the env vars the launcher already
   exports (`FILTER_GROUPS`, `FILTER_GROUPS_METRIC`, `FILTER_GROUPS_INFLIGHT`, `TRAIN_BATCH_SIZE`)
   are read here and the attributes filled in explicitly.
"""
import logging
import os
from collections import Counter

from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


class BoundedFilterReplayBuffer(ReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # The trainer deliberately does not forward the filter config to custom samplers, so it is
        # read from `trainer.v1.sampler.sampler_kwargs` (hydra overrides the launcher sets) with the
        # env vars as a fallback. Reading the env alone is not enough: the replay buffer can be built
        # in a process that did not inherit it (observed: metric=None in a TaskRunner child).
        sk = dict(self.sampler_kwargs or {})
        metric = sk.get("filter_groups_metric") or os.getenv("FILTER_GROUPS_METRIC")
        if metric and self.filter_groups_metric is None:
            self.filter_groups_metric = str(metric)
        if self.train_batch_size is None:
            self.train_batch_size = int(sk.get("train_batch_size")
                                        or os.getenv("TRAIN_BATCH_SIZE", "256"))
        if not self.max_inflight_gen_batches:
            self.max_inflight_gen_batches = int(sk.get("max_inflight_gen_batches")
                                                or os.getenv("FILTER_GROUPS_INFLIGHT", "1"))
        # `sample()` asserts gen_batch_size is set; the built-in uses 1 in DAPO mode (one prompt per
        # refill dispatch). A custom sampler does not inherit it either.
        if self.gen_batch_size is None:
            self.gen_batch_size = int(sk.get("gen_batch_size") or 1)

        frac = float(sk.get("refill_frac") or os.getenv("DAPO_REFILL_FRAC", "0.25"))
        budget = sk.get("refill_budget")
        self._refill_budget = int(budget) if budget else max(1, int(self.train_batch_size * frac))
        self._spent: dict[int, int] = {}
        self._step = 0
        self._budget_flag = False
        logger.warning(
            "BoundedFilterReplayBuffer active: metric=%s train_batch_size=%s max_inflight=%s "
            "refill_budget=%d", self.filter_groups_metric, self.train_batch_size,
            self.max_inflight_gen_batches, self._refill_budget,
        )

    def sample(self, global_steps: int, partition_id: str, batch_size: int):
        self._step = global_steps
        self._spent.setdefault(global_steps, 0)
        return super().sample(global_steps, partition_id, batch_size)

    def _dapo_filtered_keys(self, partition_id: str):
        uids, counts = super()._dapo_filtered_keys(partition_id)
        if not uids:
            return uids, counts
        left = self._refill_budget - self._spent.get(self._step, 0)
        if left <= 0:
            if not self._budget_flag:
                logger.warning("DAPO refill budget exhausted at step %s — remaining constant groups kept",
                               self._step)
                self._budget_flag = True
            return set(), Counter()
        keep = sorted(uids)[:left]
        self._spent[self._step] += len(keep)
        logger.warning("DAPO step %s: %d constant groups, evicting %d (budget left %d)",
                       self._step, len(uids), len(keep), left - len(keep))
        return set(keep), counts
