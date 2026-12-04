# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Raiden `flush_real_reuse` connector key: stores are flushed only for blocks
the pool hands out fresh."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.block_pool import BlockPool

from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
from vllm_torchtpu.offload import block_pool_watch
from vllm_torchtpu.offload.raiden_store import HostStoreTuning


@pytest.fixture(autouse=True)
def _block_pool_watch(monkeypatch):
    """The engine-core patch the fresh-block watch relies on, undone after
    the test."""
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    monkeypatch.setattr(block_pool_watch, "_installed", False)
    block_pool_watch.patch_block_pool_new_blocks()


def _scheduler_with_pool(flush_real_reuse=True, num_blocks=16):
    s = _bare_scheduler([_group(0)])
    s._write_back = None
    s._host_store = HostStoreTuning(flush_real_reuse=flush_real_reuse)
    s._fence_pending = {}
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    return s, pool


def test_fresh_watch_records_only_popped_blocks():
    s, pool = _scheduler_with_pool()
    blocks = pool.get_new_blocks(3)
    assert s._fresh_block_ids == {b.block_id for b in blocks}
    # Off: the pool is left alone.
    s2, pool2 = _scheduler_with_pool(flush_real_reuse=False)
    pool2.get_new_blocks(2)
    assert s2._fresh_block_ids is None


def _run_update(s, listed: set[int], pending: dict[int, set[int]]):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s._block_id_to_pending_jobs = pending

    def base_update(self, scheduler_output):
        # The base lists every block of every scheduled request (prefix hits
        # included) as allocated.
        self._current_batch_allocated_block_ids = set(listed)

    with patch.object(OffloadingConnectorScheduler, "_update_req_states", base_update):
        s._update_req_states(SimpleNamespace())


def test_prefix_hit_blocks_do_not_flush_parked_store():
    s, pool = _scheduler_with_pool()
    fresh = {b.block_id for b in pool.get_new_blocks(2)}
    hit = {b for b in range(1, 16) if b not in fresh}
    hit_block = min(hit)
    fresh_block = min(fresh)
    from vllm_torchtpu.offload.raiden_connector import _ParkedStore

    # Job 10 stores the chain the new request hits; job 11 a block reused fresh.
    s._fence_pending = {
        10: _ParkedStore(keys=[b"k0", b"k1"], device_block_ids=[hit_block, 0]),
        11: _ParkedStore(keys=[b"k2"], device_block_ids=[fresh_block]),
    }
    s._raiden_manager.is_job_launched.return_value = False
    _run_update(s, {hit_block} | fresh, {hit_block: {10}, fresh_block: {11}})
    assert s._current_batch_allocated_block_ids == fresh
    # The fresh set starts over for the next step.
    assert s._fresh_block_ids == set()


def test_fresh_block_not_listed_by_scheduler_output_still_flushes():
    s, pool = _scheduler_with_pool()
    fresh = {b.block_id for b in pool.get_new_blocks(1)}
    _run_update(s, set(), {})
    assert s._current_batch_allocated_block_ids == fresh


def test_off_keeps_base_allocated_set():
    s, _ = _scheduler_with_pool(flush_real_reuse=False)
    _run_update(s, {1, 2, 3}, {})
    assert s._current_batch_allocated_block_ids == {1, 2, 3}


def test_off_with_late_store_keeps_base_allocated_set():
    """`late_store` alone does not watch the pool (it tells a reallocated
    held block by its block hash): with the key off no fresh set exists and
    the base's listed set stays."""
    from vllm_torchtpu.offload.raiden_write_back import (
        WriteBackPolicy,
        WriteBackScheduler,
    )

    s = _bare_scheduler([_group(0)])
    s._host_store = HostStoreTuning(flush_real_reuse=False)
    s._fence_pending = {}
    s._write_back = WriteBackScheduler(
        WriteBackPolicy(granularity="block", late_store=True),
        s._req_status,
        s._raiden_manager,
        1,
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    pool.get_new_blocks(2)
    assert s._fresh_block_ids is None
    _run_update(s, {1, 2, 3, 9}, {})
    assert s._current_batch_allocated_block_ids == {1, 2, 3, 9}


def test_key_default_off():
    assert HostStoreTuning.from_extra_config({}).flush_real_reuse is False
    assert HostStoreTuning.from_extra_config(
        {"flush_real_reuse": True}
    ).flush_real_reuse


def test_real_build_connector_meta_flushes_only_the_fresh_block():
    """On the pinned upstream base (its own _update_req_states and flush
    check): a new request lists a prefix-hit block and a fresh block; only
    the parked store of the fresh block is flushed."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput

    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_hashed_request,
        _make_scheduler_args,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_connector import (
        TPURaidenOffloadingScheduler,
        _ParkedStore,
    )

    block = 16
    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore()), block_size=block
    )
    spec.extra_config = {"flush_real_reuse": True}
    s = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    (fresh_block,) = (b.block_id for b in pool.get_new_blocks(1))
    hit_block = fresh_block + 5  # never handed out by the pool this step
    # Job 10 stores the chain the request hits; job 11 the block reused fresh.
    s._fence_pending = {
        10: _ParkedStore(keys=[b"k0"], device_block_ids=[hit_block]),
        11: _ParkedStore(keys=[b"k1"], device_block_ids=[fresh_block]),
    }
    s._block_id_to_pending_jobs = {hit_block: {10}, fresh_block: {11}}
    req = _make_hashed_request("b", 2 * block + 1, block)
    s.on_new_request(req)
    s.get_num_new_matched_tokens(req, block)
    s.update_state_after_alloc(
        req,
        KVCacheBlocks(blocks=([KVCacheBlock(hit_block), KVCacheBlock(fresh_block)],)),
        0,
    )
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        SimpleNamespace(req_id="b", block_ids=([hit_block, fresh_block],))
    ]
    out.num_scheduled_tokens = {"b": block + 1}
    s.build_connector_meta(out)
    # Without the key the base's check would flush job 10 too.
    assert 10 in s._fence_pending
    assert 11 not in s._fence_pending


def test_flush_real_reuse_without_the_registered_patch_raises(monkeypatch):
    """Fail loud: without the class patch the watch would see no block."""
    monkeypatch.setattr(block_pool_watch, "_installed", False)
    with pytest.raises(RuntimeError, match="patch_block_pool_new_blocks"):
        _scheduler_with_pool()


def test_block_pool_watch_is_registered_for_the_engine_core_stages():
    from vllm_torchtpu import patch_registry

    (entry,) = [
        p
        for p in patch_registry.PATCHES
        if p.target.endswith(":patch_block_pool_new_blocks")
    ]
    assert entry.stages == patch_registry._ENGINE
