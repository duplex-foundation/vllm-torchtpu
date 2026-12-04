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
"""Raiden `touch_on_finish` connector key: refresh a request's resident host chain
at its finish (write-through) or at its write-back flush."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.offload.test_raiden_store_offload import _group_key


def _scheduler(write_back=None, lru_mode2=False, touch_on_finish=True):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
    from vllm_torchtpu.offload.raiden_store import HostStoreTuning
    from vllm_torchtpu.offload.raiden_write_back import WriteBackScheduler

    s = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    s.config = SimpleNamespace(
        kv_group_configs=[
            SimpleNamespace(is_eagle_group=False),
            SimpleNamespace(is_eagle_group=True),
        ],
        blocks_per_chunk=1,
    )
    s._raiden_manager = MagicMock()
    s.manager = s._raiden_manager
    s._req_status = {}
    s._write_back = (
        None
        if write_back is None
        else WriteBackScheduler(
            write_back,
            s._req_status,
            s._raiden_manager,
            1,
            on_flush=s._touch_on_flush,
        )
    )
    s._lru_refresh_on_finish = lru_mode2
    s._host_store = HostStoreTuning(touch_on_finish=touch_on_finish)
    return s


KEYS = [_group_key(i, 0) for i in range(3)]


def _add_req(s, req_id="r"):
    s._req_status[req_id] = SimpleNamespace(
        group_states=[
            SimpleNamespace(offload_keys=KEYS),
            SimpleNamespace(offload_keys=[_group_key(9, 1)]),
        ]
    )


def _finish(s, req_id="r"):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    with patch.object(
        OffloadingConnectorScheduler, "request_finished", return_value=(False, None)
    ):
        s.request_finished(SimpleNamespace(request_id=req_id))


def test_key_default_off():
    from vllm_torchtpu.offload.raiden_store import HostStoreTuning

    assert HostStoreTuning.from_extra_config({}).touch_on_finish is False
    assert HostStoreTuning.from_extra_config({"touch_on_finish": "1"}).touch_on_finish
    s = _scheduler(touch_on_finish=False)
    _add_req(s)
    _finish(s)
    s._raiden_manager.refresh_chain.assert_not_called()


def test_write_through_refreshes_at_finish():
    s = _scheduler()
    _add_req(s)
    _finish(s)
    # Eagle groups are skipped.
    s._raiden_manager.refresh_chain.assert_called_once_with(KEYS)


@pytest.mark.parametrize("lru_mode2", [False, True])
def test_write_back_defers_refresh_to_the_flush(lru_mode2):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_torchtpu.offload.raiden_write_back import WriteBackPolicy

    s = _scheduler(WriteBackPolicy(), lru_mode2=lru_mode2)
    _add_req(s)
    _finish(s)
    # lru_refresh 2 refreshes at the finish as before; touch_on_finish
    # alone waits for the flush.
    assert s._raiden_manager.refresh_chain.call_count == (1 if lru_mode2 else 0)
    s._raiden_manager.refresh_chain.reset_mock()
    wb = s._write_back
    wb.blocks["r"] = {5}
    wb.owners[5] = {"r"}
    # No block pool: every held request flushes.
    result = wb.scheduler_output(SchedulerOutput.make_empty(), set())
    assert result.finished_req_ids == {"r"}
    if lru_mode2:
        s._raiden_manager.refresh_chain.assert_not_called()
    else:
        s._raiden_manager.refresh_chain.assert_called_once_with(KEYS)


def test_block_granularity_refreshes_a_holder_when_its_chunks_store():
    """Block granularity calls `on_flush` in each step a holder has a keyed
    chunk near the free-queue head, and not for a holder with none there."""
    from vllm.v1.core.block_pool import BlockPool

    from tests.offload.test_raiden_wb_blocks import _step, _track
    from vllm_torchtpu.offload.raiden_write_back import (
        WriteBackPolicy,
        WriteBackScheduler,
    )

    flushed: list[str] = []
    wb = WriteBackScheduler(
        WriteBackPolicy(window_blocks=2, granularity="block"),
        req_status={},
        manager=MagicMock(),
        blocks_per_chunk=1,
        on_flush=flushed.append,
    )
    wb._maybe_log = lambda: None
    wb.bind_block_pool(
        BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    )
    # The free queue starts 1, 2, ...: "r" has block 1 in the window, "q"
    # holds only block 5 (its block 2 carries no key, so it is not held).
    keys, _ = _track(wb, "r", [1, 3])
    assert wb._register("r")
    q_keys, q_state = _track(wb, "q", [5, 2])
    q_state.offload_keys = q_keys[:1]
    assert wb._register("q")
    _step(wb)
    assert wb.allowed == {"r": {keys[0]}}
    assert flushed == ["r"]
    # Nothing keyed is left in the window: no refresh in the next step.
    _step(wb)
    assert flushed == ["r"]


def test_scheduler_init_wires_the_flush_refresh_into_write_back():
    """The real `__init__` with write-back and `touch_on_finish`: a flush of
    a held request refreshes its chain."""
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_scheduler_args,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    manager = make_manager(FakeKVCacheStore())
    spec, vllm_config, kv_cache_config = _make_scheduler_args(manager)
    spec.extra_config = {"store_policy": "write_back", "touch_on_finish": True}
    s = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    assert s._write_back is not None
    s._raiden_manager.refresh_chain = MagicMock()
    _add_req(s)
    s._write_back._on_flush("r")
    s._raiden_manager.refresh_chain.assert_called_once_with(KEYS)
