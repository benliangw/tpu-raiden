// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Deviceless executor unit tier (X1/X4): the ValidatePoolReshardPlan
// accept/reject table, the device-only rejection at the public entry points,
// the tag-neutral skip summary, and the sender-side pool selection (including
// the no-bytes-owned sender completing without device work). The executor
// byte path and the pool receive lifecycle are device-only by design and are
// exercised on real chips by the D-series harness.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "tpu_sync/core/raw_dma_pacer.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/kv_cache_manager_with_transfer.h"
#include "tpu_sync/kv_cache/pool_layout.h"
#include "tpu_sync/kv_cache/reshard_receive_session.h"
#include "tpu_sync/kv_cache/reshard_send_session.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/telemetry/metrics_backend.h"
#include "tpu_sync/telemetry/mock_metrics_backend.h"

namespace tpu_raiden {

struct PoolReshardRecvTestPeer {
  static void FinishPoolH2d(ReshardReceiveSession& session,
                            KVCacheManagerWithTransfer& manager,
                            size_t pool_idx, const absl::Status& status) {
    session.FinishPoolH2d(manager, pool_idx, status);
  }
};

namespace {

using ::testing::_;
using ::testing::Ge;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::tpu_sync::rpc::MEMORY_TYPE_DRAM;
using ::tpu_sync::rpc::MEMORY_TYPE_HBM;
using ::tpu_sync::rpc::StartTransferRequest;

class TestManager : public KVCacheManagerWithTransfer {
 public:
  explicit TestManager(double timeout_s = 30.0)
      : KVCacheManagerWithTransfer(
            /*num_layers=*/1, /*num_shards=*/1,
            /*slice_byte_size=*/128,
            /*local_port=*/std::nullopt,
            /*host_blocks_to_allocate=*/std::make_optional(4),
            /*parallelism=*/1, /*node_id=*/0,
            /*local_control_port=*/-1, /*max_blocks=*/0, /*num_slots=*/0,
            timeout_s) {}

  void FinishPoolReshardRecvPool(uint64_t uuid, size_t pool_idx,
                                 const absl::Status& status) {
    std::shared_ptr<ReshardReceiveSession> session;
    {
      absl::MutexLock lock(mu_);
      auto it = active_pool_reshard_recvs_.find(uuid);
      if (it == active_pool_reshard_recvs_.end()) return;
      session = it->second;
    }
    PoolReshardRecvTestPeer::FinishPoolH2d(*session, *this, pool_idx, status);
  }
  using KVCacheManagerWithTransfer::PoolReshardRegisterRecv;

  // Passes the device-attached gate with no real device state. Only paths
  // that never touch the holds (validation and the no-bytes-owned sender
  // completion) may rely on it.
  void AttachPlaceholderDeviceHold() {
    base()->AttachPlaceholderDeviceHoldForTest();
  }
  // Stages plans in per-transfer host blocks, as
  // TPU_RAIDEN_DYNAMIC_HOST_STAGING=1 does for device-attached managers.
  void EnableDemandStaging() {
    staging_allocator_ = StagingBlockAllocator::Create(
        base_.get(), staging_allocator_->num_slots(),
        staging_allocator_->max_blocks(), /*dynamic_host_staging=*/true);
  }
};

kv_cache::PoolSpec DensePool(std::string tag, int64_t block_stride = 128,
                             std::string dtype_tag = "bf16") {
  return kv_cache::PoolSpec{
      .tag = std::move(tag),
      .storage_index = 0,
      .base_offset_bytes = 0,
      .block_stride_bytes = block_stride,
      .num_blocks = 4,
      .regions = {kv_cache::RegionSpec{
          .name = "block",
          .offset_bytes = 0,
          .stride_bytes = block_stride,
          .unit_bytes = block_stride,
          .num_units = 1,
          .units_per_stride = 1,
      }},
      .dtype_tag = std::move(dtype_tag),
  };
}

StartTransferRequest ValidPlan(
    int64_t uuid, const std::vector<std::string>& dtype_tags = {"bf16"},
    const std::vector<int32_t>& transferred_pools = {0}) {
  StartTransferRequest plan;
  plan.set_uuid(uuid);
  plan.set_req_id("pool_reshard_req_" + std::to_string(uuid));
  plan.set_dst_mem_type(MEMORY_TYPE_HBM);
  plan.set_use_block_chunks(true);
  plan.set_parallelism(1);
  for (int32_t pool_idx : transferred_pools) {
    plan.add_transfer_pool_indices(pool_idx);
  }
  for (const std::string& tag : dtype_tags) {
    plan.add_pool_dtype_tags(tag);
  }
  auto* group = plan.add_pool_groups();
  for (int32_t pool_idx : transferred_pools) {
    group->add_pool_indices(pool_idx);
  }
  group->add_dst_device_block_ids(0);
  group->set_expected_pushes(1);
  group->add_dst_expected_extent_bytes(16);
  auto* entry = (*plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_dst_shard_idx(0);
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  entry->set_src_offset_bytes(0);
  entry->set_dst_offset_bytes(0);
  entry->set_size_bytes(16);
  entry->set_src_stride_bytes(0);
  entry->set_dst_stride_bytes(0);
  entry->set_count(1);
  return plan;
}

// A block-addressed plan (no pool groups) that moves `src` to `dst` on one
// shard, destined for HBM or for host memory.
StartTransferRequest BlockPlan(int64_t uuid, const std::vector<int32_t>& src,
                               const std::vector<int32_t>& dst,
                               ::tpu_sync::rpc::MemoryType dst_mem_type) {
  StartTransferRequest plan;
  plan.set_uuid(uuid);
  plan.set_req_id("block_plan_req_" + std::to_string(uuid));
  plan.set_dst_mem_type(dst_mem_type);
  plan.set_use_block_chunks(true);
  plan.set_parallelism(1);
  auto* schedule = &(*plan.mutable_shard_push_schedules())[0];
  for (size_t i = 0; i < src.size(); ++i) {
    auto* entry = schedule->add_entries();
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_dst_shard_idx(0);
    entry->set_src_block_id(src[i]);
    entry->set_dst_block_id(dst[i]);
    entry->set_src_offset_bytes(0);
    entry->set_dst_offset_bytes(0);
    entry->set_size_bytes(16);
    entry->set_src_stride_bytes(0);
    entry->set_dst_stride_bytes(0);
    entry->set_count(1);
  }
  return plan;
}

TEST(ExpectedPushSendersTest, CountsReceiverPlanSchedules) {
  TestManager manager;
  EXPECT_EQ(manager.base()->ExpectedPushSenders(/*uuid=*/1), std::nullopt);

  // A block-addressed receive plan assembled from two source ranks, each
  // writing its own head slice of the same destination block.
  StartTransferRequest receive_plan;
  receive_plan.set_uuid(1);
  receive_plan.set_use_block_chunks(true);
  for (int source_rank : {4, 5}) {
    auto* entry =
        (*receive_plan.mutable_shard_push_schedules())[source_rank].add_entries();
    entry->set_dst_peer("127.0.0.1:1");
    entry->set_src_block_id(0);
    entry->set_dst_block_id(1);
    entry->set_dst_offset_bytes(source_rank == 4 ? 0 : 16);
    entry->set_size_bytes(16);
    entry->set_src_stride_bytes(16);
    entry->set_dst_stride_bytes(32);
    entry->set_count(2);
  }
  ASSERT_TRUE(
      manager.RegisterActivePlan(1, receive_plan, /*is_sender=*/false).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(1), std::optional<size_t>(2));

  // A sender's own plan never gates what it receives.
  StartTransferRequest send_plan;
  send_plan.set_uuid(2);
  send_plan.set_is_sender(true);
  send_plan.set_use_block_chunks(true);
  auto* entry = (*send_plan.mutable_shard_push_schedules())[0].add_entries();
  entry->set_dst_peer("127.0.0.1:1");
  entry->set_src_block_id(0);
  entry->set_dst_block_id(0);
  entry->set_size_bytes(16);
  entry->set_count(1);
  ASSERT_TRUE(manager.RegisterActivePlan(2, send_plan, /*is_sender=*/true).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(2), std::nullopt);

  // A plan without schedules declares nothing about its senders.
  StartTransferRequest bare_plan;
  ASSERT_TRUE(
      manager.RegisterActivePlan(3, bare_plan, /*is_sender=*/false).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(3), std::nullopt);

  ASSERT_TRUE(manager.UnregisterActivePlan(1).ok());
  EXPECT_EQ(manager.base()->ExpectedPushSenders(1), std::nullopt);
}

TEST(PoolReshardValidationTest, DeviceOnlyRejectionAtPublicEntryPoints) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  StartTransferRequest plan = ValidPlan(/*uuid=*/1004);

  const absl::Status recv_status =
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0});
  EXPECT_EQ(recv_status.code(), absl::StatusCode::kFailedPrecondition)
      << recv_status.ToString();
  EXPECT_NE(std::string(recv_status.message()).find("device-attached"),
            std::string::npos);

  const absl::Status push_status =
      manager.PoolReshardPush(plan, std::vector<int64_t>{0});
  EXPECT_EQ(push_status.code(), absl::StatusCode::kFailedPrecondition)
      << push_status.ToString();
}

// Extends ValidPlan's single-group shape with a second group holding pool 1;
// the base plan's only schedule entry stays in group 0.
StartTransferRequest TwoGroupPlan(int64_t uuid) {
  StartTransferRequest plan = ValidPlan(uuid, /*dtype_tags=*/{"bf16", "bf16"},
                                        /*transferred_pools=*/{0});
  auto* group = plan.add_pool_groups();
  group->add_pool_indices(1);
  group->add_dst_device_block_ids(0);
  group->set_expected_pushes(1);
  group->add_dst_expected_extent_bytes(16);
  return plan;
}

TEST(PoolReshardSendTest,
     SenderWithNoBytesForAnyTransferredPoolRefusedUpFront) {
  TestManager manager;
  ASSERT_TRUE(manager.base()
                  ->RegisterPools({DensePool("fa"), DensePool("state")})
                  .ok());
  manager.AttachPlaceholderDeviceHold();

  // The sender's only schedule entry names group 1, while the transfer set
  // holds just pool 0 (group 0) — the shape of a PCP rank owning no bytes of
  // any transferred pool. With CountPoolReshardSendSlots, a plan that
  // schedules zero pushes is refused up front (and unregisters itself).
  StartTransferRequest plan = TwoGroupPlan(/*uuid=*/2004);
  (*plan.mutable_shard_push_schedules())[0].mutable_entries(0)->set_pool_group(
      1);

  const absl::Status push_status =
      manager.PoolReshardPush(plan, std::vector<int64_t>{0});
  EXPECT_FALSE(push_status.ok());
  EXPECT_EQ(push_status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(push_status.message(),
              ::testing::HasSubstr("sender plan schedules no pushes"));
  EXPECT_FALSE(manager.base()->HasActivePlan(plan.uuid()));
}

TEST(PoolReshardRecvTest, FinishPoolReshardRecvRecordsDurationMetric) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  EXPECT_CALL(*raw_mock,
              ObserveHistogram(telemetry::metric_names::kTransferDurationMs,
                               IsEmpty(), Ge(0.0)))
      .Times(1);
  telemetry::ScopedMetricsBackendReset scoped_metrics_reset(
      std::move(mock_backend));

  StartTransferRequest plan = ValidPlan(/*uuid=*/3001);
  ASSERT_TRUE(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}).ok());

  // Simulate pool completion
  manager.FinishPoolReshardRecvPool(3001, /*pool_idx=*/0, absl::OkStatus());
}

TEST(PoolReshardRecvTest, FinishPoolReshardRecvDoesNotRecordMetricOnFailure) {
  TestManager manager;
  ASSERT_TRUE(manager.base()->RegisterPools({DensePool("fa")}).ok());
  manager.AttachPlaceholderDeviceHold();

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  EXPECT_CALL(*raw_mock, ObserveHistogram(_, _, _)).Times(0);
  telemetry::ScopedMetricsBackendReset scoped_metrics_reset(
      std::move(mock_backend));

  StartTransferRequest plan = ValidPlan(/*uuid=*/3002);
  ASSERT_TRUE(
      manager.PoolReshardRegisterRecv(plan, std::vector<int64_t>{0}).ok());

  // Simulate pool failure
  manager.FinishPoolReshardRecvPool(3002, /*pool_idx=*/0,
                                    absl::InternalError("simulated failure"));
}

TEST(SendDeadlineTest, ExpiredSendSessionFailsInsteadOfReportingDone) {
  TestManager manager(/*timeout_s=*/0.05);
  ASSERT_GT(manager.NotifyForRead("expired_send_req", 31, {0, 1}), 0);

  absl::SleepFor(absl::Milliseconds(120));
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(done_sending, IsEmpty());
  EXPECT_THAT(failed_recving, Contains("expired_send_req"));
}

TEST(DemandStagingTest, SenderPlanReturnsStagingOnUnregister) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(21, BlockPlan(21, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  EXPECT_EQ(pool->num_locked_blocks(), 2);
  ASSERT_TRUE(manager.UnregisterActivePlan(21).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

TEST(DemandStagingTest, HostReceiverPlanReturnsStagingOnUnregister) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(22, BlockPlan(22, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_DRAM),
                                      /*is_sender=*/false)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  EXPECT_EQ(pool->num_locked_blocks(), 2);
  ASSERT_TRUE(manager.UnregisterActivePlan(22).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

TEST(DemandStagingTest, DuplicateSenderRegistrationKeepsOriginalStaging) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  const StartTransferRequest plan =
      BlockPlan(23, {0, 1}, {2, 3}, MEMORY_TYPE_HBM);
  ASSERT_TRUE(manager.RegisterActivePlan(23, plan, /*is_sender=*/true).ok());
  const int free_registered = pool->num_free_blocks();
  EXPECT_EQ(free_registered, free_before - 2);

  // The second registration is refused and must neither keep its own
  // staging nor disturb the first plan's.
  const absl::Status duplicate =
      manager.RegisterActivePlan(23, plan, /*is_sender=*/true);
  EXPECT_EQ(duplicate.code(), absl::StatusCode::kAlreadyExists)
      << duplicate.ToString();
  EXPECT_EQ(pool->num_free_blocks(), free_registered);
  EXPECT_EQ(pool->num_locked_blocks(), 2);

  ASSERT_TRUE(manager.UnregisterActivePlan(23).ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}


TEST(DemandStagingTest, UnregisteringIdleReceiverReleasesPlanAtOnce) {
  TestManager manager;
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(24, BlockPlan(24, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);

  // No push was ever admitted, so unregistering cancels the receive and it
  // settles at once: the plan and its staging go immediately instead of
  // waiting for the deadline sweep.
  ASSERT_TRUE(manager.UnregisterActivePlan(24).ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(24, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);

  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_24"));
}

TEST(DemandStagingTest, UnregisteringInFlightReceiverDefersUntilItSettles) {
  TestManager manager;
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(26, BlockPlan(26, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(26, {2, 3});
  ASSERT_TRUE(staged.ok()) << staged.status();
  // The transport has admitted a push that is still writing.
  ASSERT_TRUE(manager.base()->BeginIncomingPush(26).ok());

  // Unregistering cancels the receive, but the admitted push keeps the
  // plan's mapping and its staging, so its writes still land in the plan's
  // blocks ...
  ASSERT_TRUE(manager.UnregisterActivePlan(26).ok());
  const auto still_staged = manager.base()->PlanHostBlocks(26, {2, 3});
  ASSERT_TRUE(still_staged.ok()) << still_staged.status();
  EXPECT_EQ(*still_staged, *staged);
  EXPECT_EQ(pool->num_free_blocks(), free_before - 2);
  // ... while no further push is admitted.
  EXPECT_EQ(manager.base()->BeginIncomingPush(26).code(),
            absl::StatusCode::kCancelled);

  // When the admitted push ends the receive settles, and the plan, its
  // staging and the receive session go together.
  EXPECT_EQ(manager.base()->EndIncomingPush(26).code(),
            absl::StatusCode::kCancelled);
  EXPECT_EQ(manager.base()->PlanHostBlocks(26, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);

  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_26"));
}

TEST(DemandStagingTest, PlanHostBlocksFailsClosed) {
  TestManager manager;
  manager.EnableDemandStaging();
  auto* pool = manager.base()->host_block_manager();
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0}).status().code(),
            absl::StatusCode::kNotFound);

  // Occupy the identity blocks first, so the plan's host blocks provably
  // differ from its device blocks.
  const auto occupied = pool->Allocate(2, /*lock=*/true);
  ASSERT_TRUE(occupied.ok());
  ASSERT_TRUE(manager
                  .RegisterActivePlan(25, BlockPlan(25, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(25, {0, 1});
  ASSERT_TRUE(staged.ok()) << staged.status();
  ASSERT_EQ(staged->size(), 2u);
  EXPECT_NE(*staged, (std::vector<int64_t>{0, 1}));
  EXPECT_TRUE(pool->IsLocked(static_cast<int>((*staged)[0])));
  EXPECT_TRUE(pool->IsLocked(static_cast<int>((*staged)[1])));
  // A block the plan does not stage is refused rather than passed through.
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0, 7}).status().code(),
            absl::StatusCode::kInvalidArgument);

  ASSERT_TRUE(manager.UnregisterActivePlan(25).ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(25, {0}).status().code(),
            absl::StatusCode::kNotFound);
}

TEST(DemandStagingTest, PlanHostBlocksIsIdentityForFixedStaging) {
  TestManager manager;
  ASSERT_TRUE(manager
                  .RegisterActivePlan(26, BlockPlan(26, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  const auto staged = manager.base()->PlanHostBlocks(26, {0, 1});
  ASSERT_TRUE(staged.ok()) << staged.status();
  EXPECT_EQ(*staged, (std::vector<int64_t>{0, 1}));
  // Identity covers only the blocks the plan names.
  EXPECT_EQ(manager.base()->PlanHostBlocks(26, {7}).status().code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_TRUE(manager.UnregisterActivePlan(26).ok());
}

TEST(DemandStagingTest, PlanHostBlocksRejectsBlocksOfAnEmptyPlan) {
  TestManager manager;
  manager.EnableDemandStaging();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(28, BlockPlan(28, {}, {},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/true)
                  .ok());
  EXPECT_EQ(manager.base()->PlanHostBlocks(28, {0}).status().code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_TRUE(manager.UnregisterActivePlan(28).ok());
}

TEST(DemandStagingTest, DemandStagedReceiverPlanUnregistersWhenItSettles) {
  TestManager manager(/*timeout_s=*/0.05);
  manager.EnableDemandStaging();
  manager.AttachPlaceholderDeviceHold();
  auto* pool = manager.base()->host_block_manager();
  const int free_before = pool->num_free_blocks();
  ASSERT_TRUE(manager
                  .RegisterActivePlan(27, BlockPlan(27, {0, 1}, {2, 3},
                                                    MEMORY_TYPE_HBM),
                                      /*is_sender=*/false)
                  .ok());
  ASSERT_TRUE(manager.base()->PlanHostBlocks(27, {2, 3}).ok());

  // Nobody unregisters; the plan still goes when the receive settles (here
  // by timeout), leaving neither a stale mapping nor held blocks behind.
  absl::SleepFor(absl::Milliseconds(120));
  const auto [done_sending, done_recving, failed_recving] =
      manager.CompleteReadRaw();
  EXPECT_THAT(failed_recving, Contains("block_plan_req_27"));
  EXPECT_EQ(manager.base()->PlanHostBlocks(27, {2, 3}).status().code(),
            absl::StatusCode::kNotFound);
  EXPECT_EQ(pool->num_free_blocks(), free_before);
  EXPECT_EQ(pool->num_locked_blocks(), 0);
}

// Device-backed storages with room for `num_blocks` blocks of `stride` bytes
// each, so pools carrying a staging hint get bounded staging arenas and a
// receive leases slots on them. No device memory is behind them: paced pool
// uploads go to FakePieces through SetPoolH2dPacerForTest, and unpaced ones
// copy nothing (IssueH2dShard skips a shard without a buffer).
class DeviceBackedBase : public kv_cache::KVCacheManagerBase {
 public:
  DeviceBackedBase(size_t num_storages, size_t stride, int64_t num_blocks)
      : KVCacheManagerBase(num_storages, /*num_shards=*/1, stride,
                           /*local_port=*/std::nullopt,
                           /*host_blocks_to_allocate=*/std::make_optional(1)) {
    major_dim_size_ = 1;
    buffer_holds_.resize(num_storages);
    for (size_t storage = 0; storage < num_storages; ++storage) {
      buffer_holds_[storage].holds.resize(1);
      buffer_holds_[storage].physical_size = stride * num_blocks;
      layers_[storage].shards[0].device_size = stride * num_blocks;
    }
  }
};

class StagedRecvManager : public KVCacheManagerWithTransfer {
 public:
  StagedRecvManager(size_t num_storages, size_t stride, int64_t num_blocks,
                    double timeout_s = 120.0)
      : KVCacheManagerWithTransfer(
            std::make_unique<DeviceBackedBase>(num_storages, stride,
                                               num_blocks),
            /*node_id=*/0, /*local_control_port=*/-1, /*max_blocks=*/0,
            /*num_slots=*/0, timeout_s) {}

  std::shared_ptr<ReshardReceiveSession> Session(uint64_t uuid) {
    absl::MutexLock lock(mu_);
    auto it = active_pool_reshard_recvs_.find(uuid);
    return it == active_pool_reshard_recvs_.end() ? nullptr : it->second;
  }
  std::shared_ptr<ReshardSendSession> SendSession(uint64_t uuid) {
    absl::MutexLock lock(mu_);
    auto it = active_pool_reshard_sends_.find(uuid);
    return it == active_pool_reshard_sends_.end() ? nullptr : it->second;
  }
  using KVCacheManagerWithTransfer::PoolReshardRegisterRecv;
};

constexpr int64_t kStagedStride = 64;
constexpr int64_t kStagedBlocks = 16;
// staging_blocks_per_request 2 x staging_leases 2: four slots per storage.
constexpr int64_t kStagedSlots = 4;
// GLM's layout in miniature: every pool sits in a storage of its own, the
// nope pools in storages 0-1, the rope pools in 2-3, the indexer pool in 4.
constexpr size_t kGlmStorages = 5;
const std::vector<std::vector<int32_t>> kGlmGroups = {{0, 1}, {2, 3}, {4}};
// Both destination pages of the receive, in every group.
const std::vector<int64_t> kGlmPages = {2, 5};
// One extent per page per pool on bounded staging.
constexpr size_t kGlmExtents = 10;
// Larger than any extent here, so each extent is one piece.
constexpr int64_t kPieceBytes = 1 << 20;

kv_cache::PoolSpec StagedPool(std::string tag, size_t storage_index) {
  kv_cache::PoolSpec pool = DensePool(std::move(tag), kStagedStride);
  pool.storage_index = storage_index;
  pool.num_blocks = kStagedBlocks;
  pool.staging_blocks_per_request = 2;
  return pool;
}

absl::Status RegisterGlmPools(StagedRecvManager& manager) {
  return manager.base()->RegisterPools(
      {StagedPool("mla.nope", 0), StagedPool("mla.nope", 1),
       StagedPool("mla.rope", 2), StagedPool("mla.rope", 3),
       StagedPool("dsa.idx", 4)},
      /*staging_leases=*/2);
}

// A receive of kGlmPages into every pool, one group per tag, with the given
// order rank per group.
StartTransferRequest GlmPlan(uint64_t uuid,
                             const std::vector<int32_t>& order_ranks) {
  StartTransferRequest plan;
  plan.set_uuid(uuid);
  plan.set_req_id("pool_reshard_req_" + std::to_string(uuid));
  plan.set_dst_mem_type(MEMORY_TYPE_HBM);
  plan.set_use_block_chunks(true);
  plan.set_parallelism(1);
  for (size_t pool_idx = 0; pool_idx < kGlmStorages; ++pool_idx) {
    plan.add_transfer_pool_indices(static_cast<int32_t>(pool_idx));
    plan.add_pool_dtype_tags("bf16");
  }
  for (size_t group_idx = 0; group_idx < kGlmGroups.size(); ++group_idx) {
    auto* group = plan.add_pool_groups();
    for (int32_t pool_idx : kGlmGroups[group_idx]) {
      group->add_pool_indices(pool_idx);
    }
    for (int64_t page : kGlmPages) {
      group->add_dst_device_block_ids(page);
      group->add_dst_expected_extent_bytes(kStagedStride);
      auto* entry = (*plan.mutable_shard_push_schedules())[0].add_entries();
      entry->set_dst_peer("127.0.0.1:1");
      entry->set_dst_shard_idx(0);
      entry->set_src_block_id(page);
      entry->set_dst_block_id(page);
      entry->set_src_offset_bytes(0);
      entry->set_dst_offset_bytes(0);
      entry->set_size_bytes(kStagedStride);
      entry->set_src_stride_bytes(0);
      entry->set_dst_stride_bytes(0);
      entry->set_count(1);
      entry->set_pool_group(static_cast<int32_t>(group_idx));
    }
    group->set_expected_pushes(1);
    group->set_order_rank(order_ranks[group_idx]);
  }
  return plan;
}

// The plan's local block ids: every group's pages, concatenated.
std::vector<int64_t> GlmChipBlocks() {
  std::vector<int64_t> blocks;
  for (size_t group_idx = 0; group_idx < kGlmGroups.size(); ++group_idx) {
    blocks.insert(blocks.end(), kGlmPages.begin(), kGlmPages.end());
  }
  return blocks;
}

std::vector<int64_t> FreeStagingSlots(StagedRecvManager& manager) {
  std::vector<int64_t> free_slots;
  for (const auto& storage : manager.base()->PoolStagingSummary()) {
    free_slots.push_back(storage.free_slots);
  }
  return free_slots;
}

// Records each paced pool-upload piece and lets the test complete it.
class FakePieces {
 public:
  struct Piece {
    size_t storage;
    int64_t device_offset;
    int64_t size;
    std::thread::id thread;
  };

  kv_cache::KVCacheManagerBase::PoolH2dPieceCopyFn Copier() {
    return [this](size_t storage, size_t /*shard_idx*/,
                  const uint8_t* /*src*/, int64_t device_offset,
                  int64_t size) {
      auto [promise, future] = xla::MakePromise();
      absl::MutexLock lock(mu_);
      issued_.push_back(
          Piece{storage, device_offset, size, std::this_thread::get_id()});
      promises_.push_back(std::move(promise));
      return std::move(future);
    };
  }

  // Waits until at least `n` pieces have been issued; false after 10 s.
  bool WaitIssued(size_t n) {
    absl::MutexLock lock(mu_);
    auto enough = [this, n]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return issued_.size() >= n;
    };
    return mu_.AwaitWithTimeout(absl::Condition(&enough), absl::Seconds(10));
  }

  // Completes the oldest issued piece not yet completed. Its completion, and
  // whatever the receive does on it, runs on this thread.
  void CompleteNext(absl::Status status = absl::OkStatus()) {
    std::optional<xla::Promise<>> promise;
    {
      absl::MutexLock lock(mu_);
      ASSERT_LT(completed_, promises_.size());
      promise = std::move(promises_[completed_]);
      promises_[completed_].reset();
      ++completed_;
    }
    if (status.ok()) {
      promise->Set();
    } else {
      promise->Set(status);
    }
  }

  std::vector<Piece> issued() {
    absl::MutexLock lock(mu_);
    return issued_;
  }
  size_t outstanding() {
    absl::MutexLock lock(mu_);
    return issued_.size() - completed_;
  }

 private:
  absl::Mutex mu_;
  std::vector<Piece> issued_ ABSL_GUARDED_BY(mu_);
  std::vector<std::optional<xla::Promise<>>> promises_ ABSL_GUARDED_BY(mu_);
  size_t completed_ ABSL_GUARDED_BY(mu_) = 0;
};

// Pieces dropped by a cancellation finish on the pacer's worker thread, so a
// failed or aborted receive becomes done asynchronously.
bool WaitDone(ReshardReceiveSession& session) {
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (!session.Done()) {
    if (absl::Now() > deadline) return false;
    absl::SleepFor(absl::Milliseconds(1));
  }
  return true;
}

// Gives the pacer's worker thread time to act; used only where the test
// checks that nothing more was issued.
void LetPacerRun() { absl::SleepFor(absl::Milliseconds(50)); }

void ReceiveEveryPool(ReshardReceiveSession& session,
                      KVCacheManagerWithTransfer& manager) {
  for (size_t pool_idx : {2, 3, 4, 0, 1}) {
    ASSERT_TRUE(session.OnPoolReceived(manager, pool_idx).ok());
  }
}

TEST(PoolReshardRecvTest, PacedUploadCopiesEachExtentOnceWithinTheWindow) {
  FakePieces pieces;
  // A window of one extent: one piece on the device at a time.
  raiden::RawDmaPacer pacer(
      {.max_inflight_bytes = kStagedStride, .chunk_bytes = kPieceBytes});
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(&pacer, pieces.Copier());

  auto mock_backend = std::make_unique<telemetry::MockMetricsBackend>();
  telemetry::MockMetricsBackend* raw_mock = mock_backend.get();
  // Each pool copy also records its own H2D timings.
  EXPECT_CALL(*raw_mock, ObserveHistogram(_, _, _))
      .Times(::testing::AnyNumber());
  EXPECT_CALL(*raw_mock,
              ObserveHistogram(telemetry::metric_names::kTransferDurationMs,
                               IsEmpty(), Ge(0.0)))
      .Times(1);
  telemetry::ScopedMetricsBackendReset scoped_metrics_reset(
      std::move(mock_backend));

  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4101, {0, 0, 0}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4101);
  ASSERT_NE(session, nullptr);
  ReceiveEveryPool(*session, manager);

  for (size_t i = 0; i < kGlmExtents; ++i) {
    ASSERT_TRUE(pieces.WaitIssued(i + 1));
    EXPECT_EQ(pieces.outstanding(), 1);
    EXPECT_FALSE(session->Done());
    // Every storage keeps the receive's two pages leased until the last
    // piece is done.
    EXPECT_THAT(FreeStagingSlots(manager), ElementsAre(2, 2, 2, 2, 2));
    pieces.CompleteNext();
  }
  ASSERT_TRUE(WaitDone(*session));
  EXPECT_TRUE(session->GetStatus().ok());

  // Each page of each pool once, issued by the pacer's thread.
  std::set<std::pair<size_t, int64_t>> copied;
  for (const FakePieces::Piece& piece : pieces.issued()) {
    EXPECT_EQ(piece.size, kStagedStride);
    EXPECT_NE(piece.thread, std::this_thread::get_id());
    EXPECT_TRUE(copied.emplace(piece.storage, piece.device_offset).second)
        << "storage " << piece.storage << " offset " << piece.device_offset;
  }
  std::set<std::pair<size_t, int64_t>> expected;
  for (size_t storage = 0; storage < kGlmStorages; ++storage) {
    for (int64_t page : kGlmPages) {
      expected.emplace(storage, page * kStagedStride);
    }
  }
  EXPECT_EQ(copied, expected);
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
  // The upload that settles the receive also retires its plan.
  EXPECT_FALSE(manager.base()->HasActivePlan(4101));
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(PoolReshardRecvTest, PacedUploadKeepsTheOrderBetweenTags) {
  FakePieces pieces;
  raiden::RawDmaPacer pacer(
      {.max_inflight_bytes = kPieceBytes, .chunk_bytes = kPieceBytes});
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(&pacer, pieces.Copier());
  // The ranks of an aliased layout: the first group, then the rest.
  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4102, {0, 1, 1}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4102);
  ASSERT_NE(session, nullptr);
  ReceiveEveryPool(*session, manager);

  // Only the two nope pools' pages go out, and nothing else until the last
  // of them is done.
  ASSERT_TRUE(pieces.WaitIssued(4));
  for (int completed = 0; completed < 3; ++completed) {
    LetPacerRun();
    ASSERT_EQ(pieces.issued().size(), 4);
    pieces.CompleteNext();
  }
  LetPacerRun();
  ASSERT_EQ(pieces.issued().size(), 4);
  // The last nope piece completes on a thread standing in for a PJRT
  // completion thread. Its completion submits the rope and indexer pools,
  // and none of their pieces is issued on that thread.
  std::thread::id completion_thread;
  std::thread completer([&pieces, &completion_thread]() {
    completion_thread = std::this_thread::get_id();
    pieces.CompleteNext();
  });
  completer.join();
  ASSERT_TRUE(pieces.WaitIssued(kGlmExtents));
  for (size_t i = 4; i < kGlmExtents; ++i) {
    pieces.CompleteNext();
  }
  ASSERT_TRUE(WaitDone(*session));
  EXPECT_TRUE(session->GetStatus().ok());
  std::vector<size_t> storages;
  for (const FakePieces::Piece& piece : pieces.issued()) {
    storages.push_back(piece.storage);
    EXPECT_NE(piece.thread, completion_thread);
    EXPECT_NE(piece.thread, std::this_thread::get_id());
  }
  EXPECT_THAT(std::vector<size_t>(storages.begin(), storages.begin() + 4),
              ::testing::UnorderedElementsAre(0, 0, 1, 1));
  EXPECT_THAT(std::vector<size_t>(storages.begin() + 4, storages.end()),
              ::testing::UnorderedElementsAre(2, 2, 3, 3, 4, 4));
}

// Pool 2 has one piece on the device and one queued, pools 3, 4, 0 and 1 are
// queued whole (a window of one extent).
TEST(PoolReshardRecvTest, UnregisteringAPacedReceiveDropsQueuedPieces) {
  FakePieces pieces;
  raiden::RawDmaPacer pacer(
      {.max_inflight_bytes = kStagedStride, .chunk_bytes = kPieceBytes});
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(&pacer, pieces.Copier());
  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4103, {0, 0, 0}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4103);
  ASSERT_NE(session, nullptr);
  ReceiveEveryPool(*session, manager);
  ASSERT_TRUE(pieces.WaitIssued(1));

  // Finishes the receive while holding the plan-lifecycle mutex, which the
  // settle path takes too.
  ASSERT_TRUE(manager.UnregisterActivePlan(4103).ok());
  LetPacerRun();
  EXPECT_FALSE(session->Done());
  EXPECT_EQ(pieces.issued().size(), 1);
  // The piece on the device keeps its lease and the plan.
  EXPECT_THAT(FreeStagingSlots(manager), ElementsAre(2, 2, 2, 2, 2));
  EXPECT_TRUE(manager.base()->HasActivePlan(4103));

  pieces.CompleteNext();
  ASSERT_TRUE(WaitDone(*session));
  EXPECT_EQ(session->GetStatus().code(), absl::StatusCode::kCancelled);
  EXPECT_EQ(session->GetStatus().message(), "receive plan unregistered");
  LetPacerRun();
  EXPECT_EQ(pieces.issued().size(), 1);
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
  EXPECT_FALSE(manager.base()->HasActivePlan(4103));
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(PoolReshardRecvTest, DeadlineSweepAbortsAPacedReceiveWithPiecesQueued) {
  FakePieces pieces;
  raiden::RawDmaPacer pacer(
      {.max_inflight_bytes = kStagedStride, .chunk_bytes = kPieceBytes});
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks,
                            /*timeout_s=*/0.5);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(&pacer, pieces.Copier());
  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4106, {0, 0, 0}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4106);
  ASSERT_NE(session, nullptr);
  ReceiveEveryPool(*session, manager);
  ASSERT_TRUE(pieces.WaitIssued(1));

  absl::SleepFor(absl::Milliseconds(700));
  // The sweep finishes the receive while holding the manager's mutex.
  CompleteReadResult swept = manager.CompleteReadWithDetails();
  EXPECT_THAT(swept.failed, IsEmpty());
  LetPacerRun();
  EXPECT_TRUE(session->IsDraining());
  EXPECT_FALSE(session->Done());
  EXPECT_EQ(pieces.issued().size(), 1);
  EXPECT_THAT(FreeStagingSlots(manager), ElementsAre(2, 2, 2, 2, 2));

  pieces.CompleteNext();
  ASSERT_TRUE(WaitDone(*session));
  EXPECT_EQ(session->GetStatus().code(), absl::StatusCode::kDeadlineExceeded);
  CompleteReadResult settled = manager.CompleteReadWithDetails();
  EXPECT_THAT(settled.failed, Contains("pool_reshard_req_4106"));
  LetPacerRun();
  EXPECT_EQ(pieces.issued().size(), 1);
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(PoolReshardRecvTest, FailedPacedPieceFailsTheReceiveAndDropsTheRest) {
  FakePieces pieces;
  raiden::RawDmaPacer pacer(
      {.max_inflight_bytes = kStagedStride, .chunk_bytes = kPieceBytes});
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(&pacer, pieces.Copier());
  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4104, {0, 0, 0}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4104);
  ASSERT_NE(session, nullptr);
  ReceiveEveryPool(*session, manager);
  ASSERT_TRUE(pieces.WaitIssued(1));

  pieces.CompleteNext(absl::InternalError("dma failed"));
  ASSERT_TRUE(WaitDone(*session));
  EXPECT_EQ(session->GetStatus().code(), absl::StatusCode::kInternal);
  EXPECT_EQ(session->GetStatus().message(), "dma failed");
  LetPacerRun();
  EXPECT_EQ(pieces.issued().size(), 1);
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
}

TEST(PoolReshardRecvTest, UnpacedUploadNeverReachesThePacer) {
  FakePieces pieces;
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolH2dPacerForTest(/*pacer=*/nullptr, pieces.Copier());
  ASSERT_TRUE(manager
                  .PoolReshardRegisterRecv(GlmPlan(4105, {0, 0, 0}),
                                           GlmChipBlocks())
                  .ok());
  std::shared_ptr<ReshardReceiveSession> session = manager.Session(4105);
  ASSERT_NE(session, nullptr);
  // Unpaced, each pool's copy is issued on the calling thread (a no-op here)
  // and the receive settles inline.
  ReceiveEveryPool(*session, manager);
  EXPECT_TRUE(session->Done());
  EXPECT_TRUE(session->GetStatus().ok());
  EXPECT_TRUE(pieces.issued().empty());
}


// ---- Sends whose staging lease queues ---------------------------------------

// A transfer that holds three of the four slots on every staged storage and
// never drains until the test releases it, so a send of kGlmPages (two
// slots a storage) does not fit.
constexpr uint64_t kStagingBlocker = 99;

void FillStagingButOneSlot(StagedRecvManager& manager) {
  for (size_t storage = 0; storage < kGlmStorages; ++storage) {
    ASSERT_TRUE(manager.base()
                    ->AcquirePoolStagingLease(kStagingBlocker, storage,
                                              std::vector<int64_t>{10, 11, 12},
                                              absl::Seconds(1))
                    .ok());
  }
}

bool WaitSendDone(ReshardSendSession& session) {
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (!session.Done()) {
    if (absl::Now() > deadline) return false;
    absl::SleepFor(absl::Milliseconds(1));
  }
  return true;
}

// The send is accepted at once instead of holding the caller (the worker
// RPC) while the leases ahead drain, and it goes on to stage and push once
// they do. No peer listens at the plan's destination, so the push fails;
// that failure comes after staging, and is not a staging failure.
TEST(PoolReshardSendTest, QueuedSendIsAcceptedAndResumesWhenStagingDrains) {
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolStagingWaitForTest(absl::Seconds(30), 1e9);
  FillStagingButOneSlot(manager);

  const absl::Time start = absl::Now();
  const absl::Status push =
      manager.PoolReshardPush(GlmPlan(4201, {0, 1, 2}), GlmChipBlocks());
  EXPECT_TRUE(push.ok()) << push;
  EXPECT_LT(absl::Now() - start, absl::Seconds(1));
  std::shared_ptr<ReshardSendSession> session = manager.SendSession(4201);
  ASSERT_NE(session, nullptr);
  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_FALSE(session->Done());
  EXPECT_THAT(FreeStagingSlots(manager), ElementsAre(1, 1, 1, 1, 1));

  manager.base()->ReleasePoolStagingLeases(kStagingBlocker);
  ASSERT_TRUE(WaitSendDone(*session));
  EXPECT_FALSE(session->GetStatus().ok());
  EXPECT_THAT(std::string(session->GetStatus().message()),
              ::testing::Not(::testing::HasSubstr("pool staging")))
      << session->GetStatus();
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
}

// A queued send past its deadline is failed by the sweep without ever
// holding a slot, and slots freed later go to nobody on its behalf.
TEST(PoolReshardSendTest, QueuedSendPastItsDeadlineFailsWithoutItsLease) {
  StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks,
                            /*timeout_s=*/0.2);
  ASSERT_TRUE(RegisterGlmPools(manager).ok());
  manager.base()->SetPoolStagingWaitForTest(absl::Seconds(30), 1e9);
  FillStagingButOneSlot(manager);
  ASSERT_TRUE(manager.PoolReshardPush(GlmPlan(4202, {0, 1, 2}), GlmChipBlocks())
                  .ok());
  absl::SleepFor(absl::Milliseconds(300));

  bool failed = false;
  const absl::Time deadline = absl::Now() + absl::Seconds(10);
  while (!failed && absl::Now() < deadline) {
    const auto [done_sending, done_recving, failed_recving] =
        manager.CompleteReadRaw();
    EXPECT_THAT(done_sending, IsEmpty());
    for (const std::string& req_id : failed_recving) {
      failed = failed || req_id == "pool_reshard_req_4202";
    }
    absl::SleepFor(absl::Milliseconds(5));
  }
  EXPECT_TRUE(failed);
  EXPECT_EQ(manager.SendSession(4202), nullptr);
  EXPECT_THAT(FreeStagingSlots(manager), ElementsAre(1, 1, 1, 1, 1));
  manager.base()->ReleasePoolStagingLeases(kStagingBlocker);
  EXPECT_THAT(FreeStagingSlots(manager),
              ElementsAre(kStagedSlots, kStagedSlots, kStagedSlots,
                          kStagedSlots, kStagedSlots));
}

// Tearing the manager down with a send queued ends the send instead of
// waiting on staging that never drains.
TEST(PoolReshardSendTest, ManagerStopsWithASendQueued) {
  std::shared_ptr<ReshardSendSession> session;
  {
    StagedRecvManager manager(kGlmStorages, kStagedStride, kStagedBlocks);
    ASSERT_TRUE(RegisterGlmPools(manager).ok());
    manager.base()->SetPoolStagingWaitForTest(absl::Seconds(30), 1e9);
    FillStagingButOneSlot(manager);
    ASSERT_TRUE(
        manager.PoolReshardPush(GlmPlan(4203, {0, 1, 2}), GlmChipBlocks())
            .ok());
    session = manager.SendSession(4203);
    ASSERT_NE(session, nullptr);
  }
  EXPECT_TRUE(session->Done());
  EXPECT_EQ(session->GetStatus().code(), absl::StatusCode::kCancelled);
}

}  // namespace
}  // namespace tpu_raiden
