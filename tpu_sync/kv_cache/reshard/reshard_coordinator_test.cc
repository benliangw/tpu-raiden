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

#include "tpu_sync/kv_cache/reshard/reshard_coordinator.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "tpu_sync/common/raiden_id.h"
#include "tpu_sync/kv_cache/reshard/pool_reshard_planner.h"
#include "tpu_sync/rpc/raiden_service.pb.h"

namespace tpu_raiden {
namespace kv_cache {
namespace reshard {
namespace {

RaidenId Unit(const std::string& name) {
  return RaidenId{.job_name = "job",
                  .job_replica_id = name,
                  .data_name = "kv.fa",
                  .data_replica_idx = 0};
}

tpu_sync::rpc::PoolHostAddrsProto Addrs(uint64_t base,
                                        std::vector<int64_t> blocks) {
  tpu_sync::rpc::PoolHostAddrsProto pool;
  pool.add_host_base_addrs(base);
  pool.set_block_stride_bytes(64);
  pool.set_num_blocks(16);
  int64_t slot = 0;
  for (int64_t block : blocks) {
    (*pool.mutable_host_slot_by_block())[block] = slot++;
  }
  return pool;
}

ScheduleEntry Entry(const std::string& peer, int64_t dst_block, int group) {
  ScheduleEntry entry;
  entry.dst_peer = peer;
  entry.src_block_id = dst_block;
  entry.dst_block_id = dst_block;
  entry.size_bytes = 64;
  entry.pool_group = group;
  return entry;
}

// Two senders each pushing to their own receiver; group 0 (pools 0 and 1)
// carries blocks 10-12, group 1 (pool 2) one state block, and each receiver
// reports every pool with the slots of all four blocks it leased.
PoolReshardPlan TwoByTwoPlan() {
  PoolReshardPlan plan;
  plan.src_units = {Unit("src0"), Unit("src1")};
  plan.dst_units = {Unit("dst0"), Unit("dst1")};
  plan.dst_peers[Unit("dst0")] = "10.0.0.1:1";
  plan.dst_peers[Unit("dst1")] = "10.0.0.2:1";
  plan.src_schedule_keys[Unit("src0")] = 0;
  plan.src_schedule_keys[Unit("src1")] = 1;
  plan.uuid = 7;
  plan.req_id = "req";
  plan.transfer_pool_indices = {0, 1, 2};
  plan.pool_dtype_tags = {"fp8", "fp8", "bf16"};
  plan.pool_groups.resize(2);
  plan.pool_groups[0].pool_indices = {0, 1};
  plan.pool_groups[1].pool_indices = {2};
  for (int peer = 0; peer < 2; ++peer) {
    const std::string name = absl::StrCat("dst", peer);
    const std::string addr = plan.dst_peers[Unit(name)];
    std::vector<ScheduleEntry>& entries =
        plan.schedules[Unit(absl::StrCat("src", peer))];
    for (int64_t block : {10, 11, 12}) entries.push_back(Entry(addr, block, 0));
    entries.push_back(Entry(addr, 15, 1));
    tpu_sync::rpc::ReceiverAddrsProto& addrs = plan.receiver_addrs[Unit(name)];
    for (int32_t pool : {0, 1, 2}) {
      (*addrs.mutable_pools())[pool] =
          Addrs(1000 * (peer + 1), {10, 11, 12, 15});
    }
  }
  return plan;
}

TEST(BuildStartTransferForTargetTest, SenderCarriesOnlyItsPeersAndBlocks) {
  setenv("TPU_RAIDEN_SENDER_TRIM_ADDRS", "1", /*overwrite=*/1);
  const PoolReshardPlan plan = TwoByTwoPlan();
  const tpu_sync::rpc::StartTransferRequest request =
      BuildStartTransferForTarget(plan, Unit("src1"));
  ASSERT_EQ(request.receiver_addrs_size(), 1);
  const auto& pools = request.receiver_addrs().at("10.0.0.2:1").pools();
  ASSERT_EQ(pools.size(), 3u);
  for (int32_t pool : {0, 1}) {
    const auto& addrs = pools.at(pool);
    EXPECT_EQ(addrs.host_base_addrs(0), 2000u);
    EXPECT_EQ(addrs.block_stride_bytes(), 64);
    EXPECT_EQ(addrs.num_blocks(), 16);
    EXPECT_EQ(addrs.host_slot_by_block_size(), 3);
    EXPECT_EQ(addrs.host_slot_by_block().at(12), 2);
  }
  ASSERT_EQ(pools.at(2).host_slot_by_block_size(), 1);
  EXPECT_EQ(pools.at(2).host_slot_by_block().at(15), 3);

  // A receiver's own request is unchanged by the trim.
  const tpu_sync::rpc::StartTransferRequest arm =
      BuildStartTransferForTarget(plan, Unit("dst0"));
  EXPECT_EQ(arm.receiver_addrs_size(), 0);
}

}  // namespace
}  // namespace reshard
}  // namespace kv_cache
}  // namespace tpu_raiden
