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

#include "tpu_sync/core/reshard_send_session.h"

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tpu_sync/common/trace.h"
#include "tpu_sync/core/kv_cache_manager_with_transfer.h"
#include "tpu_sync/core/pool_reshard_send_slots.h"
#include "tpu_sync/core/raw_transfer_core.h"
#include "tpu_sync/core/utils.h"
#include "tpu_sync/kv_cache/kv_cache_manager_base.h"
#include "tpu_sync/kv_cache/pool_layout.h"
#include "tpu_sync/rpc/raiden_service.pb.h"
#include "tpu_sync/transport/block_transport.h"

namespace tpu_raiden {

absl::Status ReshardSendSession::ValidatePlan(
    const kv_cache::KVCacheManagerBase& base,
    const ::tpu_sync::rpc::StartTransferRequest& plan,
    absl::Span<const int64_t> src_block_ids) {
  ABSL_RETURN_IF_ERROR(
      ValidateCommonPoolReshardPlan(&base, plan, src_block_ids));
  ABSL_RETURN_IF_ERROR(ValidatePoolBlockBounds(&base, plan, src_block_ids));

  absl::flat_hash_set<int64_t> local_ids(src_block_ids.begin(),
                                         src_block_ids.end());
  for (const auto& [source_rank, schedule] : plan.shard_push_schedules()) {
    for (const auto& entry : schedule.entries()) {
      const int64_t local_id = entry.src_block_id();
      if (local_ids.find(local_id) == local_ids.end()) {
        return absl::InvalidArgumentError(
            absl::StrCat("source block id ", local_id,
                         " is absent from the local block-id list"));
      }
      const int64_t local_offset = entry.src_offset_bytes();
      const int64_t local_stride = entry.src_stride_bytes();
      const int32_t group_idx = entry.pool_group();
      for (int32_t encoded_pool_idx :
           plan.pool_groups(group_idx).pool_indices()) {
        const size_t pool_idx = static_cast<size_t>(encoded_pool_idx);
        const kv_cache::PoolSpec* spec = base.pool(pool_idx);
        if (!StridedSpanFitsRegions(local_offset, local_stride,
                                    entry.size_bytes(), entry.count(),
                                    spec->block_stride_bytes, spec->regions)) {
          return absl::InvalidArgumentError(absl::StrCat(
              "source span exceeds declared pool ", pool_idx,
              " live regions in block ", local_id, ": offset=", local_offset,
              " stride=", local_stride, " size=", entry.size_bytes(), " count=",
              entry.count(), " block_stride_bytes=", spec->block_stride_bytes));
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<ReshardSendSession>> ReshardSendSession::Create(
    kv_cache::KVCacheManagerBase* base,
    StagingBlockAllocator* absl_nullable staging_allocator,
    absl::Span<const int64_t> src_block_ids, int parallelism,
    std::chrono::steady_clock::time_point deadline,
    ::tpu_sync::rpc::StartTransferRequest plan) {
  if (staging_allocator == nullptr) {
    return absl::InvalidArgumentError("staging_allocator must not be null");
  }
  ABSL_RETURN_IF_ERROR(ValidatePlan(*base, plan, src_block_ids));
  // Device-only executor: without device attachments there are no bytes this
  // path could legitimately move; host-only managers fail closed with no
  // host-mode branch to mask device bugs.
  if (!base->has_device_buffers()) {
    return absl::FailedPreconditionError(
        "pool reshard push requires a device-attached manager; host-only "
        "managers are not supported");
  }
  if (parallelism <= 0) {
    return absl::InvalidArgumentError("parallelism must be positive");
  }
  auto schedule_it = plan.shard_push_schedules().find(0);
  if (schedule_it == plan.shard_push_schedules().end()) {
    if (plan.shard_push_schedules().size() != 1) {
      return absl::InvalidArgumentError(
          "sender plan must use local schedule key 0");
    }
    schedule_it = plan.shard_push_schedules().begin();
  }
  std::set<std::string> peers;
  for (const auto& entry : schedule_it->second.entries()) {
    peers.insert(entry.dst_peer());
  }
  if (peers.empty()) {
    return absl::InvalidArgumentError("sender plan contains no peers");
  }

  // One completion per (pool, peer-with-entries): with sharded destinations
  // a group may push each of its pools to a single peer, so pools x peers
  // would wait for completions that never come (tpu-sync follow-up on #744).
  const int remaining_pool_peer_pushes =
      static_cast<int>(CountPoolReshardSendSlots(plan, schedule_it->second));
  if (remaining_pool_peer_pushes <= 0) {
    return absl::InvalidArgumentError("sender plan schedules no pushes");
  }

  base->InitTransportServer();
  ABSL_RETURN_IF_ERROR(
      base->RegisterActivePlanDirect(plan.uuid(), plan, /*is_sender=*/true));

  std::string req_id = plan.req_id();
  const uint64_t uuid = plan.uuid();
  return std::shared_ptr<ReshardSendSession>(new ReshardSendSession(
      base, staging_allocator, std::move(req_id), uuid, parallelism,
      remaining_pool_peer_pushes, deadline, std::move(plan)));
}

ReshardSendSession::ReshardSendSession(
    kv_cache::KVCacheManagerBase* base,
    StagingBlockAllocator* staging_allocator, std::string req_id, uint64_t uuid,
    int parallelism, int remaining_pool_peer_pushes,
    std::chrono::steady_clock::time_point deadline,
    ::tpu_sync::rpc::StartTransferRequest plan)
    : base_(base),
      staging_allocator_(staging_allocator),
      req_id_(std::move(req_id)),
      uuid_(uuid),
      parallelism_(parallelism),
      deadline_(deadline),
      plan_(std::move(plan)),
      remaining_pool_peer_pushes_(remaining_pool_peer_pushes) {}

ReshardSendSession::~ReshardSendSession() {
  absl::MutexLock lock(mu_);
  ReleaseLeasesLocked();
}

namespace {

int EnvInt(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  int parsed = 0;
  if (!absl::SimpleAtoi(value, &parsed)) {
    LOG(WARNING) << name << "=" << value << " is not an integer; using "
                 << fallback;
    return fallback;
  }
  return parsed;
}

double MsBetween(absl::Time from, absl::Time to) {
  return absl::ToDoubleMilliseconds(to - from);
}

}  // namespace

const PoolReshardSenderOptions& PoolReshardSenderOptions::FromEnv() {
  static const PoolReshardSenderOptions* const options = [] {
    auto* o = new PoolReshardSenderOptions();
    o->lanes = std::max(1, EnvInt("TPU_RAIDEN_SENDER_LANES", 1));
    o->lease_first = EnvInt("TPU_RAIDEN_SENDER_LEASE_FIRST", 0) != 0;
    o->batch_issue = EnvInt("TPU_RAIDEN_SENDER_BATCH_ISSUE", 0) != 0;
    o->coalesce = EnvInt("TPU_RAIDEN_SENDER_COALESCE", 0) != 0;
    o->timing = EnvInt("TPU_RAIDEN_SENDER_TIMING", 0) != 0;
    LOG(INFO) << "Pool reshard sender: lanes=" << o->lanes
              << " lease_first=" << o->lease_first
              << " batch_issue=" << o->batch_issue
              << " coalesce=" << o->coalesce << " timing=" << o->timing;
    return o;
  }();
  return *options;
}

PoolReshardSenderLanes::PoolReshardSenderLanes(int lanes)
    : free_(std::max(1, lanes)) {}

void PoolReshardSenderLanes::Acquire() {
  absl::MutexLock lock(mu_);
  mu_.Await(absl::Condition(
      +[](int* free) { return *free > 0; }, &free_));
  --free_;
}

void PoolReshardSenderLanes::Release() {
  absl::MutexLock lock(mu_);
  ++free_;
}

PoolReshardSenderLaneHold::~PoolReshardSenderLaneHold() {
  if (held_) lanes_->Release();
}

absl::Duration PoolReshardSenderLaneHold::Acquire() {
  if (held_ || lanes_ == nullptr) return absl::ZeroDuration();
  const absl::Time start = absl::Now();
  lanes_->Acquire();
  held_ = true;
  return absl::Now() - start;
}

std::vector<kv_cache::KVCacheManagerBase::PoolBlockList>
ReshardSendSession::PoolBlockLists(
    absl::Span<const int64_t> src_block_ids) const {
  // Multi-tag plans scope each pool's staging and pushes to its group's
  // entries; the flat src_block_ids argument is the legacy single-tag
  // whole-plan block list.
  const auto pool_group_index = [this](size_t pool_idx) -> int {
    for (int group_idx = 0; group_idx < plan_.pool_groups_size(); ++group_idx) {
      const auto& indices = plan_.pool_groups(group_idx).pool_indices();
      if (std::find(indices.begin(), indices.end(),
                    static_cast<int32_t>(pool_idx)) != indices.end()) {
        return group_idx;
      }
    }
    return -1;
  };
  auto local_schedule_it = plan_.shard_push_schedules().find(0);
  if (local_schedule_it == plan_.shard_push_schedules().end() &&
      plan_.shard_push_schedules().size() == 1) {
    local_schedule_it = plan_.shard_push_schedules().begin();
  }
  // Group index -> the group's source blocks on this sender.
  std::map<int, std::vector<int64_t>> group_src_ids;
  std::vector<kv_cache::KVCacheManagerBase::PoolBlockList> pools;
  for (int32_t encoded_pool_idx : plan_.transfer_pool_indices()) {
    const size_t pool_idx = static_cast<size_t>(encoded_pool_idx);
    kv_cache::KVCacheManagerBase::PoolBlockList pool{pool_idx, {}};
    if (local_schedule_it != plan_.shard_push_schedules().end()) {
      const int group_idx = pool_group_index(pool_idx);
      auto cached = group_src_ids.find(group_idx);
      if (cached == group_src_ids.end()) {
        std::set<int64_t> ids;
        for (const auto& entry : local_schedule_it->second.entries()) {
          if (entry.pool_group() == group_idx) {
            ids.insert(static_cast<int64_t>(entry.src_block_id()));
          }
        }
        cached = group_src_ids
                     .emplace(group_idx,
                              std::vector<int64_t>(ids.begin(), ids.end()))
                     .first;
      }
      pool.block_ids = cached->second;
      if (pool.block_ids.empty()) {
        // This sender owns none of the group's bytes (e.g. a PCP rank whose
        // interleave slices all fall past a short prefix, or a state group
        // this sender routes to no destination): the pool produces no push
        // and CountPoolReshardSendSlots counted no slot for it. The
        // receiver's expected pushes count only senders with scheduled pairs.
        continue;
      }
    } else {
      pool.block_ids.assign(src_block_ids.begin(), src_block_ids.end());
    }
    pools.push_back(std::move(pool));
  }
  return pools;
}

absl::Status ReshardSendSession::LeasePool(
    const kv_cache::KVCacheManagerBase::PoolBlockList& pool, bool contiguous) {
  // Bounded host staging: lease one arena slot per source page of this
  // pool's storage for the transfer before staging its bytes (no-op on
  // full-mirror storages). Released in SettleLocked.
  const kv_cache::PoolSpec* pool_spec = base_->pool(pool.pool_idx);
  if (pool_spec == nullptr) return absl::OkStatus();
  return staging_allocator_->AcquirePoolStagingLease(
      uuid_, pool_spec->storage_index, pool.block_ids, contiguous);
}

absl::Status ReshardSendSession::IssuePool(
    KVCacheManagerWithTransfer& manager,
    const kv_cache::KVCacheManagerBase::PoolBlockList& pool) {
  const size_t pool_idx = pool.pool_idx;
  ABSL_ASSIGN_OR_RETURN(raiden::PjRtCopyFuture pool_future,
                        base_->D2hPoolBlocks(pool_idx, pool.block_ids,
                                             /*shard_idx=*/std::nullopt,
                                             uuid_));
  {
    absl::MutexLock lock(mu_);
    d2h_futures_.push_back(pool_future);
    ++in_flight_;
  }
  pool_future.OnReady(
      [self = shared_from_this(), &manager, pool_idx](auto status_or) {
        absl::Cleanup end_op = [self]() { self->EndOp(); };
        self->MarkD2hReady();
        if (!status_or.ok()) {
          self->RecordPushCompletion(manager, status_or.status());
          return;
        }
        self->StartPoolPush(manager, pool_idx);
      });
  return absl::OkStatus();
}

absl::Status ReshardSendSession::IssueBatched(
    KVCacheManagerWithTransfer& manager,
    std::vector<kv_cache::KVCacheManagerBase::PoolBlockList> pools,
    bool merge_adjacent) {
  int64_t copies = 0;
  ABSL_ASSIGN_OR_RETURN(
      raiden::PjRtCopyFuture future,
      base_->D2hPoolBlocksBatched(pools, uuid_, merge_adjacent, &copies));
  std::vector<size_t> pool_indices;
  pool_indices.reserve(pools.size());
  for (const auto& pool : pools) pool_indices.push_back(pool.pool_idx);
  {
    absl::MutexLock lock(mu_);
    d2h_futures_.push_back(future);
    ++in_flight_;
    timing_.copies = copies;
  }
  future.OnReady([self = shared_from_this(), &manager,
                  pool_indices = std::move(pool_indices)](auto status_or) {
    absl::Cleanup end_op = [self]() { self->EndOp(); };
    self->MarkD2hReady();
    if (!status_or.ok()) {
      self->RecordPushCompletion(manager, status_or.status());
      return;
    }
    for (size_t pool_idx : pool_indices) {
      self->StartPoolPush(manager, pool_idx);
    }
  });
  return absl::OkStatus();
}

void ReshardSendSession::MarkD2hReady() {
  absl::MutexLock lock(mu_);
  if (timing_.enabled) timing_.d2h_ready = absl::Now();
}

absl::Status ReshardSendSession::ExecutePush(
    KVCacheManagerWithTransfer& manager,
    absl::Span<const int64_t> src_block_ids) {
  PoolReshardSenderOptions options;
  return ExecutePush(manager, src_block_ids, options, /*lane=*/nullptr,
                     absl::Now(), absl::ZeroDuration());
}

absl::Status ReshardSendSession::ExecutePush(
    KVCacheManagerWithTransfer& manager,
    absl::Span<const int64_t> src_block_ids,
    const PoolReshardSenderOptions& options, PoolReshardSenderLaneHold* lane,
    absl::Time entry, absl::Duration lane_wait) {
  const absl::Time start = absl::Now();
  std::vector<kv_cache::KVCacheManagerBase::PoolBlockList> pools =
      PoolBlockLists(src_block_ids);
  {
    absl::MutexLock lock(mu_);
    ++in_flight_;
    manager_ = &manager;
    timing_.enabled = options.timing;
    timing_.start = entry;
    timing_.lane_wait_ms = absl::ToDoubleMilliseconds(lane_wait);
    timing_.create_ms = absl::ToDoubleMilliseconds(start - entry - lane_wait);
    timing_.pools = static_cast<int64_t>(pools.size());
    timing_.lanes = options.lanes;
    timing_.lease_first = options.lease_first;
    timing_.batch_issue = options.batch_issue;
    timing_.coalesce = options.coalesce;
    for (const auto& pool : pools) {
      timing_.fa_blocks =
          std::max(timing_.fa_blocks, static_cast<int64_t>(pool.block_ids.size()));
    }
  }
  const auto fail = [&](const absl::Status& status) {
    RecordPushCompletion(manager, status);
    EndOp();
    return status;
  };
  absl::Time leased = start;
  absl::Time issue_start = start;
  if (options.lease_first || options.batch_issue) {
    const bool contiguous = options.batch_issue && options.coalesce;
    for (const auto& pool : pools) {
      absl::Status status = LeasePool(pool, contiguous);
      if (!status.ok()) return fail(status);
    }
    leased = absl::Now();
    absl::Duration waited = lane != nullptr ? lane->Acquire() : absl::ZeroDuration();
    issue_start = absl::Now();
    if (options.batch_issue) {
      absl::Status status =
          IssueBatched(manager, std::move(pools), options.coalesce);
      if (!status.ok()) return fail(status);
    } else {
      for (const auto& pool : pools) {
        absl::Status status = IssuePool(manager, pool);
        if (!status.ok()) return fail(status);
      }
    }
    absl::MutexLock lock(mu_);
    timing_.lane_wait_ms += absl::ToDoubleMilliseconds(waited);
  } else {
    if (lane != nullptr) {
      absl::Duration waited = lane->Acquire();
      absl::MutexLock lock(mu_);
      timing_.lane_wait_ms += absl::ToDoubleMilliseconds(waited);
    }
    issue_start = absl::Now();
    absl::Duration lease_time = absl::ZeroDuration();
    for (const auto& pool : pools) {
      const absl::Time lease_start = absl::Now();
      absl::Status status = LeasePool(pool, /*contiguous=*/false);
      lease_time += absl::Now() - lease_start;
      if (!status.ok()) return fail(status);
      status = IssuePool(manager, pool);
      if (!status.ok()) return fail(status);
    }
    leased = start + lease_time;
    issue_start += lease_time;
  }
  {
    absl::MutexLock lock(mu_);
    timing_.lease_ms = MsBetween(start, leased);
    timing_.issue_ms = MsBetween(issue_start, absl::Now());
  }
  EndOp();
  return absl::OkStatus();
}

void ReshardSendSession::LogTimingLocked() {
  if (!timing_.enabled) return;
  const absl::Time now = absl::Now();
  const std::string line = absl::StrCat(
      "{\"event\": \"raiden_pool_reshard_sender_timing\", \"uuid\": ", uuid_,
      ", \"req_id\": \"", req_id_, "\", \"ok\": ", status_.ok() ? "true" : "false",
      ", \"blocks\": ", timing_.fa_blocks, ", \"pools\": ", timing_.pools,
      ", \"copies\": ", timing_.copies, ", \"lanes\": ", timing_.lanes,
      ", \"lease_first\": ", timing_.lease_first ? 1 : 0,
      ", \"batch_issue\": ", timing_.batch_issue ? 1 : 0,
      ", \"coalesce\": ", timing_.coalesce ? 1 : 0,
      ", \"lane_wait_ms\": ", timing_.lane_wait_ms,
      ", \"create_ms\": ", timing_.create_ms,
      ", \"lease_ms\": ", timing_.lease_ms,
      ", \"issue_ms\": ", timing_.issue_ms, ", \"d2h_done_ms\": ",
      timing_.d2h_ready == absl::Time() ? -1.0
                                        : MsBetween(timing_.start,
                                                    timing_.d2h_ready),
      ", \"settle_ms\": ", MsBetween(timing_.start, now), "}");
  std::fprintf(stderr, "%s\n", line.c_str());
  std::fflush(stderr);
}

void ReshardSendSession::StartPoolPush(KVCacheManagerWithTransfer& manager,
                                       size_t pool_idx) {
  RAIDEN_TRACE_FN("KVTransfer::StartPoolReshardPush", [&]() {
    return absl::StrCat("uuid=", uuid_, " pool=", pool_idx);
  });
  {
    absl::MutexLock lock(mu_);
    if (done_ || finalizing_) {
      return;
    }
  }

  auto schedule_it = plan_.shard_push_schedules().find(0);
  if (schedule_it == plan_.shard_push_schedules().end()) {
    schedule_it = plan_.shard_push_schedules().begin();
  }
  // A pool pushes only its own group's (src, dst) pairs.
  int pool_group_idx = -1;
  for (int group_idx = 0; group_idx < plan_.pool_groups_size(); ++group_idx) {
    const auto& indices = plan_.pool_groups(group_idx).pool_indices();
    if (std::find(indices.begin(), indices.end(),
                  static_cast<int32_t>(pool_idx)) != indices.end()) {
      pool_group_idx = group_idx;
      break;
    }
  }
  std::map<std::string, std::vector<std::pair<int, int>>> transfers_by_peer;
  std::map<std::string, std::set<std::pair<int, int>>> seen_by_peer;
  for (const auto& entry : schedule_it->second.entries()) {
    if (entry.pool_group() != pool_group_idx) {
      continue;
    }
    const std::pair<int, int> pair{static_cast<int>(entry.src_block_id()),
                                   static_cast<int>(entry.dst_block_id())};
    if (seen_by_peer[entry.dst_peer()].insert(pair).second) {
      transfers_by_peer[entry.dst_peer()].push_back(pair);
    }
  }

  transport::BlockTransport* transport_srv = base_->transport_server();
  if (transport_srv == nullptr) {
    RecordPushCompletion(manager, absl::FailedPreconditionError(
                                      "transport server is not running"));
    return;
  }

  {
    absl::MutexLock lock(mu_);
    if (done_ || finalizing_) {
      return;
    }
    in_flight_ += static_cast<int>(transfers_by_peer.size());
  }

  // The plan names this pool in the sender's own index space; the receiver
  // resolves the wire index against the destination's pool table.
  std::optional<int> wire_pool_idx;
  auto wire_it = plan_.wire_pool_indices().find(static_cast<int32_t>(pool_idx));
  if (wire_it != plan_.wire_pool_indices().end()) {
    wire_pool_idx = wire_it->second;
  }

  for (const auto& [peer, transfers] : transfers_by_peer) {
    std::vector<int> src_ids;
    std::vector<int> dst_ids;
    src_ids.reserve(transfers.size());
    dst_ids.reserve(transfers.size());
    for (const auto& [src_id, dst_id] : transfers) {
      src_ids.push_back(src_id);
      dst_ids.push_back(dst_id);
    }
    transport_srv->AsyncPush(
        {peer}, src_ids, dst_ids, parallelism_,
        transport::MajorOrder::kLayerMajor, uuid_, static_cast<int>(pool_idx),
        [self = shared_from_this(),
         &manager](absl::StatusOr<std::vector<int>> result) {
          absl::Cleanup end_op = [self]() { self->EndOp(); };
          self->RecordPushCompletion(
              manager, result.ok() ? absl::OkStatus() : result.status());
        },
        wire_pool_idx);
  }
}

void ReshardSendSession::RecordPushCompletion(
    KVCacheManagerWithTransfer& manager, const absl::Status& status) {
  RAIDEN_TRACE_FN("KVTransfer::FinishPoolReshardSend", [&]() {
    return absl::StrCat("uuid=", uuid_, " status=", status.code());
  });
  bool should_unregister = false;
  {
    absl::MutexLock lock(mu_);
    if (done_ || finalizing_) return;
    if (!status.ok()) {
      LOG(ERROR) << "Pool reshard send failed uuid=" << uuid_
                 << " req_id=" << req_id_ << ": " << status;
      if (status_.ok()) {
        status_ = status;
      }
      finalizing_ = true;
      should_unregister = !plan_unregistered_;
    } else if (--remaining_pool_peer_pushes_ == 0) {
      finalizing_ = true;
      should_unregister = !plan_unregistered_;
    }
    if (should_unregister) plan_unregistered_ = true;
  }
  if (!should_unregister) {
    return;
  }
  // All callers of RecordPushCompletion hold an active in_flight_ count and
  // invoke EndOp() after RecordPushCompletion returns, so |this| remains live
  // while UnregisterActivePlan runs outside |mu_|.
  if (manager.IsShuttingDown()) {
    return;
  }
  absl::Status unregister = manager.UnregisterActivePlan(uuid_);
  if (!unregister.ok() && !absl::IsNotFound(unregister)) {
    LOG(ERROR) << "Failed to unregister pool reshard sender plan " << uuid_
               << ": " << unregister;
    absl::MutexLock lock(mu_);
    if (status_.ok()) {
      status_ = unregister;
    }
  }
}

void ReshardSendSession::Finish(const absl::Status& status) {
  absl::MutexLock lock(mu_);
  if (!status.ok() && status_.ok()) {
    status_ = status;
  }
  if (done_ || finalizing_) return;
  finalizing_ = true;
  if (in_flight_ == 0) {
    SettleLocked();
  }
}

absl::Status ReshardSendSession::AwaitForDone() {
  absl::MutexLock lock(mu_);
  mu_.Await(absl::Condition(&done_));
  return status_;
}

void ReshardSendSession::EndOp() {
  // A send that was finished from outside (deadline sweep or cancellation)
  // while its pushes ran never reached RecordPushCompletion's unregister:
  // drop the plan here, on the last push's completion, rather than leaving
  // it to the next poll's sweep. The plan is dropped before this op is
  // counted out, so the session cannot settle -- and its manager cannot be
  // torn down -- while the unregister runs.
  KVCacheManagerWithTransfer* settle_manager = nullptr;
  {
    absl::MutexLock lock(mu_);
    if (in_flight_ == 1 && finalizing_ && !done_ && !plan_unregistered_ &&
        manager_ != nullptr && !manager_->IsShuttingDown()) {
      plan_unregistered_ = true;
      settle_manager = manager_;
    }
  }
  if (settle_manager != nullptr) {
    absl::Status unregister = settle_manager->UnregisterActivePlan(uuid_);
    if (!unregister.ok() && !absl::IsNotFound(unregister)) {
      LOG(ERROR) << "Failed to unregister pool reshard sender plan " << uuid_
                 << " on settle: " << unregister;
    }
  }
  absl::MutexLock lock(mu_);
  --in_flight_;
  if (finalizing_ && in_flight_ == 0 && !done_) {
    SettleLocked();
  }
}

void ReshardSendSession::ReleaseLeasesLocked() {
  if (leases_released_) return;
  leases_released_ = true;
  staging_allocator_->ReleasePoolStagingLeases(uuid_);
}

void ReshardSendSession::SettleLocked() {
  // Every push of every pool has completed (or the send failed): release the
  // host staging arena slots and mark done atomically under |mu_|.
  ReleaseLeasesLocked();
  done_ = true;
  LogTimingLocked();
}

}  // namespace tpu_raiden
