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

#include "tpu_sync/kv_cache/reshard/reshard_service.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "tpu_sync/common/control_pipe/control_pipe_client.h"
#include "tpu_sync/common/control_pipe/control_pipe_types.h"
#include "tpu_sync/common/raiden_id.h"
#include "tpu_sync/kv_cache/reshard/declaration_types.h"
#include "tpu_sync/kv_cache/reshard/request_block_registry.h"
#include "tpu_sync/kv_cache/reshard/reshard_client.h"
#include "tpu_sync/kv_cache/reshard/reshard_control_pipe.h"
#include "tpu_sync/proto/control_pipe.pb.h"
#include "tpu_sync/rpc/controller_service.pb.h"
#include "tpu_sync/rpc/raiden_service.pb.h"

namespace tpu_raiden {
namespace kv_cache {
namespace reshard {
namespace {

using ::testing::HasSubstr;

RaidenId Unit(int rank) {
  RaidenId id;
  id.job_name = "prefill";
  id.job_replica_id = absl::StrCat(rank);
  id.data_name = "kv_cache";
  id.data_replica_idx = 0;
  return id;
}

RaidenId DstUnit(int idx = 0) {
  RaidenId id;
  id.job_name = "decode";
  id.job_replica_id = absl::StrCat(idx);
  id.data_name = "kv_cache";
  id.data_replica_idx = 0;
  return id;
}

// One pool, one region covering [0, live) of each block.
tpu_sync::rpc::PoolSpecProto MakePool(const std::string& tag, int64_t live,
                                      int64_t stride, int64_t num_blocks) {
  tpu_sync::rpc::PoolSpecProto pool;
  pool.set_tag(tag);
  pool.set_storage_index(0);
  pool.set_base_offset_bytes(0);
  pool.set_block_stride_bytes(stride);
  pool.set_num_blocks(num_blocks);
  pool.set_dtype_tag("uint8");
  auto* region = pool.add_regions();
  region->set_name("live");
  region->set_offset_bytes(0);
  region->set_stride_bytes(live);
  region->set_unit_bytes(live);
  region->set_num_units(1);
  region->set_units_per_stride(1);
  return pool;
}

// Captures worker payloads instead of dialing sockets.
class FakeTransport final : public ControlPipeClient {
 public:
  absl::StatusOr<control_pipe::proto::ControlResponseEnvelope> SendRaw(
      absl::string_view endpoint,
      const control_pipe::proto::ControlEnvelope& envelope,
      absl::Duration /*timeout*/) override {
    {
      absl::MutexLock lock(mu_);
      calls_.emplace_back(std::string(endpoint), envelope.payload());
    }
    control_pipe::proto::ControlResponseEnvelope resp_env;
    resp_env.set_request_id(envelope.request_id());
    resp_env.set_status_code(0);
    if (fail_addr_ == endpoint) {
      tpu_sync::rpc::ControlResponse failed;
      failed.set_success(false);
      failed.set_message("injected arm refusal");
      resp_env.set_payload(failed.SerializeAsString());
      return resp_env;
    }
    auto reply_it = replies_.find(std::string(endpoint));
    if (reply_it != replies_.end()) {
      resp_env.set_payload(reply_it->second.SerializeAsString());
      return resp_env;
    }
    tpu_sync::rpc::ControlResponse ok;
    ok.set_success(true);
    resp_env.set_payload(ok.SerializeAsString());
    return resp_env;
  }

  ControlPipeBackendType backend_type() const override {
    return ControlPipeBackendType::kTcp;
  }

  void FailFor(const std::string& addr) { fail_addr_ = addr; }

  absl::Mutex mu_;
  std::vector<std::pair<std::string, std::string>> calls_;
  std::string fail_addr_;
  // Reply returned for an endpoint instead of a bare success.
  std::map<std::string, tpu_sync::rpc::ControlResponse> replies_;
};

class ReshardStackTest : public ::testing::Test {
 protected:
  ReshardStackTest() {
    ReshardService::Options options;
    options.port = 0;
    options.client = &transport_;
    options.clock = [this]() { return now_; };
    service_ = std::make_unique<ReshardService>(options);
  }

  // Registers one decode unit. Destination idx 0 keeps the legacy
  // addresses (shard 10.0.0.2:9400, control 10.0.0.2:9600); siblings
  // stagger off them. Overrides support mismatch tests (registration is
  // replacement).
  void RegisterDstUnit(int idx, int num_src, int64_t live, int64_t stride,
                       int64_t num_blocks,
                       const std::string& fingerprint = "fp1",
                       const std::string& shard_override = "") {
    tpu_sync::rpc::ControlRequest req;
    req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(DstUnit(idx));
    reg->add_shards(shard_override.empty()
                        ? absl::StrCat("10.0.0.2:", 9400 + idx)
                        : shard_override);
    reg->set_control_plane_rpc_address(absl::StrCat("10.0.0.2:", 9600 + idx));
    *reg->add_pools() = MakePool("fa", live, stride, num_blocks);
    reg->set_layout_fingerprint(fingerprint);
    reg->set_page_tokens(4096);
    reg->set_transfer_parallelism(num_src);
    reg->set_transfer_rank(0);
    tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }

  // Registers rank units 0..7 plus the decode unit(s) through the framed
  // surface (byte-level, like the real facade would).
  void RegisterAllUnits(int num_src, int64_t live, int64_t stride,
                        int64_t num_blocks, int num_dst = 1) {
    for (int rank = 0; rank < num_src; ++rank) {
      tpu_sync::rpc::ControlRequest req;
      req.set_command(
          tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
      auto* reg = req.mutable_register_work_unit_request();
      *reg->mutable_unit() = RaidenIdToProto(Unit(rank));
      reg->add_shards(absl::StrCat("10.0.0.1:", 9000 + rank));
      reg->set_control_plane_rpc_address(
          absl::StrCat("10.0.0.1:", 9100 + 2 * rank));
      *reg->add_pools() = MakePool("fa", live, stride, num_blocks);
      reg->set_layout_fingerprint("fp1");
      reg->set_page_tokens(512);
      reg->set_transfer_parallelism(num_src);
      reg->set_transfer_rank(rank);
      tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
    for (int idx = 0; idx < num_dst; ++idx) {
      RegisterDstUnit(idx, num_src, live, stride, num_blocks);
    }
  }

  void RegisterSpans(int rank, const std::string& req_id, int64_t uuid,
                     int64_t live, int64_t src_block, int64_t dst_index,
                     int64_t dst_offset, int64_t size,
                     int32_t dst_space_version = 0) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(req_id);
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    block_req->add_block_ids(src_block);
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    entry->add_block_ids(src_block);
    auto* span = entry->add_spans();
    span->set_src_block_ordinal(0);
    span->set_src_offset_bytes(0);
    span->set_dst_block_index(dst_space_version == 0 ? dst_index : 0);
    span->set_dst_offset_bytes(dst_offset);
    span->set_size_bytes(size);
    span->set_count(1);
    entry->set_declared_bytes(size);
    entry->set_dst_space_version(dst_space_version);
    tpu_sync::rpc::ControllerResponse resp =
        service_->HandleControllerCommand(req);
    ASSERT_TRUE(resp.success()) << resp.message();
  }

  // One rank's v1 (request-global destination space) declaration with an
  // arbitrary span set over its own source blocks.
  struct GlobalSpan {
    int64_t src_ordinal;
    int64_t src_offset;
    int64_t dst_global_offset;
    int64_t size;
  };
  void RegisterGlobalSpans(int rank, const std::string& req_id, int64_t uuid,
                           const std::vector<int64_t>& src_blocks,
                           const std::vector<GlobalSpan>& spans) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(req_id);
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    for (int64_t block : src_blocks) {
      block_req->add_block_ids(block);
    }
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    for (int64_t block : src_blocks) {
      entry->add_block_ids(block);
    }
    int64_t declared = 0;
    for (const GlobalSpan& span : spans) {
      auto* out = entry->add_spans();
      out->set_src_block_ordinal(span.src_ordinal);
      out->set_src_offset_bytes(span.src_offset);
      out->set_dst_block_index(0);
      out->set_dst_offset_bytes(span.dst_global_offset);
      out->set_size_bytes(span.size);
      out->set_count(1);
      declared += span.size;
    }
    entry->set_declared_bytes(declared);
    entry->set_dst_space_version(1);
    tpu_sync::rpc::ControllerResponse resp =
        service_->HandleControllerCommand(req);
    ASSERT_TRUE(resp.success()) << resp.message();
  }

  // One rank's page-indexed "fa" declaration over one source block whose
  // spans are routed per destination unit (dst_unit_ordinal >= 0) or
  // replicated (ordinal -1 = absent on the wire). Returns the controller
  // response so callers can assert on refusals.
  struct RoutedSpan {
    int64_t src_offset;
    int64_t dst_index;
    int64_t dst_offset;
    int64_t size;
    int32_t dst_unit_ordinal;
  };
  tpu_sync::rpc::ControllerResponse RegisterRoutedSpans(
      int rank, const std::string& req_id, int64_t uuid, int64_t src_block,
      const std::vector<RoutedSpan>& spans) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(req_id);
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    block_req->add_block_ids(src_block);
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    entry->add_block_ids(src_block);
    int64_t declared = 0;
    for (const RoutedSpan& span : spans) {
      auto* out = entry->add_spans();
      out->set_src_block_ordinal(0);
      out->set_src_offset_bytes(span.src_offset);
      out->set_dst_block_index(span.dst_index);
      out->set_dst_offset_bytes(span.dst_offset);
      out->set_size_bytes(span.size);
      out->set_count(1);
      if (span.dst_unit_ordinal != -1) {
        out->set_dst_unit_ordinal(span.dst_unit_ordinal);
      }
      declared += span.size;
    }
    entry->set_declared_bytes(declared);
    entry->set_dst_space_version(0);
    return HandleController(req.SerializeAsString());
  }

  // One rank's request-global (v1) declaration of strided spans over one
  // source block: a head slice of `size` bytes repeated `count` times per
  // page, routed per destination unit.
  struct StridedSpan {
    int64_t src_offset;
    int64_t dst_global_offset;
    int64_t size;
    int64_t src_stride;
    int64_t dst_stride;
    int32_t count;
    int32_t dst_unit_ordinal;
  };
  tpu_sync::rpc::ControllerResponse RegisterStridedGlobalSpans(
      int rank, const std::string& req_id, int64_t uuid, int64_t src_block,
      const std::vector<StridedSpan>& spans) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(req_id);
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    block_req->add_block_ids(src_block);
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    entry->add_block_ids(src_block);
    int64_t declared = 0;
    for (const StridedSpan& span : spans) {
      auto* out = entry->add_spans();
      out->set_src_block_ordinal(0);
      out->set_src_offset_bytes(span.src_offset);
      out->set_dst_block_index(0);
      out->set_dst_offset_bytes(span.dst_global_offset);
      out->set_size_bytes(span.size);
      out->set_src_stride_bytes(span.src_stride);
      out->set_dst_stride_bytes(span.dst_stride);
      out->set_count(span.count);
      if (span.dst_unit_ordinal != -1) {
        out->set_dst_unit_ordinal(span.dst_unit_ordinal);
      }
      declared += span.size * span.count;
    }
    entry->set_declared_bytes(declared);
    entry->set_dst_space_version(1);
    return HandleController(req.SerializeAsString());
  }

  // One rank's request-global (v1) declaration of plain spans over several
  // source blocks, each routed to one destination unit: the head-replica
  // shape, where source replica r declares every page for destination
  // replica r.
  struct RoutedGlobalSpan {
    int64_t src_ordinal;
    int64_t src_offset;
    int64_t dst_global_offset;
    int64_t size;
    int32_t dst_unit_ordinal;
  };
  tpu_sync::rpc::ControllerResponse RegisterRoutedGlobalSpans(
      int rank, const std::string& req_id, int64_t uuid,
      const std::vector<int64_t>& src_blocks,
      const std::vector<RoutedGlobalSpan>& spans) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id(req_id);
    block_req->set_uuid(uuid);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    for (int64_t block : src_blocks) block_req->add_block_ids(block);
    auto* entry = block_req->add_pool_spans();
    entry->set_tag("fa");
    for (int64_t block : src_blocks) entry->add_block_ids(block);
    int64_t declared = 0;
    for (const RoutedGlobalSpan& span : spans) {
      auto* out = entry->add_spans();
      out->set_src_block_ordinal(span.src_ordinal);
      out->set_src_offset_bytes(span.src_offset);
      out->set_dst_block_index(0);
      out->set_dst_offset_bytes(span.dst_global_offset);
      out->set_size_bytes(span.size);
      out->set_count(1);
      if (span.dst_unit_ordinal != -1) {
        out->set_dst_unit_ordinal(span.dst_unit_ordinal);
      }
      declared += span.size;
    }
    entry->set_declared_bytes(declared);
    entry->set_dst_space_version(1);
    return HandleController(req.SerializeAsString());
  }

  // Two source replicas of one KV head (live 1024) feeding two destination
  // replicas of it (live 1024): replica r declares `pages` whole pages
  // (the last one `tail_bytes` long) from source blocks 10r+p, each routed
  // to destination replica r.
  void RegisterReplicaPair(const std::string& req_id, int64_t uuid,
                           int pages, int64_t tail_bytes = 1024) {
    RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                     /*num_blocks=*/64, /*num_dst=*/2);
    for (int rank = 0; rank < 2; ++rank) {
      std::vector<int64_t> src_blocks;
      std::vector<RoutedGlobalSpan> spans;
      for (int page = 0; page < pages; ++page) {
        src_blocks.push_back(10 * (rank + 1) + page);
        spans.push_back({page, 0, 1024 * page,
                         page == pages - 1 ? tail_bytes : 1024, rank});
      }
      ASSERT_TRUE(
          RegisterRoutedGlobalSpans(rank, req_id, uuid, src_blocks, spans)
              .success());
    }
  }

  // The arm sent to destination replica `idx` (control 10.0.0.2:<9600+idx>)
  // among the first `num_dst` transport calls.
  tpu_sync::rpc::StartTransferRequest ArmFor(int idx, int num_dst) {
    for (int i = 0; i < num_dst; ++i) {
      if (transport_.calls_[i].first != absl::StrCat("10.0.0.2:", 9600 + idx)) {
        continue;
      }
      tpu_sync::rpc::ControlRequest arm;
      EXPECT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
      return arm.start_transfer_request();
    }
    ADD_FAILURE() << "no arm for destination " << idx;
    return tpu_sync::rpc::StartTransferRequest();
  }

  // Head-split declarations for RegisterShardedPair(): a source page holds
  // four tokens of two 128-byte heads; destination unit d takes head d of
  // every token as one strided span per page.
  void RegisterHeadSplitPages(const std::string& req_id, int64_t uuid) {
    ASSERT_TRUE(RegisterStridedGlobalSpans(0, req_id, uuid, 3,
                                           {{0, 0, 128, 256, 128, 4, 0},
                                            {128, 0, 128, 256, 128, 4, 1}})
                    .success());
    ASSERT_TRUE(RegisterStridedGlobalSpans(1, req_id, uuid, 5,
                                           {{0, 512, 128, 256, 128, 4, 0},
                                            {128, 512, 128, 256, 128, 4, 1}})
                    .success());
  }

  // Two sources (live 1024) feeding two head-shard destinations (live 512):
  // the TP2 shape where each destination receives a different half of
  // every source block.
  void RegisterShardedPair() {
    RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                     /*num_blocks=*/16, /*num_dst=*/0);
    RegisterDstUnit(0, /*num_src=*/2, /*live=*/512, /*stride=*/512,
                    /*num_blocks=*/16);
    RegisterDstUnit(1, /*num_src=*/2, /*live=*/512, /*stride=*/512,
                    /*num_blocks=*/16);
  }

  // Pipeline-parallel on both sides: source rank r and destination stage r
  // each register only layer r's pool. Stage r's control address is
  // 10.0.0.2:<9600 + r>.
  static RaidenId PipelineStage(int stage) {
    RaidenId unit = DstUnit();
    unit.job_replica_id = absl::StrCat(unit.job_replica_id, "-rank", stage);
    return unit;
  }

  void RegisterPipelinedUnits(int num_stages) {
    for (int rank = 0; rank < num_stages; ++rank) {
      tpu_sync::rpc::ControlRequest req;
      req.set_command(
          tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
      auto* reg = req.mutable_register_work_unit_request();
      *reg->mutable_unit() = RaidenIdToProto(Unit(rank));
      reg->add_shards(absl::StrCat("10.0.0.1:", 9000 + rank));
      reg->set_control_plane_rpc_address(
          absl::StrCat("10.0.0.1:", 9100 + rank));
      *reg->add_pools() = MakePool(absl::StrCat("fa.l", rank), 1024, 1024, 16);
      reg->set_layout_fingerprint("fp1");
      reg->set_page_tokens(512);
      reg->set_transfer_parallelism(num_stages);
      reg->set_transfer_rank(rank);
      tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
    for (int stage = 0; stage < num_stages; ++stage) {
      tpu_sync::rpc::ControlRequest req;
      req.set_command(
          tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
      auto* reg = req.mutable_register_work_unit_request();
      *reg->mutable_unit() = RaidenIdToProto(PipelineStage(stage));
      reg->add_shards(absl::StrCat("10.0.0.2:", 9400 + stage));
      reg->set_control_plane_rpc_address(
          absl::StrCat("10.0.0.2:", 9600 + stage));
      *reg->add_pools() = MakePool(absl::StrCat("fa.l", stage), 1024, 1024, 16);
      reg->set_layout_fingerprint("fp1");
      reg->set_page_tokens(512);
      reg->set_transfer_parallelism(num_stages);
      reg->set_transfer_rank(stage);
      tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
  }

  // Every source rank registers one block of its layer's pool for the
  // request.
  void RegisterPipelinedSpans(const std::string& req_id, int64_t uuid,
                              int num_stages) {
    for (int rank = 0; rank < num_stages; ++rank) {
      tpu_sync::rpc::ControllerRequest req;
      req.set_command(
          tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
      auto* block_req = req.mutable_register_request_blocks_request();
      block_req->set_req_id(req_id);
      block_req->set_uuid(uuid);
      *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
      block_req->add_block_ids(3 + rank);
      auto* entry = block_req->add_pool_spans();
      entry->set_tag(absl::StrCat("fa.l", rank));
      entry->add_block_ids(3 + rank);
      auto* span = entry->add_spans();
      span->set_src_block_ordinal(0);
      span->set_src_offset_bytes(0);
      span->set_dst_block_index(0);
      span->set_dst_offset_bytes(0);
      span->set_size_bytes(1024);
      span->set_count(1);
      entry->set_declared_bytes(1024);
      entry->set_dst_space_version(1);
      tpu_sync::rpc::ControllerResponse resp =
          HandleController(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
  }

  // One destination stage plans the request against every source rank,
  // pulling its own layer into block 7.
  tpu_sync::rpc::ControllerResponse CoordinateStage(const std::string& req_id,
                                                    int64_t uuid,
                                                    int num_stages, int stage) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_COORDINATE_TRANSFER);
    auto* coord = req.mutable_coordinate_transfer_request();
    for (int rank = 0; rank < num_stages; ++rank) {
      *coord->add_src_units() = RaidenIdToProto(Unit(rank));
    }
    *coord->add_dst_units() = RaidenIdToProto(PipelineStage(stage));
    coord->set_uuid(uuid);
    coord->set_is_sender(true);
    coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
    coord->set_use_block_chunks(true);
    coord->set_req_id(req_id);
    coord->add_dst_device_block_ids(7);
    coord->add_transfer_pool_tags(absl::StrCat("fa.l", stage));
    coord->add_dst_block_counts(1);
    return HandleController(req.SerializeAsString());
  }

  tpu_sync::rpc::ControllerResponse CancelIfUnclaimed(const std::string& req_id,
                                                      int64_t uuid) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(tpu_sync::rpc::ControllerRequest::
                        COMMAND_CANCEL_REQUEST_BLOCKS_IF_UNCLAIMED);
    req.mutable_cancel_request_blocks_if_unclaimed_request()->set_req_id(
        req_id);
    req.mutable_cancel_request_blocks_if_unclaimed_request()->set_uuid(uuid);
    return HandleController(req.SerializeAsString());
  }

  std::vector<int> RequestBlockStatuses(const std::string& req_id,
                                        int64_t uuid) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_GET_REQUEST_BLOCK_STATUS);
    auto* key = req.mutable_get_request_block_status_request()->add_keys();
    key->set_req_id(req_id);
    key->set_uuid(uuid);
    tpu_sync::rpc::ControllerResponse resp =
        HandleController(req.SerializeAsString());
    EXPECT_TRUE(resp.success()) << resp.message();
    std::vector<int> statuses;
    for (int status : resp.get_request_block_status_response().statuses()) {
      statuses.push_back(status);
    }
    return statuses;
  }

  tpu_sync::rpc::ControlResponse Handle(const std::string& bytes) {
    tpu_sync::rpc::ControlResponse resp;
    resp.ParseFromString(service_->HandleFrame(bytes));
    return resp;
  }

  tpu_sync::rpc::ControllerResponse HandleController(const std::string& bytes) {
    tpu_sync::rpc::ControllerResponse resp;
    resp.ParseFromString(service_->HandleFrame(bytes));
    return resp;
  }

  tpu_sync::rpc::ControllerResponse Coordinate(
      const std::string& req_id, int64_t uuid, int num_src,
      std::vector<int64_t> dst_blocks, std::vector<int64_t> dst_skip = {},
      int num_dst = 1, int dst_replica_group_size = 1) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_COORDINATE_TRANSFER);
    auto* coord = req.mutable_coordinate_transfer_request();
    for (int rank = 0; rank < num_src; ++rank) {
      *coord->add_src_units() = RaidenIdToProto(Unit(rank));
    }
    for (int idx = 0; idx < num_dst; ++idx) {
      *coord->add_dst_units() = RaidenIdToProto(DstUnit(idx));
    }
    coord->set_uuid(uuid);
    coord->set_is_sender(true);
    coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
    coord->set_use_block_chunks(true);
    coord->set_req_id(req_id);
    for (int64_t block : dst_blocks) {
      coord->add_dst_device_block_ids(block);
    }
    coord->add_transfer_pool_tags("fa");
    for (int64_t skip : dst_skip) {
      coord->add_dst_skip_bytes(skip);
    }
    if (dst_replica_group_size > 1) {
      coord->set_dst_replica_group_size(dst_replica_group_size);
    }
    return HandleController(req.SerializeAsString());
  }

  FakeTransport transport_;
  double now_ = 1000.0;
  std::unique_ptr<ReshardService> service_;
};

// Pipeline-parallel producer under the unified tags: 8 TP1 stages each
// register their own layers' pools of `fa`, `gdn.conv.g0` and `gdn.ssm.g0`
// with dst_pool_ordinal, and 8 head-sharded destinations (TP8, two KV heads,
// four replicas per head) register the full model's pools. Qwen3.5-397B's
// layer map: full attention at layers 3, 7, ..., 59 (FA ordinals 0..14), the
// MTP draft layer after them (ordinal 15), gated delta net elsewhere (GDN
// ordinals 0..44 in layer order, shared by conv and ssm). Byte sizes are
// scaled: a source page holds both heads' K/V pairs of 5 kernel pages
// (kPair bytes each), a destination page one head's.
class PoolOrdinalTest : public ReshardStackTest {
 protected:
  static constexpr int kStages = 8;
  static constexpr int kDst = 8;
  static constexpr int64_t kPair = 64;
  static constexpr int64_t kKernelPages = 5;
  static constexpr int64_t kDstFaLive = kKernelPages * kPair;
  static constexpr int64_t kSrcFaLive = 2 * kDstFaLive;
  static constexpr int64_t kConvLive = 32;
  static constexpr int64_t kSsmLive = 64;
  static constexpr int64_t kBlocks = 512;
  static constexpr int kDstFaPools = 16;
  static constexpr int kDstGdnPools = 45;

  struct StageOrdinals {
    std::vector<int32_t> fa;
    std::vector<int32_t> gdn;
  };

  // The FA and GDN ordinals each stage of `partition` (layers per stage)
  // holds; the last stage also holds the MTP draft layer.
  static std::vector<StageOrdinals> Ordinals(const std::vector<int>& partition) {
    std::vector<StageOrdinals> out;
    int layer = 0;
    for (size_t stage = 0; stage < partition.size(); ++stage) {
      StageOrdinals ordinals;
      for (int i = 0; i < partition[stage]; ++i, ++layer) {
        if (layer % 4 == 3) {
          ordinals.fa.push_back(layer / 4);
        } else {
          ordinals.gdn.push_back(layer - (layer + 1) / 4);
        }
      }
      if (stage + 1 == partition.size()) ordinals.fa.push_back(15);
      out.push_back(std::move(ordinals));
    }
    return out;
  }

  static tpu_sync::rpc::PoolSpecProto OrdinalPool(const std::string& tag,
                                                  int64_t live,
                                                  int32_t ordinal) {
    tpu_sync::rpc::PoolSpecProto pool = MakePool(tag, live, live, kBlocks);
    if (ordinal >= 0) pool.set_dst_pool_ordinal(ordinal);
    return pool;
  }

  // Registers the stages of `stages` (ordinals per stage; an ordinal of -1
  // registers that pool without one) and the 8 destinations.
  void RegisterOrdinalUnits(const std::vector<StageOrdinals>& stages) {
    for (size_t stage = 0; stage < stages.size(); ++stage) {
      tpu_sync::rpc::ControlRequest req;
      req.set_command(
          tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
      auto* reg = req.mutable_register_work_unit_request();
      *reg->mutable_unit() = RaidenIdToProto(Unit(stage));
      reg->add_shards(absl::StrCat("10.0.0.1:", 9000 + stage));
      reg->set_control_plane_rpc_address(
          absl::StrCat("10.0.0.1:", 9100 + 2 * stage));
      for (int32_t ordinal : stages[stage].fa) {
        *reg->add_pools() = OrdinalPool("fa", kSrcFaLive, ordinal);
      }
      for (int32_t ordinal : stages[stage].gdn) {
        *reg->add_pools() =
            OrdinalPool("gdn.conv.g0", kDst * kConvLive, ordinal);
        *reg->add_pools() = OrdinalPool("gdn.ssm.g0", kDst * kSsmLive, ordinal);
      }
      reg->set_layout_fingerprint("fp1");
      reg->set_page_tokens(640);
      reg->set_transfer_parallelism(kStages);
      reg->set_transfer_rank(stage);
      tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
    for (int idx = 0; idx < kDst; ++idx) {
      tpu_sync::rpc::ControlRequest req;
      req.set_command(
          tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
      auto* reg = req.mutable_register_work_unit_request();
      *reg->mutable_unit() = RaidenIdToProto(DstUnit(idx));
      reg->add_shards(absl::StrCat("10.0.0.2:", 9400 + idx));
      reg->set_control_plane_rpc_address(absl::StrCat("10.0.0.2:", 9600 + idx));
      for (int i = 0; i < kDstFaPools; ++i) {
        *reg->add_pools() = OrdinalPool("fa", kDstFaLive, -1);
      }
      for (int i = 0; i < kDstGdnPools; ++i) {
        *reg->add_pools() = OrdinalPool("gdn.conv.g0", kConvLive, -1);
      }
      for (int i = 0; i < kDstGdnPools; ++i) {
        *reg->add_pools() = OrdinalPool("gdn.ssm.g0", kSsmLive, -1);
      }
      reg->set_layout_fingerprint("fp1");
      reg->set_page_tokens(640);
      reg->set_transfer_parallelism(kStages);
      reg->set_transfer_rank(0);
      tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
  }

  // Every stage declares `pages` request pages under `fa` (request-global,
  // 5 kernel-page spans per page per destination, destination d taking head
  // d / 4) and one state block per state tag (page-indexed, destination d
  // taking shard d), the same span sets for all of its pools of a tag.
  // `split_stage` reads each page from two source blocks (kernel pages 0-2
  // and 3-4).
  void RegisterOrdinalSpans(const std::string& req_id, int64_t uuid,
                            int stages, int pages, int split_stage = -1) {
    for (int stage = 0; stage < stages; ++stage) {
      tpu_sync::rpc::ControllerRequest req;
      req.set_command(
          tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
      auto* block_req = req.mutable_register_request_blocks_request();
      block_req->set_req_id(req_id);
      block_req->set_uuid(uuid);
      *block_req->mutable_unit() = RaidenIdToProto(Unit(stage));
      const bool split = stage == split_stage;
      const int src_blocks = split ? 2 * pages : pages;
      for (int block = 0; block < src_blocks; ++block) {
        block_req->add_block_ids(100 + block);
      }
      block_req->add_block_ids(400);
      block_req->add_block_ids(401);
      auto* fa = block_req->add_pool_spans();
      fa->set_tag("fa");
      for (int block = 0; block < src_blocks; ++block) {
        fa->add_block_ids(100 + block);
      }
      for (int page = 0; page < pages; ++page) {
        for (int kernel = 0; kernel < kKernelPages; ++kernel) {
          const int half = split && kernel >= 3 ? 1 : 0;
          for (int dst = 0; dst < kDst; ++dst) {
            auto* span = fa->add_spans();
            span->set_src_block_ordinal(split ? 2 * page + half : page);
            span->set_src_offset_bytes((kernel - 3 * half) * 2 * kPair +
                                       (dst / 4) * kPair);
            span->set_dst_block_index(0);
            span->set_dst_offset_bytes(page * kDstFaLive + kernel * kPair);
            span->set_size_bytes(kPair);
            span->set_count(1);
            span->set_dst_unit_ordinal(dst);
          }
        }
      }
      fa->set_declared_bytes(pages * kKernelPages * kDst * kPair);
      fa->set_dst_space_version(1);
      for (const auto& [tag, block, live] :
           {std::make_tuple(std::string("gdn.conv.g0"), 400, kConvLive),
            std::make_tuple(std::string("gdn.ssm.g0"), 401, kSsmLive)}) {
        auto* state = block_req->add_pool_spans();
        state->set_tag(tag);
        state->add_block_ids(block);
        for (int dst = 0; dst < kDst; ++dst) {
          auto* span = state->add_spans();
          span->set_src_block_ordinal(0);
          span->set_src_offset_bytes(dst * live);
          span->set_dst_block_index(0);
          span->set_dst_offset_bytes(0);
          span->set_size_bytes(live);
          span->set_count(1);
          span->set_dst_unit_ordinal(dst);
        }
        state->set_declared_bytes(kDst * live);
        state->set_dst_space_version(0);
      }
      tpu_sync::rpc::ControllerResponse resp =
          HandleController(req.SerializeAsString());
      ASSERT_TRUE(resp.success()) << resp.message();
    }
  }

  // Coordinates one pull of `fa_blocks` destination pages (after a clip of
  // `skip_pages` pages) plus one block per state tag.
  tpu_sync::rpc::ControllerResponse CoordinateUnified(
      const std::string& req_id, int64_t uuid, int stages, int fa_blocks,
      int skip_pages = 0, int replica_group_size = 1) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_COORDINATE_TRANSFER);
    auto* coord = req.mutable_coordinate_transfer_request();
    for (int stage = 0; stage < stages; ++stage) {
      *coord->add_src_units() = RaidenIdToProto(Unit(stage));
    }
    for (int idx = 0; idx < kDst; ++idx) {
      *coord->add_dst_units() = RaidenIdToProto(DstUnit(idx));
    }
    coord->set_uuid(uuid);
    coord->set_is_sender(true);
    coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
    coord->set_use_block_chunks(true);
    coord->set_req_id(req_id);
    for (int i = 0; i < fa_blocks; ++i) coord->add_dst_device_block_ids(10 + i);
    coord->add_dst_device_block_ids(300);
    coord->add_dst_device_block_ids(301);
    for (const char* tag : {"fa", "gdn.conv.g0", "gdn.ssm.g0"}) {
      coord->add_transfer_pool_tags(tag);
    }
    coord->add_dst_block_counts(fa_blocks);
    coord->add_dst_block_counts(1);
    coord->add_dst_block_counts(1);
    if (skip_pages > 0) {
      coord->add_dst_skip_bytes(skip_pages * kDstFaLive);
      coord->add_dst_skip_bytes(0);
      coord->add_dst_skip_bytes(0);
    }
    if (replica_group_size > 1) {
      coord->set_dst_replica_group_size(replica_group_size);
    }
    return HandleController(req.SerializeAsString());
  }

  // The request sent to `endpoint` among the transport's calls.
  tpu_sync::rpc::StartTransferRequest RequestTo(const std::string& endpoint) {
    for (const auto& [addr, payload] : transport_.calls_) {
      if (addr != endpoint) continue;
      tpu_sync::rpc::ControlRequest control;
      EXPECT_TRUE(control.ParseFromString(payload));
      return control.start_transfer_request();
    }
    ADD_FAILURE() << "no request to " << endpoint;
    return tpu_sync::rpc::StartTransferRequest();
  }

  // Checks every arm and every sender of a pull of `pages` pages over the
  // stages `stages`, `own_pages(d)` pages landing on destination d.
  void ExpectUnifiedPlan(const std::vector<StageOrdinals>& stages, int pages,
                         const std::function<int(int)>& own_pages,
                         int fa_entries_per_page_per_stage) {
    ASSERT_EQ(transport_.calls_.size(), static_cast<size_t>(kDst) + kStages);
    std::vector<int32_t> fa_ranks(kDstFaPools, -1);
    std::vector<int32_t> gdn_ranks(kDstGdnPools, -1);
    for (size_t stage = 0; stage < stages.size(); ++stage) {
      for (int32_t o : stages[stage].fa) fa_ranks[o] = stage;
      for (int32_t o : stages[stage].gdn) gdn_ranks[o] = stage;
    }
    for (int idx = 0; idx < kDst; ++idx) {
      SCOPED_TRACE(absl::StrCat("destination ", idx));
      const tpu_sync::rpc::StartTransferRequest arm =
          RequestTo(absl::StrCat("10.0.0.2:", 9600 + idx));
      EXPECT_FALSE(arm.is_sender());
      // One FA group of the pull's pages plus one block per state tag.
      EXPECT_EQ(arm.expected_block_count(), own_pages(idx) + 2);
      ASSERT_EQ(arm.pool_groups_size(), 3);
      const auto& fa = arm.pool_groups(0);
      ASSERT_EQ(fa.pool_indices_size(), kDstFaPools);
      ASSERT_EQ(fa.pool_source_ranks_size(), kDstFaPools);
      for (int k = 0; k < kDstFaPools; ++k) {
        EXPECT_EQ(fa.pool_indices(k), k);
        EXPECT_EQ(fa.pool_source_ranks(k), fa_ranks[k]) << "fa ordinal " << k;
      }
      EXPECT_EQ(fa.dst_device_block_ids_size(), own_pages(idx));
      // Each pool hears from its one stage: min(parallelism 8, pages).
      EXPECT_EQ(fa.expected_pushes(), std::min(8, own_pages(idx)));
      for (int g = 1; g < 3; ++g) {
        const auto& state = arm.pool_groups(g);
        ASSERT_EQ(state.pool_indices_size(), kDstGdnPools);
        ASSERT_EQ(state.pool_source_ranks_size(), kDstGdnPools);
        for (int k = 0; k < kDstGdnPools; ++k) {
          EXPECT_EQ(state.pool_indices(k),
                    kDstFaPools + (g - 1) * kDstGdnPools + k);
          EXPECT_EQ(state.pool_source_ranks(k), gdn_ranks[k])
              << "gdn ordinal " << k;
        }
        EXPECT_EQ(state.expected_pushes(), 1);
      }
      // Every stage's schedule: its pages for this destination, 5 entries
      // each, plus one entry per state tag.
      ASSERT_EQ(arm.shard_push_schedules_size(), kStages);
      for (const auto& [rank, schedule] : arm.shard_push_schedules()) {
        EXPECT_EQ(schedule.entries_size(),
                  own_pages(idx) * kKernelPages + 2)
            << "rank " << rank;
      }
    }
    for (size_t stage = 0; stage < stages.size(); ++stage) {
      SCOPED_TRACE(absl::StrCat("stage ", stage));
      const tpu_sync::rpc::StartTransferRequest send =
          RequestTo(absl::StrCat("10.0.0.1:", 9100 + 2 * stage));
      EXPECT_TRUE(send.is_sender());
      const auto& ordinals = stages[stage];
      const int local_pools =
          static_cast<int>(ordinals.fa.size() + 2 * ordinals.gdn.size());
      ASSERT_EQ(send.transfer_pool_indices_size(), local_pools);
      ASSERT_EQ(send.pool_groups_size(), 3);
      EXPECT_EQ(send.pool_groups(0).pool_indices_size(),
                static_cast<int>(ordinals.fa.size()));
      EXPECT_EQ(send.pool_groups(1).pool_indices_size(),
                static_cast<int>(ordinals.gdn.size()));
      EXPECT_EQ(send.pool_groups(0).pool_source_ranks_size(), 0);
      // Local pool -> the destination pool its ordinal names.
      ASSERT_EQ(send.wire_pool_indices_size(), local_pools);
      for (size_t j = 0; j < ordinals.fa.size(); ++j) {
        EXPECT_EQ(send.wire_pool_indices().at(static_cast<int32_t>(j)),
                  ordinals.fa[j]);
      }
      for (size_t j = 0; j < ordinals.gdn.size(); ++j) {
        const int32_t conv = static_cast<int32_t>(ordinals.fa.size() + 2 * j);
        EXPECT_EQ(send.wire_pool_indices().at(conv),
                  kDstFaPools + ordinals.gdn[j]);
        EXPECT_EQ(send.wire_pool_indices().at(conv + 1),
                  kDstFaPools + kDstGdnPools + ordinals.gdn[j]);
      }
      ASSERT_EQ(send.shard_push_schedules_size(), 1);
      EXPECT_EQ(send.shard_push_schedules().at(0).entries_size(),
                pages * fa_entries_per_page_per_stage + 2 * kDst);
    }
  }
};

TEST_F(PoolOrdinalTest, UnifiedTagsPairEachStagesPoolsByOrdinal) {
  // V3: partition 8,8,8,8,8,8,8,4; stage s holds fa [2s, 2s+1] (stage 7 fa
  // [14, 15]) and the GDN layers of its 8 (stage 7: 4) layers.
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  // V1: stage 0 is layers 0-7.
  EXPECT_EQ(stages[0].fa, std::vector<int32_t>({0, 1}));
  EXPECT_EQ(stages[0].gdn, std::vector<int32_t>({0, 1, 2, 3, 4, 5}));
  EXPECT_EQ(stages[7].fa, std::vector<int32_t>({14, 15}));
  EXPECT_EQ(stages[7].gdn, std::vector<int32_t>({42, 43, 44}));
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-uni", 90, kStages, /*pages=*/67);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-uni", 90, kStages, /*fa_blocks=*/67);
  ASSERT_TRUE(resp.success()) << resp.message();
  // 67 + 2 = 69 destination pages per pull; every stage sends each page to
  // all 8 destinations, 5 kernel pages each.
  ExpectUnifiedPlan(stages, 67, [](int) { return 67; },
                    kKernelPages * kDst);
}

TEST_F(PoolOrdinalTest, ThreeFaLastStageClaimsTheDraftLayer) {
  // V2: the default 60-layer partition 8,8,8,8,7,7,7,7; its last stage holds
  // layers 53-59 plus the MTP draft: fa [13, 14, 15] and GDN layers 53, 54,
  // 56, 57, 58 (ordinals 40-44).
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 7, 7, 7, 7});
  EXPECT_EQ(stages[7].fa, std::vector<int32_t>({13, 14, 15}));
  EXPECT_EQ(stages[7].gdn, std::vector<int32_t>({40, 41, 42, 43, 44}));
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-uni3", 91, kStages, /*pages=*/67);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-uni3", 91, kStages, /*fa_blocks=*/67);
  ASSERT_TRUE(resp.success()) << resp.message();
  ExpectUnifiedPlan(stages, 67, [](int) { return 67; },
                    kKernelPages * kDst);
}

TEST_F(PoolOrdinalTest, ClipAppliesPerStage) {
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-unic", 92, kStages, /*pages=*/67);
  // 37 locally cached pages: 30 land.
  tpu_sync::rpc::ControllerResponse resp = CoordinateUnified(
      "req-unic", 92, kStages, /*fa_blocks=*/30, /*skip_pages=*/37);
  ASSERT_TRUE(resp.success()) << resp.message();
  ExpectUnifiedPlan(stages, 30, [](int) { return 30; },
                    kKernelPages * kDst);
}

TEST_F(PoolOrdinalTest, HeadUniqueKeepsOnePagePerReplicaPerStage) {
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-unih", 93, kStages, /*pages=*/67);
  tpu_sync::rpc::ControllerResponse resp = CoordinateUnified(
      "req-unih", 93, kStages, /*fa_blocks=*/67, /*skip_pages=*/0,
      /*replica_group_size=*/4);
  ASSERT_TRUE(resp.success()) << resp.message();
  // Page p lands on replica p % 4 of each head group: 17, 17, 17, 16 pages;
  // each stage sends a page to 2 destinations (one per head), 5 entries each.
  ExpectUnifiedPlan(stages, 67, [](int idx) { return idx % 4 == 3 ? 16 : 17; },
                    kKernelPages * 2);
}

TEST_F(PoolOrdinalTest, HeadUniqueClipAppliesPerStage) {
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-unihc", 94, kStages, /*pages=*/67);
  tpu_sync::rpc::ControllerResponse resp = CoordinateUnified(
      "req-unihc", 94, kStages, /*fa_blocks=*/30, /*skip_pages=*/37,
      /*replica_group_size=*/4);
  ASSERT_TRUE(resp.success()) << resp.message();
  // 30 pages after the clip: replicas 0 and 1 land 8, replicas 2 and 3 land 7.
  ExpectUnifiedPlan(stages, 30, [](int idx) { return idx % 4 < 2 ? 8 : 7; },
                    kKernelPages * 2);
}

TEST_F(PoolOrdinalTest, DuplicateOrdinalNamesBothStages) {
  std::vector<StageOrdinals> stages = Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  stages[3].fa = {4, 5};
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-unid", 95, kStages, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-unid", 95, kStages, /*fa_blocks=*/4);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("Destination pool ordinal 4 of tag "
                                        "'fa' is claimed by both"));
  EXPECT_THAT(resp.message(), HasSubstr(PythonRepr(Unit(2))));
  EXPECT_THAT(resp.message(), HasSubstr(PythonRepr(Unit(3))));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(PoolOrdinalTest, UnclaimedPoolIsNamed) {
  std::vector<StageOrdinals> stages = Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  stages[7].fa = {14};
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-uniu", 96, kStages, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-uniu", 96, kStages, /*fa_blocks=*/4);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Destination pool 15 (ordinal 15) of tag 'fa' is "
                        "claimed by no source unit"));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(PoolOrdinalTest, ClaimingStagesMustAgreeOnStreamCount) {
  const std::vector<StageOrdinals> stages =
      Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  RegisterOrdinalUnits(stages);
  // 4 pages: stage 3 pairs 8 source blocks with each destination, the
  // others 4, so their pools would expect different push counts.
  RegisterOrdinalSpans("req-unis", 99, kStages, /*pages=*/4, /*split_stage=*/3);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-unis", 99, kStages, /*fa_blocks=*/4);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("in different stream counts: "));
  EXPECT_THAT(resp.message(), HasSubstr(absl::StrCat(PythonRepr(Unit(0)), " 4, ",
                                                     PythonRepr(Unit(3)), " 8")));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(PoolOrdinalTest, MixedOrdinalAndPositionalPairingFails) {
  std::vector<StageOrdinals> stages = Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  // Stage 1 registers its FA pools without ordinals.
  stages[1].fa = {-1, -1};
  RegisterOrdinalUnits(stages);
  RegisterOrdinalSpans("req-unim", 97, kStages, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      CoordinateUnified("req-unim", 97, kStages, /*fa_blocks=*/4);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("both by dst_pool_ordinal and by "
                                        "position"));
  EXPECT_TRUE(transport_.calls_.empty());

  // Within one unit, some pools with ordinals and some without.
  std::vector<StageOrdinals> half = Ordinals({8, 8, 8, 8, 8, 8, 8, 4});
  half[1].fa = {2, -1};
  RegisterOrdinalUnits(half);
  RegisterOrdinalSpans("req-unim2", 98, kStages, /*pages=*/4);
  resp = CoordinateUnified("req-unim2", 98, kStages, /*fa_blocks=*/4);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("mix dst_pool_ordinal and positional pairing"));
}

TEST(ReshardControlPipeTest, TcpBackendRoundTrip) {
  ReshardService::Options options;
  options.port = 0;
  options.backend_type = ControlPipeBackendType::kTcp;
  ReshardService service(options);
  ASSERT_TRUE(service.StartServer().ok());

  const std::string addr = absl::StrCat("127.0.0.1:", service.port());
  std::unique_ptr<ControlPipeClient> client =
      CreateReshardControlPipeClient(ControlPipeBackendType::kTcp);
  ReshardClient reshard_client(addr, client.get());

  RegisterWorkUnitArgs args;
  args.unit = Unit(0);
  args.shards = {"10.0.0.1:9000"};
  args.control_plane_rpc_address = "10.0.0.1:9100";
  ASSERT_TRUE(reshard_client.RegisterWorkUnit(args).ok());

  auto metadata = reshard_client.GetMetadata();
  ASSERT_TRUE(metadata.ok()) << metadata.status();
  EXPECT_EQ(metadata->size(), 1u);

  service.StopServer();
}

TEST(ReshardControlPipeTest, GrpcBackendEnvVarRoundTrip) {
  setenv("TPU_RAIDEN_CONTROL_PLANE_BACKEND", "grpc", 1);
  auto env_cleanup =
      absl::MakeCleanup([] { unsetenv("TPU_RAIDEN_CONTROL_PLANE_BACKEND"); });
  ReshardService::Options options;
  options.port = 0;
  ReshardService service(options);
  ASSERT_TRUE(service.StartServer().ok());

  const std::string addr = absl::StrCat("127.0.0.1:", service.port());
  ReshardClient reshard_client(addr);

  RegisterWorkUnitArgs args;
  args.unit = Unit(0);
  args.shards = {"10.0.0.1:9000"};
  args.control_plane_rpc_address = "10.0.0.1:9100";
  ASSERT_TRUE(reshard_client.RegisterWorkUnit(args).ok());

  auto metadata = reshard_client.GetMetadata();
  ASSERT_TRUE(metadata.ok()) << metadata.status();
  EXPECT_EQ(metadata->size(), 1u);

  service.StopServer();
}

TEST(ReshardControlPipeTest, ZmqBackendRoundTrip) {
  ReshardService::Options options;
  options.port = 0;
  options.backend_type = ControlPipeBackendType::kZmq;
  ReshardService service(options);
  ASSERT_TRUE(service.StartServer().ok());

  const std::string addr = absl::StrCat("127.0.0.1:", service.port());
  std::unique_ptr<ControlPipeClient> client =
      CreateReshardControlPipeClient(ControlPipeBackendType::kZmq);
  ReshardClient reshard_client(addr, client.get());

  RegisterWorkUnitArgs args;
  args.unit = Unit(0);
  args.shards = {"10.0.0.1:9000"};
  args.control_plane_rpc_address = "10.0.0.1:9100";
  ASSERT_TRUE(reshard_client.RegisterWorkUnit(args).ok());

  service.StopServer();
}

TEST_F(ReshardStackTest, FullPoolReshardFlowEmitsArmThenDispatch) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  // Rank 0 covers dst block 0 fully; rank 1 covers a prefix of block 1.
  RegisterSpans(0, "req-1", 42, 1024, /*src_block=*/3, /*dst_index=*/0,
                /*dst_offset=*/0, /*size=*/1024);
  RegisterSpans(1, "req-1", 42, 1024, /*src_block=*/5, /*dst_index=*/1,
                /*dst_offset=*/0, /*size=*/512);
  // The receiver reports its pool 0 addresses in the arm reply.
  tpu_sync::rpc::ControlResponse arm_reply;
  arm_reply.set_success(true);
  tpu_sync::rpc::PoolHostAddrsProto& reply_pool =
      (*arm_reply.mutable_receiver_pool_addrs())[0];
  reply_pool.add_host_base_addrs(uint64_t{0x7f00'0000'0000});
  reply_pool.set_block_stride_bytes(1024);
  reply_pool.set_num_blocks(16);
  transport_.replies_["10.0.0.2:9600"] = arm_reply;
  tpu_sync::rpc::ControllerResponse resp = Coordinate("req-1", 42, 2, {7, 9});
  ASSERT_TRUE(resp.success()) << resp.message();

  // Exactly 3 worker calls: 1 arm (decode control addr), 2 sender
  // dispatches; the arm strictly precedes both dispatches.
  ASSERT_EQ(transport_.calls_.size(), 3u);
  EXPECT_EQ(transport_.calls_[0].first, "10.0.0.2:9600");
  tpu_sync::rpc::ControlRequest arm;
  ASSERT_TRUE(arm.ParseFromString(transport_.calls_[0].second));
  EXPECT_FALSE(arm.start_transfer_request().is_sender());
  ASSERT_EQ(arm.start_transfer_request().pool_groups_size(), 1);
  const auto& group = arm.start_transfer_request().pool_groups(0);
  EXPECT_EQ(group.expected_pushes(), 2);
  ASSERT_EQ(group.dst_expected_extent_bytes_size(), 2);
  EXPECT_EQ(group.dst_expected_extent_bytes(0), 1024);
  EXPECT_EQ(group.dst_expected_extent_bytes(1), 512);
  // Receiver plan carries both source schedules keyed by ordinal.
  EXPECT_EQ(arm.start_transfer_request().shard_push_schedules_size(), 2);
  EXPECT_TRUE(arm.start_transfer_request().receiver_addrs().empty());

  for (int i = 1; i <= 2; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    EXPECT_TRUE(dispatch.start_transfer_request().is_sender());
    EXPECT_EQ(dispatch.start_transfer_request().shard_push_schedules_size(), 1);
    const auto& schedule =
        dispatch.start_transfer_request().shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 1);
    EXPECT_EQ(schedule.entries(0).dst_peer(), "10.0.0.2:9400");
    EXPECT_EQ(schedule.entries(0).count(), 1);
    // Senders get the receiver's pool addresses keyed by its data endpoint.
    const auto& receiver_addrs =
        dispatch.start_transfer_request().receiver_addrs();
    ASSERT_EQ(receiver_addrs.size(), 1);
    ASSERT_TRUE(receiver_addrs.contains("10.0.0.2:9400"));
    const auto& pools = receiver_addrs.at("10.0.0.2:9400").pools();
    ASSERT_TRUE(pools.contains(0));
    ASSERT_EQ(pools.at(0).host_base_addrs_size(), 1);
    EXPECT_EQ(pools.at(0).host_base_addrs(0), uint64_t{0x7f00'0000'0000});
    EXPECT_EQ(pools.at(0).block_stride_bytes(), 1024);
    EXPECT_EQ(pools.at(0).num_blocks(), 16);
  }

  // Status is COMPLETED once the synchronous coordination returns.
  tpu_sync::rpc::ControllerRequest status_req;
  status_req.set_command(
      tpu_sync::rpc::ControllerRequest::COMMAND_GET_TRANSFER_STATUS);
  status_req.mutable_get_transfer_status_request()->set_req_id("req-1");
  tpu_sync::rpc::ControllerResponse status_resp =
      HandleController(status_req.SerializeAsString());
  ASSERT_TRUE(status_resp.success());
  EXPECT_EQ(status_resp.get_transfer_status_response().status(),
            tpu_sync::rpc::GetTransferStatusResponse::STATUS_COMPLETED);
}

TEST_F(ReshardStackTest, GlobalSpaceSpansSplitAtPageBoundaries) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  // Rank 0 declares a v1 (request-global) span: 1024 bytes at global
  // offset 512 → the controller must split it at the 1024-byte page
  // boundary into [512,1024) of page 0 and [0,512) of page 1. Rank 1
  // fills page 0's [0,512) prefix in legacy page-indexed form.
  RegisterSpans(0, "req-2", 43, 1024, /*src_block=*/3, /*dst_index=*/0,
                /*dst_offset=*/512, /*size=*/1024, /*dst_space_version=*/1);
  RegisterSpans(1, "req-2", 43, 1024, /*src_block=*/5, /*dst_index=*/0,
                /*dst_offset=*/0, /*size=*/512);
  tpu_sync::rpc::ControllerResponse resp = Coordinate("req-2", 43, 2, {7, 9});
  ASSERT_TRUE(resp.success()) << resp.message();
  ASSERT_EQ(transport_.calls_.size(), 3u);
  tpu_sync::rpc::ControlRequest arm;
  ASSERT_TRUE(arm.ParseFromString(transport_.calls_[0].second));
  const auto& group = arm.start_transfer_request().pool_groups(0);
  ASSERT_EQ(group.dst_expected_extent_bytes_size(), 2);
  EXPECT_EQ(group.dst_expected_extent_bytes(0), 1024);
  EXPECT_EQ(group.dst_expected_extent_bytes(1), 512);
  // Rank 0's dispatch carries the two split entries (page 0 tail, page 1
  // prefix), in (dst_block_index, dst_offset) order. Sender dispatch is
  // parallel, so select rank 0's payload by its control address.
  tpu_sync::rpc::ControlRequest rank0;
  bool found_rank0 = false;
  for (size_t i = 1; i < transport_.calls_.size(); ++i) {
    if (transport_.calls_[i].first == "10.0.0.1:9100") {
      ASSERT_TRUE(rank0.ParseFromString(transport_.calls_[i].second));
      found_rank0 = true;
    }
  }
  ASSERT_TRUE(found_rank0);
  const auto& schedule =
      rank0.start_transfer_request().shard_push_schedules().at(0);
  ASSERT_EQ(schedule.entries_size(), 2);
  EXPECT_EQ(schedule.entries(0).dst_block_id(), 7);
  EXPECT_EQ(schedule.entries(0).dst_offset_bytes(), 512);
  EXPECT_EQ(schedule.entries(0).size_bytes(), 512);
  EXPECT_EQ(schedule.entries(1).dst_block_id(), 9);
  EXPECT_EQ(schedule.entries(1).dst_offset_bytes(), 0);
  EXPECT_EQ(schedule.entries(1).size_bytes(), 512);
}

TEST_F(ReshardStackTest, ClipDropsTrimsAndRebasesGlobalSpans) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  // Full global space is [0, 2048): rank 1 owns [0,512) and [1536,2048),
  // rank 0 owns the straddling middle [512,1536). A one-page clip
  // (dst_skip_bytes=1024) must drop rank 1's first span entirely, trim
  // rank 0's span to [1024,1536), and re-base survivors onto the single
  // suffix destination page.
  RegisterGlobalSpans(0, "req-clip", 50, {3},
                      {{/*src_ordinal=*/0, /*src_offset=*/0,
                        /*dst_global_offset=*/512, /*size=*/1024}});
  RegisterGlobalSpans(1, "req-clip", 50, {5, 6},
                      {{0, 0, /*dst_global_offset=*/0, 512},
                       {1, 0, /*dst_global_offset=*/1536, 512}});
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-clip", 50, 2, {9}, /*dst_skip=*/{1024});
  ASSERT_TRUE(resp.success()) << resp.message();

  ASSERT_EQ(transport_.calls_.size(), 3u);
  tpu_sync::rpc::ControlRequest arm;
  ASSERT_TRUE(arm.ParseFromString(transport_.calls_[0].second));
  const auto& group = arm.start_transfer_request().pool_groups(0);
  EXPECT_EQ(group.expected_pushes(), 2);
  ASSERT_EQ(group.dst_expected_extent_bytes_size(), 1);
  EXPECT_EQ(group.dst_expected_extent_bytes(0), 1024);

  bool found_rank0 = false;
  bool found_rank1 = false;
  for (size_t i = 1; i < transport_.calls_.size(); ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& schedule =
        dispatch.start_transfer_request().shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 1);
    const auto& entry = schedule.entries(0);
    if (transport_.calls_[i].first == "10.0.0.1:9100") {
      // Rank 0's trimmed straddler: source advanced past the clipped 512
      // bytes, destination re-based to the suffix page's origin.
      found_rank0 = true;
      EXPECT_EQ(entry.src_block_id(), 3);
      EXPECT_EQ(entry.src_offset_bytes(), 512);
      EXPECT_EQ(entry.dst_block_id(), 9);
      EXPECT_EQ(entry.dst_offset_bytes(), 0);
      EXPECT_EQ(entry.size_bytes(), 512);
    } else if (transport_.calls_[i].first == "10.0.0.1:9102") {
      // Rank 1's surviving tail span, from its second source block.
      found_rank1 = true;
      EXPECT_EQ(entry.src_block_id(), 6);
      EXPECT_EQ(entry.src_offset_bytes(), 0);
      EXPECT_EQ(entry.dst_block_id(), 9);
      EXPECT_EQ(entry.dst_offset_bytes(), 512);
      EXPECT_EQ(entry.size_bytes(), 512);
    }
  }
  EXPECT_TRUE(found_rank0);
  EXPECT_TRUE(found_rank1);
}

TEST_F(ReshardStackTest, ClipValidationFailsClosed) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  RegisterGlobalSpans(0, "req-clipv", 52, {3},
                      {{0, 0, /*dst_global_offset=*/0, 1024}});

  // Not a page multiple: rejected before any claim.
  tpu_sync::rpc::ControllerResponse unaligned =
      Coordinate("req-clipv", 52, 1, {9}, /*dst_skip=*/{512});
  EXPECT_FALSE(unaligned.success());
  EXPECT_NE(unaligned.message().find("whole multiple"), std::string::npos)
      << unaligned.message();

  // Wrong arity: one tag, two skips.
  tpu_sync::rpc::ControllerResponse arity =
      Coordinate("req-clipv", 52, 1, {9}, /*dst_skip=*/{1024, 0});
  EXPECT_FALSE(arity.success());
  EXPECT_NE(arity.message().find("align 1:1"), std::string::npos)
      << arity.message();

  // Clip covering the whole declared extent: a full local hit must never
  // reach the planner.
  tpu_sync::rpc::ControllerResponse whole =
      Coordinate("req-clipv", 52, 1, {9}, /*dst_skip=*/{1024});
  EXPECT_FALSE(whole.success());
  EXPECT_NE(whole.message().find("removes the entire tag"), std::string::npos)
      << whole.message();

  // The registration survives the failed attempts (claims abandoned),
  // and an explicit zero clip on the wire is accepted as "no clip".
  tpu_sync::rpc::ControllerResponse ok =
      Coordinate("req-clipv", 52, 1, {9}, /*dst_skip=*/{0});
  EXPECT_TRUE(ok.success()) << ok.message();
}

TEST_F(ReshardStackTest, ClipRejectsPageIndexedDeclarations) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  // v0 (page-indexed) declaration: a nonzero clip has no defined meaning.
  RegisterSpans(0, "req-clipv0", 53, 1024, /*src_block=*/3, /*dst_index=*/0,
                /*dst_offset=*/0, /*size=*/1024);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-clipv0", 53, 1, {9}, /*dst_skip=*/{1024});
  EXPECT_FALSE(resp.success());
  EXPECT_NE(resp.message().find("destination-page-agnostic"),
            std::string::npos)
      << resp.message();
}

TEST_F(ReshardStackTest, MissingRegistrationKeepsContractString) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  tpu_sync::rpc::ControllerResponse resp = Coordinate("req-3", 44, 1, {7});
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Missing producer block registration for "
                        "req_id=req-3, uuid=44, unit=RaidenId(job_name="
                        "'prefill', job_replica_id='0', data_name="
                        "'kv_cache', data_replica_idx=0)"));
}

TEST_F(ReshardStackTest, ArmFailureAbandonsClaimAndSkipsSenders) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  RegisterSpans(0, "req-4", 45, 1024, 3, 0, 0, 1024);
  transport_.FailFor("10.0.0.2:9600");
  tpu_sync::rpc::ControllerResponse resp = Coordinate("req-4", 45, 1, {7});
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("injected arm refusal"));
  // Only the arm call went out; no sender was contacted.
  ASSERT_EQ(transport_.calls_.size(), 1u);
  // The claim was abandoned: a fresh coordination succeeds end-to-end.
  transport_.FailFor("");
  transport_.calls_.clear();
  tpu_sync::rpc::ControllerResponse retry = Coordinate("req-4", 45, 1, {7});
  ASSERT_TRUE(retry.success()) << retry.message();
  EXPECT_EQ(transport_.calls_.size(), 2u);
}

TEST_F(ReshardStackTest, CancelTombstoneBlocksLateRegistration) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  tpu_sync::rpc::ControllerRequest cancel_req;
  cancel_req.set_command(tpu_sync::rpc::ControllerRequest::
                             COMMAND_CANCEL_REQUEST_BLOCKS_IF_UNCLAIMED);
  cancel_req.mutable_cancel_request_blocks_if_unclaimed_request()->set_req_id(
      "req-5");
  cancel_req.mutable_cancel_request_blocks_if_unclaimed_request()->set_uuid(46);
  tpu_sync::rpc::ControllerResponse cancel_resp =
      HandleController(cancel_req.SerializeAsString());
  ASSERT_TRUE(cancel_resp.success());
  EXPECT_EQ(cancel_resp.response_data(), "true");

  tpu_sync::rpc::ControllerRequest req;
  req.set_command(
      tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
  auto* block_req = req.mutable_register_request_blocks_request();
  block_req->set_req_id("req-5");
  block_req->set_uuid(46);
  *block_req->mutable_unit() = RaidenIdToProto(Unit(0));
  block_req->add_block_ids(3);
  tpu_sync::rpc::ControllerResponse resp =
      HandleController(req.SerializeAsString());
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Request block registration was cancelled for "
                        "req_id=req-5, uuid=46"));
}

TEST_F(ReshardStackTest, RequestBlockStatusProbeTracksLifecycle) {
  using ProtoStatus = tpu_sync::rpc::GetRequestBlockStatusResponse;
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  auto probe = [&](std::vector<std::pair<std::string, int64_t>> keys) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_GET_REQUEST_BLOCK_STATUS);
    for (const auto& [req_id, uuid] : keys) {
      auto* key = req.mutable_get_request_block_status_request()->add_keys();
      key->set_req_id(req_id);
      key->set_uuid(uuid);
    }
    tpu_sync::rpc::ControllerResponse resp =
        HandleController(req.SerializeAsString());
    EXPECT_TRUE(resp.success()) << resp.message();
    std::vector<int> statuses;
    for (int status : resp.get_request_block_status_response().statuses()) {
      statuses.push_back(status);
    }
    return statuses;
  };
  auto cancel = [&](const std::string& req_id, int64_t uuid) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(tpu_sync::rpc::ControllerRequest::
                        COMMAND_CANCEL_REQUEST_BLOCKS_IF_UNCLAIMED);
    req.mutable_cancel_request_blocks_if_unclaimed_request()->set_req_id(
        req_id);
    req.mutable_cancel_request_blocks_if_unclaimed_request()->set_uuid(uuid);
    return HandleController(req.SerializeAsString());
  };

  // Never registered.
  EXPECT_EQ(probe({{"req-s", 60}}),
            std::vector<int>{ProtoStatus::STATUS_UNKNOWN});

  // Registered (one rank is enough) and unclaimed.
  RegisterSpans(0, "req-s", 60, 1024, 3, 0, 0, 1024);
  EXPECT_EQ(probe({{"req-s", 60}}),
            std::vector<int>{ProtoStatus::STATUS_REGISTERED});

  // The consumer's release-only cancel: the row is gone, the tombstone
  // reports it — this is what the producer worker polls for.
  tpu_sync::rpc::ControllerResponse cancel_resp = cancel("req-s", 60);
  ASSERT_TRUE(cancel_resp.success());
  EXPECT_EQ(cancel_resp.response_data(), "true");
  EXPECT_EQ(probe({{"req-s", 60}}),
            std::vector<int>{ProtoStatus::STATUS_CANCELLED});

  // Claimed registrations refuse cancellation and read as claimed; the
  // batch keeps key order.
  RegisterSpans(0, "req-c", 61, 1024, 5, 0, 0, 1024);
  RegisterSpans(1, "req-c", 61, 1024, 7, 1, 0, 512);
  ASSERT_TRUE(Coordinate("req-c", 61, 2, {7, 9}).success());
  EXPECT_EQ(probe({{"req-c", 61}, {"req-s", 60}, {"req-none", 1}}),
            (std::vector<int>{ProtoStatus::STATUS_CLAIMED,
                              ProtoStatus::STATUS_CANCELLED,
                              ProtoStatus::STATUS_UNKNOWN}));
  EXPECT_EQ(cancel("req-c", 61).response_data(), "false");

  // Tombstones lapse with the TTL and read as unknown.
  now_ += 601.0;
  EXPECT_EQ(probe({{"req-s", 60}}),
            std::vector<int>{ProtoStatus::STATUS_UNKNOWN});
}

TEST_F(ReshardStackTest, CompletionVotesRetireAfterClaim) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  RegisterSpans(0, "req-6", 47, 1024, 3, 0, 0, 1024);
  RegisterSpans(1, "req-6", 47, 1024, 5, 1, 0, 512);
  ASSERT_TRUE(Coordinate("req-6", 47, 2, {7, 9}).success());

  auto complete = [&](int rank) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_COMPLETE_REQUEST_BLOCKS);
    auto* complete_req = req.mutable_complete_request_blocks_request();
    complete_req->set_req_id("req-6");
    complete_req->set_uuid(47);
    *complete_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    return HandleController(req.SerializeAsString());
  };
  tpu_sync::rpc::ControllerResponse first = complete(0);
  ASSERT_TRUE(first.success());
  EXPECT_EQ(first.response_data(), "0");
  tpu_sync::rpc::ControllerResponse second = complete(1);
  ASSERT_TRUE(second.success());
  EXPECT_EQ(second.response_data(), "2");  // both rank rows retired
}

TEST_F(ReshardStackTest, TtlPurgesExpiredRegistrations) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  RegisterSpans(0, "req-7", 48, 1024, 3, 0, 0, 1024);
  now_ += 601.0;  // past the 600 s TTL
  tpu_sync::rpc::ControllerResponse resp = Coordinate("req-7", 48, 1, {7});
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("Missing producer block registration"));
}

// One plan replicates the identical byte set to N destinations.
TEST_F(ReshardStackTest, TwoDestinationsArmEachThenDispatchSendersOnce) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16, /*num_dst=*/2);
  RegisterSpans(0, "req-mc", 60, 1024, /*src_block=*/3, /*dst_index=*/0,
                /*dst_offset=*/0, /*size=*/1024);
  RegisterSpans(1, "req-mc", 60, 1024, /*src_block=*/5, /*dst_index=*/1,
                /*dst_offset=*/0, /*size=*/512);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-mc", 60, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();

  // 4 calls: 2 concurrent arms (order between them unspecified), then 2
  // sender dispatches — every arm strictly precedes every dispatch.
  ASSERT_EQ(transport_.calls_.size(), 4u);
  std::vector<std::string> arm_addresses = {transport_.calls_[0].first,
                                            transport_.calls_[1].first};
  std::sort(arm_addresses.begin(), arm_addresses.end());
  EXPECT_EQ(arm_addresses[0], "10.0.0.2:9600");
  EXPECT_EQ(arm_addresses[1], "10.0.0.2:9601");

  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ControlRequest arm;
    ASSERT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = arm.start_transfer_request();
    EXPECT_FALSE(start_req.is_sender());
    // The arm names only the armed unit (controller-delivery worker
    // resolution reads dst_units(0)).
    ASSERT_EQ(start_req.dst_units_size(), 1);
    const std::string own_peer = transport_.calls_[i].first == "10.0.0.2:9600"
                                     ? "10.0.0.2:9400"
                                     : "10.0.0.2:9401";
    // Filtered schedule: both sources, each contributing its single pair,
    // every entry addressed to this receiver's own data endpoint.
    ASSERT_EQ(start_req.shard_push_schedules_size(), 2);
    int entry_count = 0;
    for (const auto& keyed_schedule : start_req.shard_push_schedules()) {
      for (const auto& entry : keyed_schedule.second.entries()) {
        EXPECT_EQ(entry.dst_peer(), own_peer);
        ++entry_count;
      }
    }
    EXPECT_EQ(entry_count, 2);
    // Per-destination expected pushes match what the receiver recomputes
    // from its filtered schedule: two senders x one pair each.
    ASSERT_EQ(start_req.pool_groups_size(), 1);
    EXPECT_EQ(start_req.pool_groups(0).expected_pushes(), 2);
  }

  for (int i = 2; i < 4; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = dispatch.start_transfer_request();
    EXPECT_TRUE(start_req.is_sender());
    EXPECT_EQ(start_req.dst_units_size(), 2);
    // The sender's local schedule carries one entry per destination for
    // its single chunk — same bytes, both peers, one D2H amortized
    // executor-side.
    ASSERT_EQ(start_req.shard_push_schedules_size(), 1);
    const auto& schedule = start_req.shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 2);
    std::vector<std::string> peers = {schedule.entries(0).dst_peer(),
                                      schedule.entries(1).dst_peer()};
    std::sort(peers.begin(), peers.end());
    EXPECT_EQ(peers[0], "10.0.0.2:9400");
    EXPECT_EQ(peers[1], "10.0.0.2:9401");
    EXPECT_EQ(schedule.entries(0).dst_offset_bytes(),
              schedule.entries(1).dst_offset_bytes());
    EXPECT_EQ(schedule.entries(0).size_bytes(),
              schedule.entries(1).size_bytes());
  }
}

TEST_F(ReshardStackTest, SubsetSourceManifestsPairPoolsByTag) {
  // Pipeline-parallel source: rank r registers only its own layer's pool
  // (tag fa.l<r>), and the destination registers both layers. Each rank
  // covers the whole request for its layer; the plan pairs pools by tag,
  // hands the receiver destination-canonical pool indices, and rewrites
  // every sender's request into that sender's own pool index space.
  for (int rank = 0; rank < 2; ++rank) {
    tpu_sync::rpc::ControlRequest req;
    req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(Unit(rank));
    reg->add_shards(absl::StrCat("10.0.0.1:", 9000 + rank));
    reg->set_control_plane_rpc_address(absl::StrCat("10.0.0.1:", 9100 + rank));
    *reg->add_pools() = MakePool(absl::StrCat("fa.l", rank), 1024, 1024, 16);
    reg->set_layout_fingerprint("fp1");
    reg->set_page_tokens(512);
    reg->set_transfer_parallelism(2);
    reg->set_transfer_rank(rank);
    tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }
  {
    tpu_sync::rpc::ControlRequest req;
    req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(DstUnit(0));
    reg->add_shards("10.0.0.2:9400");
    reg->set_control_plane_rpc_address("10.0.0.2:9600");
    *reg->add_pools() = MakePool("fa.l0", 1024, 1024, 16);
    *reg->add_pools() = MakePool("fa.l1", 1024, 1024, 16);
    reg->set_layout_fingerprint("fp1");
    reg->set_page_tokens(512);
    reg->set_transfer_parallelism(2);
    reg->set_transfer_rank(0);
    tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }
  for (int rank = 0; rank < 2; ++rank) {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id("req-pp");
    block_req->set_uuid(77);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(rank));
    block_req->add_block_ids(3 + rank);
    auto* entry = block_req->add_pool_spans();
    entry->set_tag(absl::StrCat("fa.l", rank));
    entry->add_block_ids(3 + rank);
    auto* span = entry->add_spans();
    span->set_src_block_ordinal(0);
    span->set_src_offset_bytes(0);
    span->set_dst_block_index(0);
    span->set_dst_offset_bytes(0);
    span->set_size_bytes(1024);
    span->set_count(1);
    entry->set_declared_bytes(1024);
    entry->set_dst_space_version(1);
    tpu_sync::rpc::ControllerResponse resp =
        HandleController(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }

  tpu_sync::rpc::ControllerRequest req;
  req.set_command(
      tpu_sync::rpc::ControllerRequest::COMMAND_COORDINATE_TRANSFER);
  auto* coord = req.mutable_coordinate_transfer_request();
  *coord->add_src_units() = RaidenIdToProto(Unit(0));
  *coord->add_src_units() = RaidenIdToProto(Unit(1));
  *coord->add_dst_units() = RaidenIdToProto(DstUnit(0));
  coord->set_uuid(77);
  coord->set_is_sender(true);
  coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
  coord->set_use_block_chunks(true);
  coord->set_req_id("req-pp");
  // Both tags land on the same destination page (one page per layer pool).
  coord->add_dst_device_block_ids(7);
  coord->add_dst_device_block_ids(7);
  coord->add_transfer_pool_tags("fa.l0");
  coord->add_transfer_pool_tags("fa.l1");
  coord->add_dst_block_counts(1);
  coord->add_dst_block_counts(1);
  tpu_sync::rpc::ControllerResponse resp =
      HandleController(req.SerializeAsString());
  ASSERT_TRUE(resp.success()) << resp.message();

  // One arm, two sender dispatches.
  ASSERT_EQ(transport_.calls_.size(), 3u);
  tpu_sync::rpc::ControlRequest arm;
  ASSERT_TRUE(arm.ParseFromString(transport_.calls_[0].second));
  const auto& arm_req = arm.start_transfer_request();
  EXPECT_FALSE(arm_req.is_sender());
  // Receiver: destination-canonical pools 0 and 1, one group per tag, each
  // fed by exactly one sender.
  ASSERT_EQ(arm_req.transfer_pool_indices_size(), 2);
  EXPECT_EQ(arm_req.transfer_pool_indices(0), 0);
  EXPECT_EQ(arm_req.transfer_pool_indices(1), 1);
  ASSERT_EQ(arm_req.pool_dtype_tags_size(), 2);
  ASSERT_EQ(arm_req.pool_groups_size(), 2);
  for (int g = 0; g < 2; ++g) {
    ASSERT_EQ(arm_req.pool_groups(g).pool_indices_size(), 1);
    EXPECT_EQ(arm_req.pool_groups(g).pool_indices(0), g);
    EXPECT_EQ(arm_req.pool_groups(g).expected_pushes(), 1);
  }
  EXPECT_EQ(arm_req.shard_push_schedules_size(), 2);
  EXPECT_EQ(arm_req.wire_pool_indices_size(), 0);

  // Senders: each request is rewritten into the sender's own single-pool
  // index space; the group it does not feed is kept (positionally) but
  // names no local pool.
  for (int i = 1; i <= 2; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& send_req = dispatch.start_transfer_request();
    EXPECT_TRUE(send_req.is_sender());
    ASSERT_EQ(send_req.transfer_pool_indices_size(), 1);
    EXPECT_EQ(send_req.transfer_pool_indices(0), 0);
    ASSERT_EQ(send_req.pool_dtype_tags_size(), 1);
    ASSERT_EQ(send_req.pool_groups_size(), 2);
    const int rank = transport_.calls_[i].first == "10.0.0.1:9100" ? 0 : 1;
    for (int g = 0; g < 2; ++g) {
      if (g == rank) {
        ASSERT_EQ(send_req.pool_groups(g).pool_indices_size(), 1);
        EXPECT_EQ(send_req.pool_groups(g).pool_indices(0), 0);
      } else {
        EXPECT_EQ(send_req.pool_groups(g).pool_indices_size(), 0);
      }
    }
    ASSERT_EQ(send_req.shard_push_schedules_size(), 1);
    const auto& schedule = send_req.shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 1);
    EXPECT_EQ(schedule.entries(0).pool_group(), rank);
    EXPECT_EQ(schedule.entries(0).src_block_id(), 3 + rank);
    EXPECT_EQ(schedule.entries(0).dst_block_id(), 7);
    // The sender's single local pool is named on the wire by the
    // destination index it feeds.
    ASSERT_EQ(send_req.wire_pool_indices_size(), 1);
    EXPECT_EQ(send_req.wire_pool_indices().at(0), rank);
  }
}

TEST_F(ReshardStackTest, PipelinedDestinationStagesShareOneRequestClaim) {
  // Every destination stage plans the same request against the whole source
  // rank set; the planner keeps the source with its layer, and the request
  // claim is shared by the stages.
  RegisterPipelinedUnits(/*num_stages=*/2);
  RegisterPipelinedSpans("req-pp2", 78, /*num_stages=*/2);
  for (int stage = 0; stage < 2; ++stage) {
    tpu_sync::rpc::ControllerResponse resp =
        CoordinateStage("req-pp2", 78, /*num_stages=*/2, stage);
    ASSERT_TRUE(resp.success()) << "stage " << stage << ": " << resp.message();
  }

  // Per stage: one arm on that stage, one sender on the rank with its layer.
  ASSERT_EQ(transport_.calls_.size(), 4u);
  EXPECT_EQ(transport_.calls_[0].first, "10.0.0.2:9600");
  EXPECT_EQ(transport_.calls_[1].first, "10.0.0.1:9100");
  EXPECT_EQ(transport_.calls_[2].first, "10.0.0.2:9601");
  EXPECT_EQ(transport_.calls_[3].first, "10.0.0.1:9101");
  // Stage 1's arm carries its single source under that source's transfer
  // rank, which is the node id the receiver resolves the pushes by.
  tpu_sync::rpc::ControlRequest arm;
  ASSERT_TRUE(arm.ParseFromString(transport_.calls_[2].second));
  const auto& arm_req = arm.start_transfer_request();
  ASSERT_EQ(arm_req.shard_push_schedules_size(), 1);
  EXPECT_EQ(arm_req.shard_push_schedules().count(1), 1u);
}

TEST_F(ReshardStackTest, AbandonedStageLeavesTheSiblingClaimInPlace) {
  using ProtoStatus = tpu_sync::rpc::GetRequestBlockStatusResponse;
  RegisterPipelinedUnits(/*num_stages=*/2);
  RegisterPipelinedSpans("req-pp3", 79, /*num_stages=*/2);

  // Stage 1's receiver refuses its arm, so stage 1's planning attempt
  // abandons the claim it shares with stage 0.
  transport_.FailFor("10.0.0.2:9601");
  tpu_sync::rpc::ControllerResponse first =
      CoordinateStage("req-pp3", 79, /*num_stages=*/2, /*stage=*/0);
  ASSERT_TRUE(first.success()) << first.message();
  tpu_sync::rpc::ControllerResponse refused =
      CoordinateStage("req-pp3", 79, /*num_stages=*/2, /*stage=*/1);
  ASSERT_FALSE(refused.success());
  EXPECT_THAT(refused.message(), HasSubstr("injected arm refusal"));

  // Stage 0 still holds the claim: the request cannot be cancelled and reads
  // as claimed.
  EXPECT_EQ(CancelIfUnclaimed("req-pp3", 79).response_data(), "false");
  EXPECT_EQ(RequestBlockStatuses("req-pp3", 79),
            std::vector<int>{ProtoStatus::STATUS_CLAIMED});

  // Stage 1 rejoins the claim once its receiver accepts the arm.
  transport_.FailFor("");
  tpu_sync::rpc::ControllerResponse retry =
      CoordinateStage("req-pp3", 79, /*num_stages=*/2, /*stage=*/1);
  ASSERT_TRUE(retry.success()) << retry.message();
}

TEST_F(ReshardStackTest, AbandoningTheLastStageFreesTheClaim) {
  using ProtoStatus = tpu_sync::rpc::GetRequestBlockStatusResponse;
  RegisterPipelinedUnits(/*num_stages=*/2);
  RegisterPipelinedSpans("req-pp4", 80, /*num_stages=*/2);

  // Both stages' receivers refuse their arms: every planning attempt
  // abandons the claim, and the last one leaving frees it.
  for (int stage = 0; stage < 2; ++stage) {
    transport_.FailFor(absl::StrCat("10.0.0.2:", 9600 + stage));
    tpu_sync::rpc::ControllerResponse resp =
        CoordinateStage("req-pp4", 80, /*num_stages=*/2, stage);
    ASSERT_FALSE(resp.success()) << "stage " << stage;
    EXPECT_THAT(resp.message(), HasSubstr("injected arm refusal"));
  }
  EXPECT_EQ(RequestBlockStatuses("req-pp4", 80),
            std::vector<int>{ProtoStatus::STATUS_REGISTERED});

  // Nothing holds the claim: the request can be cancelled, and a stage that
  // plans afterwards is refused.
  EXPECT_EQ(CancelIfUnclaimed("req-pp4", 80).response_data(), "true");
  EXPECT_EQ(RequestBlockStatuses("req-pp4", 80),
            std::vector<int>{ProtoStatus::STATUS_CANCELLED});
  transport_.FailFor("");
  tpu_sync::rpc::ControllerResponse late =
      CoordinateStage("req-pp4", 80, /*num_stages=*/2, /*stage=*/0);
  ASSERT_FALSE(late.success());
  EXPECT_THAT(late.message(), HasSubstr("was cancelled"));
}

TEST_F(ReshardStackTest, SpansForAnUnregisteredTagAreRefusedAtRegistration) {
  // A rank that registers no pool for a tag cannot declare spans for it:
  // the registry refuses the declaration before it can reach planning.
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16);
  tpu_sync::rpc::ControllerRequest req;
  req.set_command(
      tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
  auto* block_req = req.mutable_register_request_blocks_request();
  block_req->set_req_id("req-x");
  block_req->set_uuid(43);
  *block_req->mutable_unit() = RaidenIdToProto(Unit(1));
  block_req->add_block_ids(5);
  auto* entry = block_req->add_pool_spans();
  entry->set_tag("fa.other");
  entry->add_block_ids(5);
  auto* span = entry->add_spans();
  span->set_dst_block_index(1);
  span->set_size_bytes(1024);
  span->set_count(1);
  entry->set_declared_bytes(1024);
  tpu_sync::rpc::ControllerResponse resp =
      HandleController(req.SerializeAsString());
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("does not match any registered pool"));
}

TEST_F(ReshardStackTest, SourceTagsAbsentOnTheDestinationAreIgnored) {
  // Pipeline-parallel on both sides: prefill stage 0 registers layers 0
  // and 1, decode stage 0 registers layer 0 only. Planning layer 0 pairs
  // the shared tag and ignores the source's extra layer.
  {
    tpu_sync::rpc::ControlRequest req;
    req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(Unit(0));
    reg->add_shards("10.0.0.1:9000");
    reg->set_control_plane_rpc_address("10.0.0.1:9100");
    *reg->add_pools() = MakePool("fa.l0", 1024, 1024, 16);
    *reg->add_pools() = MakePool("fa.l1", 1024, 1024, 16);
    reg->set_layout_fingerprint("fp1");
    reg->set_page_tokens(512);
    reg->set_transfer_parallelism(1);
    reg->set_transfer_rank(0);
    tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }
  {
    tpu_sync::rpc::ControlRequest req;
    req.set_command(tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_WORK_UNIT);
    auto* reg = req.mutable_register_work_unit_request();
    *reg->mutable_unit() = RaidenIdToProto(DstUnit());
    reg->add_shards("10.0.0.2:9400");
    reg->set_control_plane_rpc_address("10.0.0.2:9600");
    *reg->add_pools() = MakePool("fa.l0", 1024, 1024, 16);
    reg->set_layout_fingerprint("fp1");
    reg->set_page_tokens(512);
    reg->set_transfer_parallelism(1);
    reg->set_transfer_rank(0);
    tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }
  {
    tpu_sync::rpc::ControllerRequest req;
    req.set_command(
        tpu_sync::rpc::ControllerRequest::COMMAND_REGISTER_REQUEST_BLOCKS);
    auto* block_req = req.mutable_register_request_blocks_request();
    block_req->set_req_id("req-pp2pp");
    block_req->set_uuid(78);
    *block_req->mutable_unit() = RaidenIdToProto(Unit(0));
    block_req->add_block_ids(3);
    for (const char* tag : {"fa.l0", "fa.l1"}) {
      auto* entry = block_req->add_pool_spans();
      entry->set_tag(tag);
      entry->add_block_ids(3);
      auto* span = entry->add_spans();
      span->set_size_bytes(1024);
      span->set_count(1);
      entry->set_declared_bytes(1024);
      entry->set_dst_space_version(1);
    }
    tpu_sync::rpc::ControllerResponse resp =
        HandleController(req.SerializeAsString());
    ASSERT_TRUE(resp.success()) << resp.message();
  }
  tpu_sync::rpc::ControllerRequest req;
  req.set_command(
      tpu_sync::rpc::ControllerRequest::COMMAND_COORDINATE_TRANSFER);
  auto* coord = req.mutable_coordinate_transfer_request();
  *coord->add_src_units() = RaidenIdToProto(Unit(0));
  *coord->add_dst_units() = RaidenIdToProto(DstUnit());
  coord->set_uuid(78);
  coord->set_is_sender(true);
  coord->set_dst_mem_type(tpu_sync::rpc::MEMORY_TYPE_HBM);
  coord->set_use_block_chunks(true);
  coord->set_req_id("req-pp2pp");
  coord->add_dst_device_block_ids(7);
  coord->add_transfer_pool_tags("fa.l0");
  tpu_sync::rpc::ControllerResponse resp =
      HandleController(req.SerializeAsString());
  ASSERT_TRUE(resp.success()) << resp.message();
  ASSERT_EQ(transport_.calls_.size(), 2u);
  tpu_sync::rpc::ControlRequest dispatch;
  ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[1].second));
  const auto& send_req = dispatch.start_transfer_request();
  ASSERT_EQ(send_req.transfer_pool_indices_size(), 1);
  EXPECT_EQ(send_req.transfer_pool_indices(0), 0);
  ASSERT_EQ(send_req.pool_dtype_tags_size(), 2);
}

TEST_F(ReshardStackTest, MismatchedDestinationsFailClosed) {
  RegisterAllUnits(/*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/16, /*num_dst=*/2);
  RegisterSpans(0, "req-mcgeo", 62, 1024, 3, 0, 0, 1024);

  // Destination geometry must be identical across units.
  RegisterDstUnit(1, /*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                  /*num_blocks=*/8);
  tpu_sync::rpc::ControllerResponse geometry =
      Coordinate("req-mcgeo", 62, 1, {7}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(geometry.success());
  EXPECT_THAT(geometry.message(),
              HasSubstr("Destination pool geometry differs across units"));

  // Fingerprints must be identical across every unit of the pair.
  RegisterDstUnit(1, /*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                  /*num_blocks=*/16, /*fingerprint=*/"fp2");
  tpu_sync::rpc::ControllerResponse fingerprint =
      Coordinate("req-mcgeo", 62, 1, {7}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(fingerprint.success());
  EXPECT_THAT(fingerprint.message(), HasSubstr("Layout fingerprint mismatch"));

  // Destinations must expose distinct data-plane endpoints.
  RegisterDstUnit(1, /*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                  /*num_blocks=*/16, /*fingerprint=*/"fp1",
                  /*shard_override=*/"10.0.0.2:9400");
  tpu_sync::rpc::ControllerResponse duplicate =
      Coordinate("req-mcgeo", 62, 1, {7}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(duplicate.success());
  EXPECT_THAT(duplicate.message(), HasSubstr("distinct data-plane endpoints"));

  // All three rejections precede the claim or abandon it: the healthy
  // registration still coordinates.
  RegisterDstUnit(1, /*num_src=*/1, /*live=*/1024, /*stride=*/1024,
                  /*num_blocks=*/16);
  tpu_sync::rpc::ControllerResponse ok =
      Coordinate("req-mcgeo", 62, 1, {7}, /*dst_skip=*/{}, /*num_dst=*/2);
  EXPECT_TRUE(ok.success()) << ok.message();
}

// Sharded destinations: every span names its destination unit; each receiver
// is armed with only its own bytes and push count, while one sender program
// carries both peers with different source offsets.
TEST_F(ReshardStackTest, TwoDestinationsShardedSpansRouteBytesPerReceiver) {
  RegisterShardedPair();
  // Rank 0 owns source block 3 -> destination block index 0; rank 1 owns
  // source block 5 -> destination block index 1. Destination unit d takes
  // the source half at offset d*512.
  ASSERT_TRUE(RegisterRoutedSpans(0, "req-sh", 70, 3,
                                  {{0, 0, 0, 512, 0}, {512, 0, 0, 512, 1}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-sh", 70, 5,
                                  {{0, 1, 0, 512, 0}, {512, 1, 0, 512, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-sh", 70, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();

  // 2 concurrent arms, then 2 sender dispatches.
  ASSERT_EQ(transport_.calls_.size(), 4u);
  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ControlRequest arm;
    ASSERT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = arm.start_transfer_request();
    EXPECT_FALSE(start_req.is_sender());
    ASSERT_EQ(start_req.dst_units_size(), 1);
    const bool is_dst0 = transport_.calls_[i].first == "10.0.0.2:9600";
    const std::string own_peer = is_dst0 ? "10.0.0.2:9400" : "10.0.0.2:9401";
    const int64_t own_src_offset = is_dst0 ? 0 : 512;
    // Both senders contribute exactly one entry each, addressed to this
    // receiver's endpoint, sourced from this destination's half.
    ASSERT_EQ(start_req.shard_push_schedules_size(), 2);
    for (const auto& keyed_schedule : start_req.shard_push_schedules()) {
      ASSERT_EQ(keyed_schedule.second.entries_size(), 1);
      const auto& entry = keyed_schedule.second.entries(0);
      EXPECT_EQ(entry.dst_peer(), own_peer);
      EXPECT_EQ(entry.src_offset_bytes(), own_src_offset);
      EXPECT_EQ(entry.dst_offset_bytes(), 0);
      EXPECT_EQ(entry.size_bytes(), 512);
    }
    ASSERT_EQ(start_req.pool_groups_size(), 1);
    EXPECT_EQ(start_req.pool_groups(0).expected_pushes(), 2);
    ASSERT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes_size(), 2);
    EXPECT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes(0), 512);
    EXPECT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes(1), 512);
  }
  for (int i = 2; i < 4; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = dispatch.start_transfer_request();
    EXPECT_TRUE(start_req.is_sender());
    EXPECT_EQ(start_req.dst_units_size(), 2);
    ASSERT_EQ(start_req.shard_push_schedules_size(), 1);
    const auto& schedule = start_req.shard_push_schedules().at(0);
    // One entry per destination, each with that destination's source half.
    ASSERT_EQ(schedule.entries_size(), 2);
    for (const auto& entry : schedule.entries()) {
      const int64_t expected_src =
          entry.dst_peer() == "10.0.0.2:9400" ? 0 : 512;
      EXPECT_EQ(entry.src_offset_bytes(), expected_src);
      EXPECT_EQ(entry.dst_offset_bytes(), 0);
      EXPECT_EQ(entry.size_bytes(), 512);
    }
    EXPECT_NE(schedule.entries(0).dst_peer(), schedule.entries(1).dst_peer());
    // Senders carry the largest per-destination push count.
    ASSERT_EQ(start_req.pool_groups_size(), 1);
    EXPECT_EQ(start_req.pool_groups(0).expected_pushes(), 2);
  }
}

TEST_F(ReshardStackTest, HeadUniqueDealsPagesRoundRobinAcrossReplicas) {
  RegisterReplicaPair("req-hu", 80, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hu", 80, 2, {7, 8, 9, 10}, /*dst_skip=*/{},
                 /*num_dst=*/2, /*dst_replica_group_size=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  ASSERT_EQ(transport_.calls_.size(), 4u);

  // Replica 0 lands pages 0 and 2 from source replica 0, replica 1 pages 1
  // and 3 from source replica 1; each receiver's group lists carry only its
  // own pages and only its own source's schedule.
  for (int idx = 0; idx < 2; ++idx) {
    const tpu_sync::rpc::StartTransferRequest arm = ArmFor(idx, 2);
    EXPECT_FALSE(arm.is_sender());
    EXPECT_EQ(arm.expected_block_count(), 2);
    ASSERT_EQ(arm.pool_groups_size(), 1);
    const auto& group = arm.pool_groups(0);
    ASSERT_EQ(group.dst_device_block_ids_size(), 2);
    EXPECT_EQ(group.dst_device_block_ids(0), 7 + idx);
    EXPECT_EQ(group.dst_device_block_ids(1), 9 + idx);
    ASSERT_EQ(group.dst_expected_extent_bytes_size(), 2);
    EXPECT_EQ(group.dst_expected_extent_bytes(0), 1024);
    EXPECT_EQ(group.dst_expected_extent_bytes(1), 1024);
    EXPECT_EQ(group.expected_pushes(), 2);
    ASSERT_EQ(arm.shard_push_schedules_size(), 1);
    ASSERT_TRUE(arm.shard_push_schedules().contains(idx));
    const auto& schedule = arm.shard_push_schedules().at(idx);
    ASSERT_EQ(schedule.entries_size(), 2);
    for (int e = 0; e < 2; ++e) {
      const auto& entry = schedule.entries(e);
      EXPECT_EQ(entry.dst_peer(), absl::StrCat("10.0.0.2:", 9400 + idx));
      EXPECT_EQ(entry.dst_block_id(), 7 + idx + 2 * e);
      EXPECT_EQ(entry.src_block_id(), 10 * (idx + 1) + idx + 2 * e);
      EXPECT_EQ(entry.dst_offset_bytes(), 0);
      EXPECT_EQ(entry.size_bytes(), 1024);
    }
  }
  // Each sender pushes its two pages to its own replica only.
  for (int i = 2; i < 4; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = dispatch.start_transfer_request();
    EXPECT_TRUE(start_req.is_sender());
    EXPECT_EQ(start_req.dst_units_size(), 2);
    ASSERT_EQ(start_req.pool_groups_size(), 1);
    EXPECT_EQ(start_req.pool_groups(0).dst_device_block_ids_size(), 4);
    ASSERT_EQ(start_req.shard_push_schedules_size(), 1);
    const auto& schedule = start_req.shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 2);
    EXPECT_EQ(schedule.entries(0).dst_peer(), schedule.entries(1).dst_peer());
  }
}

TEST_F(ReshardStackTest, HeadUniquePartialTailLandsOnItsOwner) {
  RegisterReplicaPair("req-ht", 81, /*pages=*/3, /*tail_bytes=*/512);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-ht", 81, 2, {7, 8, 9}, /*dst_skip=*/{},
                 /*num_dst=*/2, /*dst_replica_group_size=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  const tpu_sync::rpc::StartTransferRequest arm0 = ArmFor(0, 2);
  ASSERT_EQ(arm0.pool_groups_size(), 1);
  ASSERT_EQ(arm0.pool_groups(0).dst_device_block_ids_size(), 2);
  EXPECT_EQ(arm0.pool_groups(0).dst_device_block_ids(1), 9);
  ASSERT_EQ(arm0.pool_groups(0).dst_expected_extent_bytes_size(), 2);
  EXPECT_EQ(arm0.pool_groups(0).dst_expected_extent_bytes(0), 1024);
  EXPECT_EQ(arm0.pool_groups(0).dst_expected_extent_bytes(1), 512);
  EXPECT_EQ(arm0.pool_groups(0).expected_pushes(), 2);
  const tpu_sync::rpc::StartTransferRequest arm1 = ArmFor(1, 2);
  ASSERT_EQ(arm1.pool_groups(0).dst_device_block_ids_size(), 1);
  EXPECT_EQ(arm1.pool_groups(0).dst_device_block_ids(0), 8);
  ASSERT_EQ(arm1.pool_groups(0).dst_expected_extent_bytes_size(), 1);
  EXPECT_EQ(arm1.pool_groups(0).dst_expected_extent_bytes(0), 1024);
  EXPECT_EQ(arm1.pool_groups(0).expected_pushes(), 1);
  EXPECT_EQ(arm1.expected_block_count(), 1);
}

TEST_F(ReshardStackTest, HeadUniqueClipRebasesTheOwnerRuleOntoTheSuffix) {
  RegisterReplicaPair("req-hc", 82, /*pages=*/4);
  // One page of local prefix: the suffix is pages 1..3 at destination
  // indices 0..2, so replica 0 lands source pages 1 and 3.
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hc", 82, 2, {8, 9, 10}, /*dst_skip=*/{1024},
                 /*num_dst=*/2, /*dst_replica_group_size=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  const tpu_sync::rpc::StartTransferRequest arm0 = ArmFor(0, 2);
  ASSERT_EQ(arm0.pool_groups(0).dst_device_block_ids_size(), 2);
  EXPECT_EQ(arm0.pool_groups(0).dst_device_block_ids(0), 8);
  EXPECT_EQ(arm0.pool_groups(0).dst_device_block_ids(1), 10);
  const auto& schedule0 = arm0.shard_push_schedules().at(0);
  ASSERT_EQ(schedule0.entries_size(), 2);
  EXPECT_EQ(schedule0.entries(0).src_block_id(), 11);
  EXPECT_EQ(schedule0.entries(1).src_block_id(), 13);
  const tpu_sync::rpc::StartTransferRequest arm1 = ArmFor(1, 2);
  ASSERT_EQ(arm1.pool_groups(0).dst_device_block_ids_size(), 1);
  EXPECT_EQ(arm1.pool_groups(0).dst_device_block_ids(0), 9);
  const auto& schedule1 = arm1.shard_push_schedules().at(1);
  ASSERT_EQ(schedule1.entries_size(), 1);
  EXPECT_EQ(schedule1.entries(0).src_block_id(), 22);
}

TEST_F(ReshardStackTest, HeadUniqueGroupSizeOneIsTheReplicatedPlan) {
  RegisterReplicaPair("req-hr", 83, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hr", 83, 2, {7, 8, 9, 10}, /*dst_skip=*/{},
                 /*num_dst=*/2, /*dst_replica_group_size=*/1);
  ASSERT_TRUE(resp.success()) << resp.message();
  for (int idx = 0; idx < 2; ++idx) {
    const tpu_sync::rpc::StartTransferRequest arm = ArmFor(idx, 2);
    EXPECT_EQ(arm.expected_block_count(), 4);
    EXPECT_EQ(arm.pool_groups(0).dst_device_block_ids_size(), 4);
    EXPECT_EQ(arm.pool_groups(0).expected_pushes(), 2);
    EXPECT_EQ(arm.shard_push_schedules().at(idx).entries_size(), 4);
  }
}

TEST_F(ReshardStackTest, HeadUniqueLeavesPageIndexedTagsReplicated) {
  RegisterShardedPair();
  ASSERT_TRUE(RegisterRoutedSpans(0, "req-hp", 84, 3,
                                  {{0, 0, 0, 512, 0}, {512, 0, 0, 512, 1}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-hp", 84, 5,
                                  {{0, 1, 0, 512, 0}, {512, 1, 0, 512, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hp", 84, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2,
                 /*dst_replica_group_size=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  for (int idx = 0; idx < 2; ++idx) {
    const tpu_sync::rpc::StartTransferRequest arm = ArmFor(idx, 2);
    EXPECT_EQ(arm.expected_block_count(), 2);
    EXPECT_EQ(arm.pool_groups(0).dst_device_block_ids_size(), 2);
    EXPECT_EQ(arm.shard_push_schedules_size(), 2);
  }
}

TEST_F(ReshardStackTest, HeadUniqueRefusesReplicatedSpans) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/64, /*num_dst=*/2);
  ASSERT_TRUE(RegisterRoutedGlobalSpans(0, "req-hx", 85, {10, 11},
                                        {{0, 0, 0, 1024, -1},
                                         {1, 0, 1024, 1024, -1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hx", 85, 1, {7, 8}, /*dst_skip=*/{}, /*num_dst=*/2,
                 /*dst_replica_group_size=*/2);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Head-unique transfer requires every global-space "
                        "byte span"));
}

TEST_F(ReshardStackTest, HeadUniqueRefusesMixedDeclarationVersions) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/64, /*num_dst=*/2);
  // Replica 0 declares global-space spans, replica 1 a page-indexed span
  // of the same tag.
  ASSERT_TRUE(RegisterRoutedGlobalSpans(0, "req-hm", 86, {10, 11},
                                        {{0, 0, 0, 1024, 0},
                                         {1, 0, 1024, 1024, 0}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-hm", 86, 20, {{0, 0, 0, 1024, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hm", 86, 2, {7, 8}, /*dst_skip=*/{}, /*num_dst=*/2,
                 /*dst_replica_group_size=*/2);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("mixes page-indexed"));
}

TEST_F(ReshardStackTest, HeadUniqueNeedsOnePagePerReplica) {
  RegisterReplicaPair("req-hn", 87, /*pages=*/1);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hn", 87, 2, {7}, /*dst_skip=*/{}, /*num_dst=*/2,
                 /*dst_replica_group_size=*/2);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("needs at least 2 destination pages"));
}

TEST_F(ReshardStackTest, HeadUniqueGroupSizeMustDivideDestinations) {
  RegisterReplicaPair("req-hd", 88, /*pages=*/4);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hd", 88, 2, {7, 8, 9, 10}, /*dst_skip=*/{},
                 /*num_dst=*/2, /*dst_replica_group_size=*/3);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("must divide the 2 destination units"));
}

TEST_F(ReshardStackTest, HeadUniqueRefusesAPageMissingFromItsOwner) {
  RegisterAllUnits(/*num_src=*/2, /*live=*/1024, /*stride=*/1024,
                   /*num_blocks=*/64, /*num_dst=*/2);
  // Replica 0 declares both pages; replica 1 declares page 0 only, so page
  // 1 has no owner once replica 0's copy of it is dropped.
  ASSERT_TRUE(RegisterRoutedGlobalSpans(0, "req-hg", 89, {10, 11},
                                        {{0, 0, 0, 1024, 0},
                                         {1, 0, 1024, 1024, 0}})
                  .success());
  ASSERT_TRUE(RegisterRoutedGlobalSpans(1, "req-hg", 89, {20},
                                        {{0, 0, 0, 1024, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-hg", 89, 2, {7, 8}, /*dst_skip=*/{}, /*num_dst=*/2,
                 /*dst_replica_group_size=*/2);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Destination block index 1 has no declared coverage "
                        "for tag 'fa' at destination group 0"));
}

TEST_F(ReshardStackTest, StridedGlobalSpansStayOneEntryPerDestination) {
  RegisterShardedPair();
  RegisterHeadSplitPages("req-st", 71);
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-st", 71, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();

  // 2 concurrent arms, then 2 sender dispatches.
  ASSERT_EQ(transport_.calls_.size(), 4u);
  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ControlRequest arm;
    ASSERT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = arm.start_transfer_request();
    EXPECT_FALSE(start_req.is_sender());
    const bool is_dst0 = transport_.calls_[i].first == "10.0.0.2:9600";
    const std::string own_peer = is_dst0 ? "10.0.0.2:9400" : "10.0.0.2:9401";
    const int64_t own_src_offset = is_dst0 ? 0 : 128;
    // Each sender contributes one strided entry: four tokens of this
    // destination's head, not four entries.
    ASSERT_EQ(start_req.shard_push_schedules_size(), 2);
    for (const auto& keyed_schedule : start_req.shard_push_schedules()) {
      ASSERT_EQ(keyed_schedule.second.entries_size(), 1);
      const auto& entry = keyed_schedule.second.entries(0);
      EXPECT_EQ(entry.dst_peer(), own_peer);
      EXPECT_EQ(entry.src_offset_bytes(), own_src_offset);
      EXPECT_EQ(entry.dst_offset_bytes(), 0);
      EXPECT_EQ(entry.size_bytes(), 128);
      EXPECT_EQ(entry.src_stride_bytes(), 256);
      EXPECT_EQ(entry.dst_stride_bytes(), 128);
      EXPECT_EQ(entry.count(), 4);
    }
    ASSERT_EQ(start_req.pool_groups_size(), 1);
    EXPECT_EQ(start_req.pool_groups(0).expected_pushes(), 2);
    ASSERT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes_size(), 2);
    EXPECT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes(0), 512);
    EXPECT_EQ(start_req.pool_groups(0).dst_expected_extent_bytes(1), 512);
  }
  for (int i = 2; i < 4; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = dispatch.start_transfer_request();
    EXPECT_TRUE(start_req.is_sender());
    ASSERT_EQ(start_req.shard_push_schedules_size(), 1);
    const auto& schedule = start_req.shard_push_schedules().at(0);
    ASSERT_EQ(schedule.entries_size(), 2);
    for (const auto& entry : schedule.entries()) {
      const int64_t expected_src =
          entry.dst_peer() == "10.0.0.2:9400" ? 0 : 128;
      EXPECT_EQ(entry.src_offset_bytes(), expected_src);
      EXPECT_EQ(entry.src_stride_bytes(), 256);
      EXPECT_EQ(entry.dst_stride_bytes(), 128);
      EXPECT_EQ(entry.count(), 4);
    }
    EXPECT_NE(schedule.entries(0).dst_peer(), schedule.entries(1).dst_peer());
  }
}

TEST_F(ReshardStackTest, StridedGlobalSpansClipByWholePages) {
  RegisterShardedPair();
  RegisterHeadSplitPages("req-sc", 72);
  // Skipping the first destination page drops rank 0's page whole and
  // re-bases rank 1's page to destination index 0.
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-sc", 72, 2, {9}, /*dst_skip=*/{512}, /*num_dst=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  // 2 arms, then the one sender with surviving spans.
  ASSERT_EQ(transport_.calls_.size(), 3u);
  tpu_sync::rpc::ControlRequest dispatch;
  ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[2].second));
  const auto& start_req = dispatch.start_transfer_request();
  EXPECT_TRUE(start_req.is_sender());
  EXPECT_EQ(transport_.calls_[2].first, "10.0.0.1:9102");
  const auto& schedule = start_req.shard_push_schedules().at(0);
  ASSERT_EQ(schedule.entries_size(), 2);
  for (const auto& entry : schedule.entries()) {
    EXPECT_EQ(entry.src_block_id(), 5);
    EXPECT_EQ(entry.dst_block_id(), 9);
    EXPECT_EQ(entry.dst_offset_bytes(), 0);
    EXPECT_EQ(entry.count(), 4);
  }
  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ControlRequest arm;
    ASSERT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
    const auto& group = arm.start_transfer_request().pool_groups(0);
    EXPECT_EQ(group.expected_pushes(), 1);
    ASSERT_EQ(group.dst_expected_extent_bytes_size(), 1);
    EXPECT_EQ(group.dst_expected_extent_bytes(0), 512);
  }
}

TEST_F(ReshardStackTest, StridedGlobalSpansMustStayInsideOnePage) {
  RegisterShardedPair();
  // Eight repeats of 128 bytes at stride 128 span 1024 bytes: two
  // destination pages.
  tpu_sync::rpc::ControllerResponse resp = RegisterStridedGlobalSpans(
      0, "req-sx", 73, 3, {{0, 0, 128, 128, 128, 8, -1}});
  ASSERT_TRUE(resp.success()) << resp.message();
  resp = Coordinate("req-sx", 73, 1, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  EXPECT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("inside one destination page"));
}

TEST_F(ReshardStackTest, ShardedSpanOrdinalOutOfRangeFailsClosed) {
  RegisterShardedPair();
  // Ordinal 2 with two destination units: accepted by the registry (the
  // upper bound is a plan-time fact), refused by the planner.
  ASSERT_TRUE(RegisterRoutedSpans(0, "req-oob", 71, 3,
                                  {{0, 0, 0, 512, 0}, {512, 0, 0, 512, 2}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-oob", 71, 5,
                                  {{0, 1, 0, 512, 0}, {512, 1, 0, 512, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-oob", 71, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("dst_unit_ordinal 2 exceeds"));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(ReshardStackTest, ShardedDestinationWithoutCoverageFailsClosed) {
  RegisterShardedPair();
  // Everything routed to destination 0: destination 1 has no bytes.
  ASSERT_TRUE(RegisterRoutedSpans(0, "req-nocov", 72, 3, {{0, 0, 0, 512, 0}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-nocov", 72, 5, {{0, 1, 0, 512, 0}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-nocov", 72, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("has no declared coverage"));
  EXPECT_THAT(resp.message(), HasSubstr("at destination unit 1"));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(ReshardStackTest, ShardedNonUniformExtentsFailClosed) {
  RegisterShardedPair();
  // A single (final) destination block: destination 0 gets 512 bytes,
  // destination 1 only 256 — both prefix-shaped, but the group carries one
  // extent vector, so the shards must agree.
  ASSERT_TRUE(RegisterRoutedSpans(0, "req-ext", 73, 3,
                                  {{0, 0, 0, 512, 0}, {512, 0, 0, 256, 1}})
                  .success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-ext", 73, 5, {}).success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-ext", 73, 2, {7}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("uniform coverage extents"));
  EXPECT_TRUE(transport_.calls_.empty());
}

TEST_F(ReshardStackTest, NegativeOrdinalRejectedAtRegistration) {
  RegisterShardedPair();
  tpu_sync::rpc::ControllerResponse resp =
      RegisterRoutedSpans(0, "req-neg", 74, 3, {{0, 0, 0, 512, -2}});
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(), HasSubstr("dst_unit_ordinal must be -1"));
}

// Mixed routing: a replicated span (no ordinal) reaches both destinations
// while routed spans reach one each; coverage and pushes account per
// destination.
TEST_F(ReshardStackTest, ReplicatedAndRoutedSpansCombine) {
  RegisterShardedPair();
  // Rank 0: block index 0 replicated (the same 512 bytes to both);
  // rank 1: block index 1 sharded.
  ASSERT_TRUE(
      RegisterRoutedSpans(0, "req-mix", 75, 3, {{0, 0, 0, 512, -1}}).success());
  ASSERT_TRUE(RegisterRoutedSpans(1, "req-mix", 75, 5,
                                  {{0, 1, 0, 512, 0}, {512, 1, 0, 512, 1}})
                  .success());
  tpu_sync::rpc::ControllerResponse resp =
      Coordinate("req-mix", 75, 2, {7, 9}, /*dst_skip=*/{}, /*num_dst=*/2);
  ASSERT_TRUE(resp.success()) << resp.message();
  ASSERT_EQ(transport_.calls_.size(), 4u);
  for (int i = 0; i < 2; ++i) {
    tpu_sync::rpc::ControlRequest arm;
    ASSERT_TRUE(arm.ParseFromString(transport_.calls_[i].second));
    const auto& start_req = arm.start_transfer_request();
    int entries = 0;
    for (const auto& keyed_schedule : start_req.shard_push_schedules()) {
      entries += keyed_schedule.second.entries_size();
    }
    EXPECT_EQ(entries, 2);
    EXPECT_EQ(start_req.pool_groups(0).expected_pushes(), 2);
  }
  for (int i = 2; i < 4; ++i) {
    tpu_sync::rpc::ControlRequest dispatch;
    ASSERT_TRUE(dispatch.ParseFromString(transport_.calls_[i].second));
    const auto& schedule =
        dispatch.start_transfer_request().shard_push_schedules().at(0);
    // Rank 0 (replicated): 2 entries (one per peer); rank 1 (sharded): 2.
    EXPECT_EQ(schedule.entries_size(), 2);
  }
}

TEST_F(ReshardStackTest, LegacyCommandsFailClosed) {
  tpu_sync::rpc::ControlRequest req;
  req.set_command(
      tpu_sync::rpc::ControlRequest::COMMAND_REGISTER_TRANSFER_SCHEDULE);
  auto* start_req = req.mutable_start_transfer_request();
  start_req->add_transfer_pool_indices(0);
  tpu_sync::rpc::ControlResponse resp = Handle(req.SerializeAsString());
  ASSERT_FALSE(resp.success());
  EXPECT_THAT(resp.message(),
              HasSubstr("Inter-controller reshard schedule registration is "
                        "retired"));
}

}  // namespace
}  // namespace reshard
}  // namespace kv_cache
}  // namespace tpu_raiden
