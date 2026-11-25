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

#include "tpu_sync/core/raw_dma_pacer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/future.h"

namespace raiden {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Field;
using ::testing::HasSubstr;

constexpr int64_t kKiB = 1024;
constexpr int64_t kMiB = 1024 * kKiB;

// Records every piece the pacer issues and lets the test complete them.
class FakeDma {
 public:
  struct Issued {
    int copy_id;
    int64_t offset;
    int64_t size;
    std::thread::id thread;
  };

  RawDmaIssueFn Issuer(int copy_id) {
    return [this, copy_id](int64_t offset, int64_t size) {
      auto [promise, future] = xla::MakePromise();
      absl::MutexLock lock(mu_);
      issued_.push_back(
          Issued{copy_id, offset, size, std::this_thread::get_id()});
      promises_.emplace_back(std::move(promise));
      outstanding_ += size;
      max_outstanding_ = std::max(max_outstanding_, outstanding_);
      return std::move(future);
    };
  }

  // Blocks until at least `n` pieces have been issued.
  void WaitIssued(size_t n) {
    absl::MutexLock lock(mu_);
    auto enough = [this, n]() ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return issued_.size() >= n;
    };
    mu_.Await(absl::Condition(&enough));
  }

  // Completes the oldest issued, not yet completed piece.
  void CompleteNext(absl::Status status = absl::OkStatus()) {
    std::optional<xla::Promise<>> promise;
    {
      absl::MutexLock lock(mu_);
      ASSERT_LT(completed_, promises_.size());
      outstanding_ -= issued_[completed_].size;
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

  std::vector<Issued> issued() {
    absl::MutexLock lock(mu_);
    return issued_;
  }
  int64_t max_outstanding() {
    absl::MutexLock lock(mu_);
    return max_outstanding_;
  }
  size_t completed() {
    absl::MutexLock lock(mu_);
    return completed_;
  }

 private:
  absl::Mutex mu_;
  std::vector<Issued> issued_ ABSL_GUARDED_BY(mu_);
  std::vector<std::optional<xla::Promise<>>> promises_ ABSL_GUARDED_BY(mu_);
  size_t completed_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t outstanding_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t max_outstanding_ ABSL_GUARDED_BY(mu_) = 0;
};

// Drives pieces `first` to `total_pieces - 1` (in issue order) to
// completion, one at a time.
void DrainFrom(FakeDma& dma, size_t first, size_t total_pieces) {
  for (size_t i = first; i < total_pieces; ++i) {
    dma.WaitIssued(i + 1);
    dma.CompleteNext();
  }
}

// Drives every piece to completion, one at a time, in issue order.
void DrainInOrder(FakeDma& dma, size_t total_pieces) {
  DrainFrom(dma, 0, total_pieces);
}

TEST(RawDmaPacerTest, SplitsCopiesAndBoundsBytesInFlight) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 64 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  const int64_t size = 1024 * kKiB + 4 * kKiB;  // Odd tail piece.
  xla::Future<> done = pacer.Submit({{dma.Issuer(0), size}});

  // Only the first window goes out before anything completes.
  dma.WaitIssued(4);
  EXPECT_EQ(dma.issued().size(), 4);
  EXPECT_EQ(pacer.stats().inflight_bytes, 64 * kKiB);
  EXPECT_FALSE(done.IsReady());

  const size_t total = (size + 16 * kKiB - 1) / (16 * kKiB);
  DrainInOrder(dma, total);
  ABSL_EXPECT_OK(done.Await());

  // Pieces tile the copy exactly, in order, 4 KiB aligned.
  int64_t next = 0;
  for (const FakeDma::Issued& piece : dma.issued()) {
    EXPECT_EQ(piece.offset, next);
    EXPECT_EQ(piece.offset % (4 * kKiB), 0);
    EXPECT_LE(piece.size, 16 * kKiB);
    next += piece.size;
  }
  EXPECT_EQ(next, size);
  EXPECT_LE(dma.max_outstanding(), 64 * kKiB);
  EXPECT_EQ(pacer.stats().peak_inflight_bytes, 64 * kKiB);
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(RawDmaPacerTest, EarlierSubmissionsGoFirst) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 32 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  xla::Future<> first = pacer.Submit({{dma.Issuer(1), 64 * kKiB}});
  xla::Future<> second = pacer.Submit({{dma.Issuer(2), 64 * kKiB}});
  DrainInOrder(dma, 8);
  ABSL_EXPECT_OK(first.Await());
  ABSL_EXPECT_OK(second.Await());
  std::vector<int> order;
  for (const FakeDma::Issued& piece : dma.issued()) {
    order.push_back(piece.copy_id);
  }
  EXPECT_THAT(order, ::testing::ElementsAre(1, 1, 1, 1, 2, 2, 2, 2));
}

TEST(RawDmaPacerTest, ErrorResolvesOnlyAfterEveryPieceFinished) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 32 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  xla::Future<> done = pacer.Submit({{dma.Issuer(0), 48 * kKiB}});
  dma.WaitIssued(2);
  dma.CompleteNext(absl::InternalError("dma failed"));
  dma.WaitIssued(3);
  dma.CompleteNext();
  EXPECT_FALSE(done.IsReady());  // One piece is still on the wire.
  dma.CompleteNext();
  EXPECT_EQ(done.Await().code(), absl::StatusCode::kInternal);
}

TEST(RawDmaPacerTest, InvalidFutureFailsThePieceAndFreesItsWindow) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 32 * kKiB, .chunk_bytes = 16 * kKiB});
  // Three pieces: Submit issues two and the pacer thread the third, once
  // window space has been freed.
  RawDmaIssueFn invalid = [](int64_t /*offset*/, int64_t /*size*/) {
    return xla::Future<>();
  };
  EXPECT_THAT(pacer.Submit({{invalid, 48 * kKiB}}).Await(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("RawDmaPacer: issue function returned an "
                                 "invalid future for bytes [0, 16384)")));
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);

  // Nothing leaked: a later copy through the same window still completes.
  FakeDma dma;
  xla::Future<> done = pacer.Submit({{dma.Issuer(0), 32 * kKiB}});
  DrainInOrder(dma, 2);
  ABSL_EXPECT_OK(done.Await());
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(RawDmaPacerTest, KeepAliveOutlivesDroppedFuture) {
  std::optional<RawDmaPacer> pacer;
  pacer.emplace(RawDmaPacerOptions{.max_inflight_bytes = 16 * kKiB,
                                   .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  auto owned = std::make_shared<int>(7);
  std::weak_ptr<int> watch = owned;
  {
    xla::Future<> dropped =
        pacer->Submit({{dma.Issuer(0), 48 * kKiB}}, std::move(owned));
  }
  dma.WaitIssued(1);
  dma.CompleteNext();
  dma.WaitIssued(2);
  dma.CompleteNext();
  EXPECT_FALSE(watch.expired());
  dma.WaitIssued(3);
  dma.CompleteNext();
  // The last completion callback can run on the pacer thread (when the promise
  // is set before the pacer registers OnReady); destroying the pacer joins
  // that thread.
  pacer.reset();
  EXPECT_TRUE(watch.expired());
}

TEST(RawDmaPacerTest, DisabledIssuesWholeCopiesAtOnce) {
  RawDmaPacer pacer({.max_inflight_bytes = 0, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  xla::Future<> done =
      pacer.Submit({{dma.Issuer(0), 1024 * kKiB}, {dma.Issuer(1), 512 * kKiB}});
  // Issued synchronously on the caller, one request per copy.
  std::vector<FakeDma::Issued> issued = dma.issued();
  ASSERT_EQ(issued.size(), 2);
  EXPECT_EQ(issued[0].size, 1024 * kKiB);
  EXPECT_EQ(issued[1].size, 512 * kKiB);
  dma.CompleteNext();
  dma.CompleteNext();
  ABSL_EXPECT_OK(done.Await());
}

TEST(RawDmaPacerTest, PieceLargerThanWindowStillProgresses) {
  RawDmaPacer pacer({.max_inflight_bytes = 8 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  xla::Future<> done = pacer.Submit({{dma.Issuer(0), 32 * kKiB}});
  dma.WaitIssued(1);
  EXPECT_EQ(dma.issued().size(), 1);
  DrainInOrder(dma, 2);
  ABSL_EXPECT_OK(done.Await());
  EXPECT_EQ(dma.max_outstanding(), 16 * kKiB);
}

TEST(RawDmaPacerTest, EmptyCopiesCompleteImmediately) {
  RawDmaPacer pacer;
  FakeDma dma;
  ABSL_EXPECT_OK(pacer.Submit({}).Await());
  ABSL_EXPECT_OK(pacer.Submit({{dma.Issuer(0), 0}}).Await());
  EXPECT_TRUE(dma.issued().empty());
}

TEST(RawDmaPacerTest, NormalizesChunkToFourKiBMultiples) {
  EXPECT_EQ(RawDmaPacer::Normalize({.chunk_bytes = 5000}).chunk_bytes, 4096);
  EXPECT_EQ(RawDmaPacer::Normalize({.chunk_bytes = 100}).chunk_bytes, 4096);
  EXPECT_EQ(RawDmaPacer::Normalize({.chunk_bytes = 0}).chunk_bytes,
            RawDmaPacerOptions{}.chunk_bytes);
}

// Gives the pacer's worker thread time to act on what it was just handed;
// used only where the test checks that nothing more was issued.
void LetWorkerRun() { absl::SleepFor(absl::Milliseconds(50)); }

std::vector<int> CopyIds(FakeDma& dma) {
  std::vector<int> ids;
  for (const FakeDma::Issued& piece : dma.issued()) {
    ids.push_back(piece.copy_id);
  }
  return ids;
}

TEST(RawDmaPacerTest, CancelDropsQueuedPiecesAndResolvesAfterInFlight) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 16 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  auto cancellation = std::make_shared<RawDmaCancellation>();
  xla::Future<> cancelled = pacer.Submit({{dma.Issuer(1), 64 * kKiB}}, nullptr,
                                         {.cancellation = cancellation});
  xla::Future<> plain = pacer.Submit({{dma.Issuer(2), 32 * kKiB}});
  dma.WaitIssued(1);

  pacer.Cancel(cancellation);
  EXPECT_TRUE(cancellation->cancelled());
  LetWorkerRun();
  // The piece on the wire holds the cancelled submission open.
  EXPECT_FALSE(cancelled.IsReady());
  EXPECT_THAT(CopyIds(dma), ::testing::ElementsAre(1));

  dma.CompleteNext();
  EXPECT_THAT(cancelled.Await(), StatusIs(absl::StatusCode::kCancelled));
  // The other submission is untouched and goes next.
  DrainFrom(dma, 1, 3);
  ABSL_EXPECT_OK(plain.Await());
  EXPECT_THAT(CopyIds(dma), ::testing::ElementsAre(1, 2, 2));
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
}

TEST(RawDmaPacerTest, FailedPieceCancelsEverySubmissionSharingItsCancellation) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 16 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  auto cancellation = std::make_shared<RawDmaCancellation>();
  xla::Future<> first = pacer.Submit({{dma.Issuer(1), 32 * kKiB}}, nullptr,
                                     {.cancellation = cancellation});
  xla::Future<> second = pacer.Submit({{dma.Issuer(2), 32 * kKiB}}, nullptr,
                                      {.cancellation = cancellation});
  xla::Future<> plain = pacer.Submit({{dma.Issuer(3), 16 * kKiB}});
  dma.WaitIssued(1);

  dma.CompleteNext(absl::InternalError("dma failed"));
  EXPECT_THAT(first.Await(), StatusIs(absl::StatusCode::kInternal,
                                      HasSubstr("dma failed")));
  EXPECT_THAT(second.Await(), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(cancellation->cancelled());
  DrainFrom(dma, 1, 2);
  ABSL_EXPECT_OK(plain.Await());
  EXPECT_THAT(CopyIds(dma), ::testing::ElementsAre(1, 3));
}

// An issue function that holds the calling thread (the pacer's worker) in
// its device call until released.
class BlockingIssue {
 public:
  RawDmaIssueFn Fn() {
    return [this](int64_t /*offset*/, int64_t /*size*/) {
      absl::MutexLock lock(mu_);
      entered_ = true;
      mu_.Await(absl::Condition(&released_));
      return xla::Future<>(absl::OkStatus());
    };
  }
  void WaitEntered() {
    absl::MutexLock lock(mu_);
    mu_.Await(absl::Condition(&entered_));
  }
  void Release() {
    absl::MutexLock lock(mu_);
    released_ = true;
  }

 private:
  absl::Mutex mu_;
  bool entered_ ABSL_GUARDED_BY(mu_) = false;
  bool released_ ABSL_GUARDED_BY(mu_) = false;
};

TEST(RawDmaPacerTest, SubmissionAfterCancelQueuesNothingAndFailsOnTheWorker) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 64 * kKiB, .chunk_bytes = 16 * kKiB});
  BlockingIssue blocker;
  xla::Future<> held = pacer.Submit({{blocker.Fn(), 16 * kKiB}}, nullptr,
                                    {.issue_on_caller = false});
  blocker.WaitEntered();

  FakeDma dma;
  auto cancellation = std::make_shared<RawDmaCancellation>();
  pacer.Cancel(cancellation);
  xla::Future<> late = pacer.Submit({{dma.Issuer(1), 16 * kKiB}}, nullptr,
                                    {.cancellation = cancellation});
  // The worker is held, so nothing has set the future yet, and nothing was
  // queued.
  EXPECT_FALSE(late.IsReady());
  EXPECT_EQ(pacer.stats().pending_pieces, 0);
  absl::Mutex mu;
  std::optional<std::thread::id> set_on;
  late.OnReady([&](absl::Status status) {
    EXPECT_EQ(status.code(), absl::StatusCode::kCancelled);
    absl::MutexLock lock(mu);
    set_on = std::this_thread::get_id();
  });

  blocker.Release();
  ABSL_EXPECT_OK(held.Await());
  EXPECT_THAT(late.Await(), StatusIs(absl::StatusCode::kCancelled));
  {
    absl::MutexLock lock(mu);
    auto set = [&]() ABSL_SHARED_LOCKS_REQUIRED(mu) {
      return set_on.has_value();
    };
    mu.Await(absl::Condition(&set));
    EXPECT_NE(*set_on, std::this_thread::get_id());
  }
  EXPECT_TRUE(dma.issued().empty());
}

TEST(RawDmaPacerTest, CancelledPieceAlreadyTakenSkipsTheDeviceCall) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 64 * kKiB, .chunk_bytes = 16 * kKiB});
  BlockingIssue blocker;
  FakeDma dma;
  auto cancellation = std::make_shared<RawDmaCancellation>();
  // The worker takes both pieces in one batch and is held in the first one's
  // device call.
  xla::Future<> done =
      pacer.Submit({{blocker.Fn(), 16 * kKiB}, {dma.Issuer(2), 16 * kKiB}},
                   nullptr,
                   {.cancellation = cancellation, .issue_on_caller = false});
  blocker.WaitEntered();
  EXPECT_EQ(pacer.stats().pending_pieces, 0);

  pacer.Cancel(cancellation);
  blocker.Release();
  EXPECT_THAT(done.Await(), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_TRUE(dma.issued().empty());
  EXPECT_EQ(pacer.stats().inflight_bytes, 0);
}

TEST(RawDmaPacerTest, WorkerThreadIssuesWhenTheCallerMayNot) {
  RawDmaPacer pacer(
      {.max_inflight_bytes = 64 * kKiB, .chunk_bytes = 16 * kKiB});
  FakeDma dma;
  xla::Future<> done = pacer.Submit({{dma.Issuer(1), 48 * kKiB}}, nullptr,
                                    {.issue_on_caller = false});
  DrainInOrder(dma, 3);
  ABSL_EXPECT_OK(done.Await());
  for (const FakeDma::Issued& piece : dma.issued()) {
    EXPECT_NE(piece.thread, std::this_thread::get_id());
  }
}

constexpr char kMaxInflightBytesEnv[] = "TPU_RAIDEN_RAW_DMA_MAX_INFLIGHT_BYTES";
constexpr char kChunkBytesEnv[] = "TPU_RAIDEN_RAW_DMA_CHUNK_BYTES";
constexpr char kPoolH2dWindowEnv[] = "TPU_RAIDEN_POOL_H2D_MAX_INFLIGHT_BYTES";
constexpr char kPoolH2dChunkEnv[] = "TPU_RAIDEN_POOL_H2D_CHUNK_BYTES";

// Sets environment variable `name` to `value` (unsets it for nullptr) for the
// lifetime of the object, then restores its previous value.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, /*overwrite=*/1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (old_value_.has_value()) {
      setenv(name_.c_str(), old_value_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> old_value_;
};

// Matches RawDmaPacerOptions holding exactly these values.
::testing::Matcher<RawDmaPacerOptions> OptionsAre(int64_t max_inflight_bytes,
                                                  int64_t chunk_bytes) {
  return AllOf(
      Field("max_inflight_bytes", &RawDmaPacerOptions::max_inflight_bytes,
            max_inflight_bytes),
      Field("chunk_bytes", &RawDmaPacerOptions::chunk_bytes, chunk_bytes));
}

// The OptionsFromEnv tests never call Global(): it is a process singleton that
// reads the environment only once.
TEST(RawDmaPacerTest, OptionsFromEnvKeepsDefaultsWhenUnsetOrEmpty) {
  {
    ScopedEnv max_inflight(kMaxInflightBytesEnv, nullptr);
    ScopedEnv chunk(kChunkBytesEnv, nullptr);
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                IsOkAndHolds(OptionsAre(64 * kMiB, 16 * kMiB)));
  }
  {
    ScopedEnv max_inflight(kMaxInflightBytesEnv, "");
    ScopedEnv chunk(kChunkBytesEnv, "");
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                IsOkAndHolds(OptionsAre(64 * kMiB, 16 * kMiB)));
  }
}

TEST(RawDmaPacerTest, OptionsFromEnvParsesIntegers) {
  {
    ScopedEnv max_inflight(kMaxInflightBytesEnv, "0");
    ScopedEnv chunk(kChunkBytesEnv, "8388608");
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                IsOkAndHolds(OptionsAre(0, 8 * kMiB)));
  }
  {
    ScopedEnv max_inflight(kMaxInflightBytesEnv, "-1");
    ScopedEnv chunk(kChunkBytesEnv, nullptr);
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                IsOkAndHolds(OptionsAre(-1, 16 * kMiB)));
  }
}

TEST(RawDmaPacerTest, OptionsFromEnvRejectsMalformedValues) {
  for (const char* name : {kMaxInflightBytesEnv, kChunkBytesEnv}) {
    for (const char* value : {"16M", "abc", "1.5", "99999999999999999999"}) {
      ScopedEnv max_inflight(kMaxInflightBytesEnv, nullptr);
      ScopedEnv chunk(kChunkBytesEnv, nullptr);
      ScopedEnv malformed(name, value);
      EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr(absl::StrCat(name, "=\"", value, "\""))));
    }
  }
}

TEST(RawDmaPacerTest, PoolH2dWindowFromEnvIsZeroUnlessPositive) {
  for (const char* value : {static_cast<const char*>(nullptr), "", "0", "-5"}) {
    ScopedEnv window(kPoolH2dWindowEnv, value);
    EXPECT_THAT(RawDmaPacer::PoolH2dWindowFromEnv(), IsOkAndHolds(0));
  }
  ScopedEnv window(kPoolH2dWindowEnv, "2097152");
  EXPECT_THAT(RawDmaPacer::PoolH2dWindowFromEnv(), IsOkAndHolds(2 * kMiB));
}

// Each field is resolved on its own: a raw-DMA variable that is set rules,
// else the pool variable when pool pacing is on, else the default.
TEST(RawDmaPacerTest, PoolH2dVariablesFillWhatTheRawVariablesLeaveUnset) {
  struct Case {
    const char* raw_window;
    const char* raw_chunk;
    const char* pool_window;
    const char* pool_chunk;
    int64_t want_window;
    int64_t want_chunk;
  };
  for (const Case& c : std::vector<Case>{
           {nullptr, nullptr, "2097152", nullptr, 2 * kMiB, 1 * kMiB},
           {nullptr, nullptr, "2097152", "524288", 2 * kMiB, 512 * kKiB},
           {"8388608", nullptr, "2097152", nullptr, 8 * kMiB, 1 * kMiB},
           {nullptr, "4194304", "2097152", "524288", 2 * kMiB, 4 * kMiB},
           {"0", nullptr, "2097152", nullptr, 0, 1 * kMiB},
           {nullptr, nullptr, nullptr, "524288", 64 * kMiB, 16 * kMiB},
           {nullptr, nullptr, "0", "524288", 64 * kMiB, 16 * kMiB},
       }) {
    ScopedEnv raw_window(kMaxInflightBytesEnv, c.raw_window);
    ScopedEnv raw_chunk(kChunkBytesEnv, c.raw_chunk);
    ScopedEnv pool_window(kPoolH2dWindowEnv, c.pool_window);
    ScopedEnv pool_chunk(kPoolH2dChunkEnv, c.pool_chunk);
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                IsOkAndHolds(OptionsAre(c.want_window, c.want_chunk)))
        << "raw " << (c.raw_window ? c.raw_window : "-") << "/"
        << (c.raw_chunk ? c.raw_chunk : "-") << " pool "
        << (c.pool_window ? c.pool_window : "-") << "/"
        << (c.pool_chunk ? c.pool_chunk : "-");
  }
}

TEST(RawDmaPacerTest, PoolH2dVariablesRejectMalformedValues) {
  {
    ScopedEnv window(kPoolH2dWindowEnv, "2M");
    EXPECT_THAT(
        RawDmaPacer::PoolH2dWindowFromEnv(),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("TPU_RAIDEN_POOL_H2D_MAX_INFLIGHT_BYTES=\"2M\"")));
    EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  ScopedEnv window(kPoolH2dWindowEnv, "2097152");
  ScopedEnv chunk(kPoolH2dChunkEnv, "1M");
  EXPECT_THAT(RawDmaPacer::OptionsFromEnv(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("TPU_RAIDEN_POOL_H2D_CHUNK_BYTES=\"1M\"")));
}

}  // namespace
}  // namespace raiden
