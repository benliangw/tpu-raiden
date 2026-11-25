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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_RAW_DMA_PACER_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_RAW_DMA_PACER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "xla/future.h"

namespace raiden {

// Bounds how much raw DMA a process keeps queued on its TPU.
//
// Why: the TPU runtime runs a TensorCore's DMAs and program launches through
// one in-order queue, and a PJRT raw-buffer copy is handed to it as a single
// request for the whole range. Queueing N bytes of raw DMA therefore holds
// every program launched after it until those N bytes have crossed the host
// link (about 19 ms per GiB on TPU7x), and the runtime's completion reads
// wait behind the same queue, so the few launches libtpu admits at a time
// drain and the TensorCore idles ("kernel bubbles"). DMA on the sibling core
// of the same chip delays it too. Tensors copied with `.to()`
// (BufferFromHostBuffer) are also queued as one whole-buffer DMA each and
// delay kernels the same way.
//
// RawDmaPacer covers tpu_raiden's torch raw transfers, and the pool uploads
// (KVCacheManagerBase::H2dPoolBlocks) when TPU_RAIDEN_POOL_H2D_MAX_INFLIGHT_BYTES
// is positive, not `.to()`: it splits each copy into pieces of at most
// `chunk_bytes` and keeps at most `max_inflight_bytes` of them outstanding per
// process, first-in first-out across callers, so a launch queued behind raw
// DMA waits for at most one window of data.
struct RawDmaPacerOptions {
  // Upper bound on outstanding raw DMA bytes in this process. A value <= 0
  // disables pacing: every copy is issued at once as one request (the
  // pre-pacer behaviour). A single piece is always admitted when nothing is
  // in flight, so progress never depends on the limit.
  int64_t max_inflight_bytes = int64_t{64} << 20;
  // Copies larger than this are split into pieces of at most this size.
  // Normalized to a positive multiple of 4 KiB so every piece of a 4 KiB
  // aligned copy stays 4 KiB aligned.
  int64_t chunk_bytes = int64_t{16} << 20;
};

// Issues one piece covering bytes [offset, offset + size) of a copy (offsets
// relative to the copy's start) and returns its completion future.
using RawDmaIssueFn =
    std::function<xla::Future<>(int64_t offset, int64_t size)>;

struct RawDmaCopy {
  RawDmaIssueFn issue;
  int64_t size_bytes = 0;
};

// Drops the pieces not yet issued of every submission that carries it. Shared
// by the submissions of one receive, so a failure or an abort stops all of
// them; see RawDmaSubmitOptions.
class RawDmaCancellation {
 public:
  bool cancelled() const { return cancelled_.load(std::memory_order_acquire); }

 private:
  friend class RawDmaPacer;
  void Set() { cancelled_.store(true, std::memory_order_release); }

  std::atomic<bool> cancelled_{false};
};

struct RawDmaSubmitOptions {
  // When set, the submission's pieces not yet issued are dropped once it is
  // cancelled (RawDmaPacer::Cancel), and a failed piece of any submission
  // carrying it cancels it. A dropped piece, including one already taken for
  // issue but not yet handed to the device, counts as finished with a
  // CancelledError; the returned future still resolves only after every issued
  // piece has finished, and no piece is issued after it resolves. Null keeps
  // the plain behaviour: after a failure the remaining pieces are still issued.
  std::shared_ptr<RawDmaCancellation> cancellation;
  // False: every piece is issued by the pacer's worker thread, none on the
  // calling thread, so a submission made from a PJRT completion callback never
  // calls into the runtime from it.
  bool issue_on_caller = true;
};

struct RawDmaPacerStats {
  int64_t inflight_bytes = 0;
  int64_t peak_inflight_bytes = 0;
  int64_t pending_pieces = 0;
  int64_t issued_pieces = 0;
};

class RawDmaPacer {
 public:
  // The process-wide pacer used by the raw transfer APIs, created on first use
  // from OptionsFromEnv() and never destroyed. The environment is read once:
  // if either variable is set to a value that is not an integer, every call
  // returns the same InvalidArgumentError, and the raw transfers and pacing
  // calls that use this pacer raise.
  static absl::StatusOr<RawDmaPacer*> Global();

  // Reads the options from TPU_RAIDEN_RAW_DMA_MAX_INFLIGHT_BYTES and
  // TPU_RAIDEN_RAW_DMA_CHUNK_BYTES (bytes). An unset or empty variable keeps
  // the default above; a value absl::SimpleAtoi cannot parse as an int64_t
  // (e.g. "16M", "1.5") is an InvalidArgumentError naming the variable.
  // Parsed values are returned as is and mean what they mean in SetOptions():
  // a limit <= 0 disables pacing and chunk_bytes is normalized.
  // The process has one window, which pool uploads and raw transfers share.
  // When PoolH2dWindowFromEnv() is positive it supplies each field the raw
  // variables leave unset: max_inflight_bytes from it, chunk_bytes from
  // TPU_RAIDEN_POOL_H2D_CHUNK_BYTES (1 MiB when unset or empty). A raw
  // variable that is set rules its field.
  static absl::StatusOr<RawDmaPacerOptions> OptionsFromEnv();

  // TPU_RAIDEN_POOL_H2D_MAX_INFLIGHT_BYTES (bytes): when positive, pool
  // uploads go through Global(). Unset, empty or <= 0 returns 0 (pool uploads
  // unpaced); a malformed value is an InvalidArgumentError naming the
  // variable.
  static absl::StatusOr<int64_t> PoolH2dWindowFromEnv();

  explicit RawDmaPacer(RawDmaPacerOptions options = {});
  ~RawDmaPacer();

  RawDmaPacer(const RawDmaPacer&) = delete;
  RawDmaPacer& operator=(const RawDmaPacer&) = delete;

  // Queues `copies` behind everything submitted earlier and returns a future
  // that completes once every piece has completed; the first error wins, but
  // the future only resolves after all issued pieces have finished, so no DMA
  // outlives it. `keep_alive` (buffers, host memory) is released only then,
  // even if the caller drops the returned future. Pieces that fit the window
  // are issued on the calling thread; the rest are issued by the pacer thread
  // as earlier pieces complete.
  xla::Future<> Submit(std::vector<RawDmaCopy> copies,
                       std::shared_ptr<void> keep_alive = nullptr);
  // As above, with a cancellation and the issuing thread chosen by `options`.
  // A submission whose cancellation is already set queues nothing; its future
  // fails with a CancelledError, set on the worker thread.
  xla::Future<> Submit(std::vector<RawDmaCopy> copies,
                       std::shared_ptr<void> keep_alive,
                       RawDmaSubmitOptions options);

  // Sets `cancellation`. The worker thread then drops the queued pieces of
  // every submission carrying it and resolves those whose issued pieces have
  // all finished; nothing is resolved on the calling thread, so it may hold
  // locks the completion callbacks take. A piece the worker already took is
  // skipped before its device call.
  void Cancel(const std::shared_ptr<RawDmaCancellation>& cancellation);

  RawDmaPacerOptions options() const;
  // Applies to pieces issued from now on; queued pieces keep their split.
  void SetOptions(RawDmaPacerOptions options);

  RawDmaPacerStats stats() const;
  void ResetPeak();

  // Normalizes chunk_bytes as documented on RawDmaPacerOptions.
  static RawDmaPacerOptions Normalize(RawDmaPacerOptions options);

 private:
  struct Job;
  struct Piece {
    std::shared_ptr<Job> job;
    size_t copy_index = 0;
    int64_t offset = 0;
    int64_t size = 0;
  };

  // A finished submission's promise, set outside mu_.
  struct Resolution {
    xla::Promise<> promise;
    absl::Status status;
    std::shared_ptr<void> keep_alive;
  };

  // True when the front pending piece may be issued now.
  bool CanIssueFrontLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // True when the front pending piece belongs to a cancelled submission.
  bool FrontCancelledLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  bool WorkerShouldWakeLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Moves every pending piece that fits the window into `out` and accounts
  // for it as in flight. Stops at a piece of a cancelled submission, which
  // only the worker thread drops.
  void TakeIssuableLocked(std::vector<Piece>& out)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  // Drops every pending piece of a cancelled submission and collects the
  // submissions that thereby finished, with those cancelled before they were
  // queued.
  void DropCancelledLocked(std::vector<Resolution>& out)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  static void Resolve(std::vector<Resolution>& resolutions);
  // Issues pieces (never under mu_: a future may complete synchronously).
  void Issue(std::vector<Piece>& pieces);
  void OnPieceDone(const std::shared_ptr<Job>& job, int64_t size,
                   const absl::Status& status);
  void WorkerLoop();

  mutable absl::Mutex mu_;
  RawDmaPacerOptions options_ ABSL_GUARDED_BY(mu_);
  std::deque<Piece> pending_ ABSL_GUARDED_BY(mu_);
  int64_t inflight_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t peak_inflight_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t issued_pieces_ ABSL_GUARDED_BY(mu_) = 0;
  // Set by Cancel(), by a failed piece of a cancellable submission and by a
  // submission cancelled before it was queued; the worker thread then drops
  // the cancelled pieces wherever they are queued and resolves what finished.
  bool drop_requested_ ABSL_GUARDED_BY(mu_) = false;
  // Submissions cancelled before they were queued, resolved by the worker.
  std::vector<Resolution> cancelled_before_queued_ ABSL_GUARDED_BY(mu_);
  bool shutdown_ ABSL_GUARDED_BY(mu_) = false;
  std::thread worker_;
};

}  // namespace raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_RAW_DMA_PACER_H_
