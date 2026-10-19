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

#ifndef THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_CONTROLLER_GRPC_LIMITS_H_
#define THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_CONTROLLER_GRPC_LIMITS_H_

#include <memory>
#include <string>

#include "grpcpp/create_channel.h"
#include "grpcpp/security/credentials.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/support/channel_arguments.h"

namespace tpu_raiden {
namespace controller {

// Largest message on the controller and worker gRPC services, both ways. A
// pool-reshard TransferProgram grows with the request's pages and pools (a
// per-layer-tag PP producer at 386 pages measured 4.2 MB, past gRPC's 4 MiB
// receive default), so the limit is the control plane's 64 MiB.
inline constexpr int kControllerGrpcMaxMessageBytes = 64 * 1024 * 1024;

// An insecure channel to `target` with kControllerGrpcMaxMessageBytes both ways.
inline std::shared_ptr<grpc::Channel> CreateControllerChannel(
    const std::string& target) {
  grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(kControllerGrpcMaxMessageBytes);
  args.SetMaxSendMessageSize(kControllerGrpcMaxMessageBytes);
  return grpc::CreateCustomChannel(target, grpc::InsecureChannelCredentials(),
                                   args);
}

// Applies kControllerGrpcMaxMessageBytes to a server.
inline void SetControllerMessageLimits(grpc::ServerBuilder& builder) {
  builder.SetMaxReceiveMessageSize(kControllerGrpcMaxMessageBytes);
  builder.SetMaxSendMessageSize(kControllerGrpcMaxMessageBytes);
}

}  // namespace controller
}  // namespace tpu_raiden

#endif  // THIRD_PARTY_TPU_RAIDEN_TPU_SYNC_CORE_CONTROLLER_GRPC_LIMITS_H_
