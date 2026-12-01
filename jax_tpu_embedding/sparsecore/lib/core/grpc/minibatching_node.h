// Copyright 2024 The JAX SC Authors.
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
#ifndef JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_GRPC_MINIBATCHING_NODE_H_
#define JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_GRPC_MINIBATCHING_NODE_H_

#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/log/check.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "include/grpcpp/server.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/server_builder.h"  // from @com_github_grpc_grpc
#include "jax_tpu_embedding/sparsecore/lib/core/all_reduce_interface.h"
#include "jax_tpu_embedding/sparsecore/lib/core/grpc/all_reduce_interface.h"
#include "jax_tpu_embedding/sparsecore/lib/core/grpc/all_reduce_service_impl.h"
#include "jax_tpu_embedding/sparsecore/lib/core/grpc/grpc_credentials.h"
#include "tsl/platform/env.h"  // from @tsl

namespace jax_sc_embedding {
namespace rpc {

// This class encapsulates the gRPC server and client-side interface required
// for performing all-reduce operations across multiple hosts in a minibatching
// setup. It initializes an `AllReduceServiceImpl` to handle incoming
// All-Reduce RPCs from other peers and a `GrpcAllReduceInterface` to
// initiate All-Reduce RPCs to other peers.
class MinibatchingNode {
 public:
  MinibatchingNode(int task_id, int num_tasks,
                   std::vector<std::string> peer_addresses,
                   int minibatching_port, int threads_per_task = 1,
                   tsl::Env* env = tsl::Env::Default(),
                   absl::string_view bind_address = "")
      : all_reduce_service_(std::make_shared<AllReduceServiceImpl>(
            task_id, num_tasks, threads_per_task, env)),
        all_reduce_interface_(std::make_unique<GrpcAllReduceInterface>(
            std::move(peer_addresses), task_id, num_tasks,
            all_reduce_service_.get(), threads_per_task)) {
    if (num_tasks > 1) {
      const std::string server_address = absl::StrCat(
          ResolveBindAddress(bind_address), ":", minibatching_port);
      all_reduce_server_ =
          ::grpc::ServerBuilder()
              .AddListeningPort(server_address, GetDefaultServerCredentials())
              .RegisterService(all_reduce_service_.get())
              .BuildAndStart();
      CHECK(all_reduce_server_ != nullptr)
          << "Failed to start MinibatchingNode gRPC server on "
          << server_address;
    }
  }

  AllReduceInterface* GetAllReduceInterface() ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return all_reduce_interface_.get();
  }

  // Only for testing.
  int GetActiveStatesCount() const {
    return all_reduce_service_->GetActiveStatesCount();
  }

 private:
  static std::string ResolveBindAddress(absl::string_view bind_address) {
    if (!bind_address.empty()) {
      return std::string(bind_address);
    }
    const char* env_bind_address =
        std::getenv("JAX_SC_MINIBATCHING_BIND_ADDRESS");
    if (env_bind_address != nullptr && env_bind_address[0] != '\0') {
      return std::string(env_bind_address);
    }
    return "[::]";
  }

  std::shared_ptr<AllReduceServiceImpl> all_reduce_service_;
  std::unique_ptr<rpc::GrpcAllReduceInterface> all_reduce_interface_;
  std::unique_ptr<::grpc::Server> all_reduce_server_;
};
}  // namespace rpc
}  // namespace jax_sc_embedding

#endif  // JAX_TPU_EMBEDDING_SPARSECORE_LIB_CORE_GRPC_MINIBATCHING_NODE_H_
