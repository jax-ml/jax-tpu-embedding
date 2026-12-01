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
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "include/grpc/grpc_security_constants.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/auth_context.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/credentials.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/server_credentials.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/tls_certificate_provider.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/tls_certificate_verifier.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/security/tls_credentials_options.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/support/status.h"  // from @com_github_grpc_grpc
#include "include/grpcpp/support/string_ref.h"  // from @com_github_grpc_grpc

namespace jax_sc_embedding {
namespace rpc {
namespace {

constexpr unsigned int kCertRefreshIntervalSec = 600;

struct MtlsConfig {
  std::string cert_file;
  std::string key_file;
  std::string ca_file;
  std::string peer_uri_prefix;
};

// An ExternalCertificateVerifier that accepts the peer iff any URI SAN of
// the peer's leaf certificate starts with `prefix`.
class UriSanPrefixVerifier
    : public ::grpc::experimental::ExternalCertificateVerifier {
 public:
  explicit UriSanPrefixVerifier(std::string prefix)
      : prefix_(std::move(prefix)) {}

  bool Verify(::grpc::experimental::TlsCustomVerificationCheckRequest* request,
              std::function<void(::grpc::Status)> callback,
              ::grpc::Status* sync_status) override {
    std::vector<::grpc::string_ref> uri_names = request->uri_names();
    for (const ::grpc::string_ref& uri_name : uri_names) {
      if (absl::StartsWith(absl::string_view(uri_name.data(), uri_name.size()),
                           prefix_)) {
        *sync_status = ::grpc::Status::OK;
        return true;
      }
    }
    *sync_status = ::grpc::Status(
        ::grpc::StatusCode::UNAUTHENTICATED,
        absl::StrCat(
            "TLS peer verification failed: no URI SAN with required prefix \"",
            prefix_, "\"; peer URI SANs: [",
            absl::StrJoin(
                uri_names, ", ",
                [](std::string* out, const ::grpc::string_ref& uri_name) {
                  absl::StrAppend(
                      out, absl::string_view(uri_name.data(), uri_name.size()));
                }),
            "]"));
    return true;  // Verification completed synchronously.
  }

  void Cancel(::grpc::experimental::TlsCustomVerificationCheckRequest* request)
      override {
    // Verify() completes synchronously, so there is never a pending check to
    // cancel.
  }

 private:
  const std::string prefix_;
};

std::string GetEnvString(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

bool ShouldVerifySecureCredentials() {
  std::string raw = GetEnvString("JAX_DISTRIBUTED_VERIFY_SECURE_CREDENTIALS");
  if (raw.empty()) {
    return false;
  }
  bool parsed = false;
  ABSL_QCHECK(absl::SimpleAtob(raw, &parsed))
      << "Invalid boolean value for JAX_DISTRIBUTED_VERIFY_SECURE_CREDENTIALS: "
      << raw;
  return parsed;
}

void ValidateReadableFile(absl::string_view role, const std::string& path) {
  std::ifstream file(path);
  ABSL_QCHECK(file.good()) << "Cannot open mTLS " << role << " file: " << path;
}

std::optional<MtlsConfig> LoadMtlsConfigFromEnv() {
  MtlsConfig config{
      .cert_file = GetEnvString("JAX_MTLS_CERT_FILE"),
      .key_file = GetEnvString("JAX_MTLS_KEY_FILE"),
      .ca_file = GetEnvString("JAX_MTLS_CA_FILE"),
      .peer_uri_prefix = GetEnvString("JAX_MTLS_PEER_URI_PREFIX"),
  };
  const bool any_set = !config.cert_file.empty() || !config.key_file.empty() ||
                       !config.ca_file.empty() ||
                       !config.peer_uri_prefix.empty();
  if (!any_set) {
    ABSL_QCHECK(!ShouldVerifySecureCredentials())
        << "JAX_DISTRIBUTED_VERIFY_SECURE_CREDENTIALS is enabled, but mTLS "
           "environment variables (JAX_MTLS_CERT_FILE, JAX_MTLS_KEY_FILE, "
           "JAX_MTLS_CA_FILE) are not set. Refusing to fall back to insecure "
           "gRPC credentials.";
    return std::nullopt;
  }

  ABSL_QCHECK(!config.cert_file.empty() && !config.key_file.empty() &&
              !config.ca_file.empty())
      << "Partial mTLS configuration detected. When enabling mTLS, all of "
         "JAX_MTLS_CERT_FILE, JAX_MTLS_KEY_FILE, and JAX_MTLS_CA_FILE must be "
         "set and non-empty (got cert_file="
      << (config.cert_file.empty() ? "<unset>" : "<set>")
      << ", key_file=" << (config.key_file.empty() ? "<unset>" : "<set>")
      << ", ca_file=" << (config.ca_file.empty() ? "<unset>" : "<set>")
      << ", peer_uri_prefix="
      << (config.peer_uri_prefix.empty() ? "<unset>" : "<set>") << ").";

  if (!config.peer_uri_prefix.empty()) {
    ABSL_QCHECK(absl::EndsWith(config.peer_uri_prefix, "/"))
        << "JAX_MTLS_PEER_URI_PREFIX must end with '/', e.g. "
           "\"spiffe://example.org/\", to avoid accepting "
           "\"spiffe://example.org.evil/...\". Got \""
        << config.peer_uri_prefix << "\"";
  }

  ValidateReadableFile("certificate (JAX_MTLS_CERT_FILE)", config.cert_file);
  ValidateReadableFile("private key (JAX_MTLS_KEY_FILE)", config.key_file);
  ValidateReadableFile("root CA (JAX_MTLS_CA_FILE)", config.ca_file);
  return config;
}

}  // namespace

// Returns mTLS credentials when JAX_MTLS_{CERT,KEY,CA}_FILE are configured,
// otherwise falls back to insecure credentials for open-source builds.
std::shared_ptr<::grpc::ServerCredentials> GetDefaultServerCredentials() {
  std::optional<MtlsConfig> config = LoadMtlsConfigFromEnv();
  if (config.has_value()) {
    auto cert_provider =
        std::make_shared<::grpc::experimental::FileWatcherCertificateProvider>(
            /*private_key_path=*/config->key_file,
            /*identity_certificate_path=*/config->cert_file,
            /*root_cert_path=*/config->ca_file,
            /*refresh_interval_sec=*/kCertRefreshIntervalSec);
    ::grpc::experimental::TlsServerCredentialsOptions options(
        std::move(cert_provider));
    options.watch_root_certs();
    options.watch_identity_key_cert_pairs();
    // Mutual TLS: the client must present a certificate that verifies against
    // the configured root CA.
    options.set_cert_request_type(
        GRPC_SSL_REQUEST_AND_REQUIRE_CLIENT_CERTIFICATE_AND_VERIFY);
    if (!config->peer_uri_prefix.empty()) {
      options.set_certificate_verifier(
          ::grpc::experimental::ExternalCertificateVerifier::Create<
              UriSanPrefixVerifier>(config->peer_uri_prefix));
    }
    ABSL_LOG(INFO) << "Using mTLS gRPC server credentials (peer_uri_prefix: \""
                   << config->peer_uri_prefix << "\").";
    return ::grpc::experimental::TlsServerCredentials(options);
  }
  return ::grpc::InsecureServerCredentials();
}

// Returns mTLS credentials when JAX_MTLS_{CERT,KEY,CA}_FILE are configured,
// otherwise falls back to insecure credentials for open-source builds.
std::shared_ptr<::grpc::ChannelCredentials> GetDefaultChannelCredentials() {
  std::optional<MtlsConfig> config = LoadMtlsConfigFromEnv();
  if (config.has_value()) {
    auto cert_provider =
        std::make_shared<::grpc::experimental::FileWatcherCertificateProvider>(
            /*private_key_path=*/config->key_file,
            /*identity_certificate_path=*/config->cert_file,
            /*root_cert_path=*/config->ca_file,
            /*refresh_interval_sec=*/kCertRefreshIntervalSec);
    ::grpc::experimental::TlsChannelCredentialsOptions options;
    options.set_certificate_provider(std::move(cert_provider));
    options.watch_root_certs();
    options.watch_identity_key_cert_pairs();
    options.set_verify_server_certs(true);
    if (!config->peer_uri_prefix.empty()) {
      // Replaces gRPC's default HostNameCertificateVerifier.
      options.set_certificate_verifier(
          ::grpc::experimental::ExternalCertificateVerifier::Create<
              UriSanPrefixVerifier>(config->peer_uri_prefix));
      options.set_check_call_host(false);
    }
    ABSL_LOG(INFO) << "Using mTLS gRPC channel credentials (peer_uri_prefix: \""
                   << config->peer_uri_prefix << "\").";
    return ::grpc::experimental::TlsCredentials(options);
  }
  return ::grpc::InsecureChannelCredentials();
}

::grpc::Status AuthorizePeer(const ::grpc::AuthContext* /*auth_context*/) {
  return ::grpc::Status::OK;
}

}  // namespace rpc
}  // namespace jax_sc_embedding
