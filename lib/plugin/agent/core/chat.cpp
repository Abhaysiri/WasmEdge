// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "core/chat.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace WasmEdge {
namespace Agent {

namespace {

using Clock = std::chrono::steady_clock;

inline constexpr size_t MaxErrorBodyBytes = 1024 * 1024;
inline constexpr std::chrono::seconds ErrorBodyTime{30};

// Stops the waits of an error body read once Cap passes.
class CappedWait final : public IoWait {
public:
  CappedWait(IoWait &Inner, Clock::time_point Cap) noexcept
      : Inner(Inner), Cap(Cap) {}

  WaitResult wait(uint64_t Handle, bool Write,
                  Clock::time_point Until) noexcept override {
    if (Clock::now() >= Cap) {
      Expired = true;
      return WaitResult::Cancelled;
    }
    const WaitResult Res = Inner.wait(Handle, Write, std::min(Until, Cap));
    if (Res == WaitResult::Ready && Clock::now() >= Cap) {
      Expired = true;
      return WaitResult::Cancelled;
    }
    return Res;
  }
  bool cancelled() const noexcept override { return Inner.cancelled(); }
  std::optional<ErrCode> abortCode() const noexcept override {
    return Inner.abortCode();
  }
  bool expired() const noexcept { return Expired; }

private:
  IoWait &Inner;
  Clock::time_point Cap;
  bool Expired = false;
};

RequestError startError(const HttpFailure &Failure,
                        const std::optional<std::string> &Key) {
  using Kind = HttpFailure::Kind;
  switch (Failure.Case) {
  case Kind::Cancelled:
  case Kind::Aborted:
    return requestError(RequestError::Kind::Cancelled,
                        "the call was cancelled");
  case Kind::Deadline:
  case Kind::TooLong:
    return requestError(RequestError::Kind::TimedOut,
                        "the deadline passed before the provider answered");
  default:
    return requestError(RequestError::Kind::TemporarilyUnavailable,
                        safeText(Failure.Detail, Key));
  }
}

// The body of an error response, at most 1 MiB and 30 s from the head; a
// failure or the deadline ends it early, a cancel or an abort fails it.
cxx20::expected<std::string, HttpFailure> errorBody(HttpExchange &Exchange,
                                                    IoWait &Wait) {
  CappedWait Capped(Wait, Clock::now() + ErrorBodyTime);
  std::string Body;
  while (Body.size() < MaxErrorBodyBytes) {
    auto Res = Exchange.read(Capped);
    if (!Res) {
      const auto Case = Res.error().Case;
      if (!Capped.expired() && (Case == HttpFailure::Kind::Cancelled ||
                                Case == HttpFailure::Kind::Aborted)) {
        return cxx20::unexpected(std::move(Res.error()));
      }
      break;
    }
    if (!*Res) {
      break;
    }
    Body += **Res;
  }
  if (Body.size() > MaxErrorBodyBytes) {
    Body.resize(MaxErrorBodyBytes);
  }
  return Body;
}

} // namespace

ChatCall::~ChatCall() noexcept = default;

cxx20::expected<std::unique_ptr<ChatCall>, RequestError>
ChatCall::start(std::shared_ptr<const ModelHandle> Model,
                const ChatRequest &Request, IoWait &Wait,
                Clock::time_point CallStart, HttpTimeouts Timeouts) {
  if (!Model) {
    return cxx20::unexpected(
        requestError(RequestError::Kind::Other, "no model"));
  }
  std::unique_ptr<ChatCall> Call(new ChatCall());
  Call->Model = std::move(Model);
  Call->Codec = makeCodec(Call->Model);
  auto Prepared = Call->Codec->prepare(Request);
  if (!Prepared) {
    return cxx20::unexpected(std::move(Prepared.error()));
  }
  Call->Prepared = std::move(*Prepared);
  const auto &Key = Call->Model->Key;
  {
    const HttpRequest &Http = Call->Prepared.Http;
    if (auto Encoded = encodeRequest(
            HttpRequest{Http.Method, Http.Target, Http.Headers, {}});
        !Encoded) {
      return cxx20::unexpected(requestError(RequestError::Kind::Other,
                                            safeText(Encoded.error(), Key)));
    }
  }

  std::optional<Clock::time_point> Deadline;
  if (const auto Ms = Request.Options.Meta.DeadlineMs) {
    Deadline = CallStart + std::chrono::milliseconds(*Ms);
    if (Clock::now() >= *Deadline) {
      return cxx20::unexpected(
          requestError(RequestError::Kind::TimedOut,
                       "the deadline passed before the call started"));
    }
  }

  auto Exchange =
      HttpExchange::start(Call->Prepared.Http, Wait, Timeouts, Deadline);
  std::string().swap(Call->Prepared.Http.Body);
  if (!Exchange) {
    return cxx20::unexpected(startError(Exchange.error(), Key));
  }
  const ResponseHead &Head = (*Exchange)->head();
  if (Head.Status < 200 || Head.Status > 299) {
    auto Body = errorBody(**Exchange, Wait);
    (*Exchange)->close();
    if (!Body) {
      return cxx20::unexpected(startError(Body.error(), Key));
    }
    return cxx20::unexpected(Call->Codec->classify(Head, *Body));
  }
  Call->Exchange = std::move(*Exchange);
  Call->Decoder = Call->Codec->decoder(Call->Prepared);
  return Call;
}

void ChatCall::end(
    cxx20::expected<Completion, GenerationError> Outcome) noexcept {
  if (Exchange) {
    Exchange->close();
  }
  if (!Result) {
    Result.emplace(std::move(Outcome));
  }
}

void ChatCall::fail(const HttpFailure &Failure) {
  using Kind = HttpFailure::Kind;
  switch (Failure.Case) {
  case Kind::Cancelled:
    end(cxx20::unexpected(generationError(GenerationError::Kind::Cancelled,
                                          "the call was cancelled")));
    return;
  case Kind::Aborted:
    Abort = Failure.Code;
    end(cxx20::unexpected(generationError(GenerationError::Kind::Cancelled,
                                          "the call was cancelled")));
    return;
  case Kind::Deadline:
  case Kind::TooLong:
    end(cxx20::unexpected(
        generationError(GenerationError::Kind::TimedOut,
                        safeText(Failure.Detail, Model->Key))));
    return;
  default:
    end(Decoder->finish(false));
    return;
  }
}

std::optional<std::vector<Chunk>> ChatCall::next(IoWait &Wait) {
  auto Cancelled = [this]() {
    end(cxx20::unexpected(generationError(GenerationError::Kind::Cancelled,
                                          "the call was cancelled")));
  };
  std::vector<Chunk> Out;
  while (!Result) {
    if (Cancel.load(std::memory_order_acquire)) {
      Cancelled();
      break;
    }
    auto Bytes = Exchange->read(Wait);
    if (Cancel.load(std::memory_order_acquire)) {
      Cancelled();
      break;
    }
    if (!Bytes) {
      fail(Bytes.error());
      break;
    }
    if (!*Bytes) {
      if (!SawEvent) {
        end(cxx20::unexpected(
            generationError(GenerationError::Kind::Other,
                            "the provider reply is not an event stream")));
      } else {
        end(Decoder->finish(true));
      }
      break;
    }
    std::vector<SseEvent> Events;
    if (auto Res = Parser.feed(**Bytes, Events); !Res) {
      end(cxx20::unexpected(generationError(
          GenerationError::Kind::Other, safeText(Res.error(), Model->Key))));
      break;
    }
    for (const auto &Event : Events) {
      SawEvent = true;
      if (auto Res = Decoder->onEvent(Event, Out); !Res) {
        end(cxx20::unexpected(std::move(Res.error())));
        break;
      }
      if (Decoder->done()) {
        end(Decoder->finish(true));
        break;
      }
    }
    if (!Out.empty()) {
      break;
    }
  }
  if (Out.empty()) {
    return std::nullopt;
  }
  if (!Prepared.Adaptations.empty()) {
    Out.front().Adaptations = std::move(Prepared.Adaptations);
    Prepared.Adaptations.clear();
  }
  return Out;
}

cxx20::expected<Completion, GenerationError> ChatCall::outcome() const {
  if (!Result) {
    return cxx20::unexpected(generationError(GenerationError::Kind::Other,
                                             "the reply has not finished yet"));
  }
  return *Result;
}

void ChatCall::cancel() noexcept {
  Cancel.store(true, std::memory_order_release);
}

std::optional<ErrCode> ChatCall::abortCode() const noexcept { return Abort; }

} // namespace Agent
} // namespace WasmEdge
