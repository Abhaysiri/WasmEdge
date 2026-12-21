// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "core/chat.h"
#include "core/models.h"
#include "core/net.h"
#include "testserver.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

namespace {

using namespace WasmEdge::Agent;
using namespace std::literals;
using AgentTest::ServerScript;
using AgentTest::ServerStep;
using AgentTest::TestServer;
using Clock = std::chrono::steady_clock;

std::shared_ptr<const ModelHandle> openModel(Provider Kind, uint16_t Port) {
  const std::string Base = "http://127.0.0.1:" + std::to_string(Port);
  ModelRegistry Reg(
      {ModelBinding{"m", Kind, "m",
                    Kind == Provider::OpenAI ? Base + "/v1" : Base}},
      {}, Credentials{});
  auto Res = Reg.open("m");
  EXPECT_TRUE(Res);
  return Res ? *Res : nullptr;
}

ChatRequest hello(std::optional<uint32_t> DeadlineMs = std::nullopt) {
  ChatRequest Request;
  Request.Messages.push_back(UserMessage{{TextContent{"Hi"}}, std::nullopt});
  Request.Options.Meta.DeadlineMs = DeadlineMs;
  return Request;
}

std::unique_ptr<PollWait> makeWait() {
  auto Res = PollWait::create();
  EXPECT_TRUE(Res);
  return Res ? std::move(*Res) : nullptr;
}

ServerScript respond(std::vector<ServerStep> Steps) {
  ServerScript Script;
  Script.Steps = std::move(Steps);
  return Script;
}

std::chrono::milliseconds since(Clock::time_point Start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                               Start);
}

constexpr std::string_view SseHead =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
constexpr std::string_view ChunkedSseHead =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    "Transfer-Encoding: chunked\r\n\r\n";

std::string chunked(std::string_view Data) {
  char Size[32];
  std::snprintf(Size, sizeof(Size), "%zx\r\n", Data.size());
  return std::string(Size) + std::string(Data) + "\r\n";
}

std::string textFrame(std::string_view Text) {
  return R"(data: {"model":"m","choices":[{"index":0,"delta":{"content":")" +
         std::string(Text) + "\"}}]}\n\n";
}

const std::string OpenAIStream =
    textFrame("He") + textFrame("llo") +
    R"(data: {"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})"
    "\n\ndata: [DONE]\n\n";

const std::string AnthropicStream =
    R"(event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":3,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" there"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}

event: message_stop
data: {"type":"message_stop"}

)";

// A wait that aborts its caller once Abort is set.
class AbortWait final : public IoWait {
public:
  WaitResult wait(uint64_t Handle, bool Write,
                  Clock::time_point Until) noexcept override {
    if (Abort) {
      return WaitResult::Aborted;
    }
    return Inner->wait(Handle, Write, Until);
  }
  bool cancelled() const noexcept override { return Inner->cancelled(); }
  std::optional<WasmEdge::ErrCode> abortCode() const noexcept override {
    if (Abort) {
      return WasmEdge::ErrCode::Value::Interrupted;
    }
    return std::nullopt;
  }

  std::unique_ptr<PollWait> Inner = makeWait();
  bool Abort = false;
};

std::string errorHead(size_t Length) {
  return "HTTP/1.1 500 Internal Server Error\r\n"
         "Content-Type: application/json\r\nContent-Length: " +
         std::to_string(Length) + "\r\n\r\n";
}

// The text of every text chunk, then the outcome.
struct Drained {
  std::vector<std::string> Texts;
  std::optional<cxx20::expected<Completion, GenerationError>> Outcome;
};

Drained drain(ChatCall &Call, IoWait &Wait) {
  Drained Out;
  while (auto Chunks = Call.next(Wait)) {
    EXPECT_FALSE(Chunks->empty());
    for (const auto &C : *Chunks) {
      if (const auto *Text = std::get_if<TextContent>(&C.Delta)) {
        Out.Texts.push_back(Text->Text);
      }
    }
  }
  Out.Outcome = Call.outcome();
  return Out;
}

// Test ChatCall.
// 1. An OpenAI stream gives its chunks, then the completion.
// 2. An Anthropic stream gives its chunks, then the completion.
// 3. A 401 gives not-authenticated from start.
// 4. A cut-off stream gives its chunk, then temporarily-unavailable.
// 5. A deadline with a silent server times out start.
// 6. A deadline after the head times out the generation.
// 7. A cancel during a wait, and a cancel after the completion.
// 8. A port with no listener gives temporarily-unavailable.
// 9. A server that does not close after [DONE].
// 10. A 2xx JSON body gives other.
// 11. A deadline that passed before start.
// 12. A null model.
// 13. A request that does not encode.
// 14. The request adaptations ride on the first chunk.
// 15. An abort after the head.
// 16. A 2 MiB error body.
// 17. An event over the SSE limit.
// 18. A deadline while the error body arrives.
TEST(AgentChatTest, Call) {
  // 1. An OpenAI stream gives its text chunks in order.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(std::string(SseHead)),
                           ServerStep::send(OpenAIStream)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    EXPECT_EQ(R.Texts, (std::vector<std::string>{"He", "llo"}));
    ASSERT_TRUE(R.Outcome && *R.Outcome) << R.Outcome->error().Text;
    EXPECT_EQ((*R.Outcome)->Finish.Case, FinishReason::Kind::Stop);
    const auto Seen = Server.requests();
    ASSERT_EQ(Seen.size(), 1u);
    EXPECT_EQ(Seen[0].Head.rfind("POST /v1/chat/completions HTTP/1.1\r\n", 0),
              0u);
  }

  // 2. An Anthropic stream gives its chunks.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(std::string(SseHead)),
                           ServerStep::send(AnthropicStream)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::Anthropic, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    EXPECT_EQ(R.Texts, (std::vector<std::string>{"Hi", " there"}));
    ASSERT_TRUE(R.Outcome && *R.Outcome) << R.Outcome->error().Text;
    EXPECT_EQ((*R.Outcome)->Finish.Case, FinishReason::Kind::Stop);
    const auto Seen = Server.requests();
    ASSERT_EQ(Seen.size(), 1u);
    EXPECT_EQ(Seen[0].Head.rfind("POST /v1/messages HTTP/1.1\r\n", 0), 0u);
  }

  // 3. A 401 gives not-authenticated from start.
  {
    TestServer Server;
    const std::string Body =
        R"({"error":{"message":"Incorrect API key","code":"invalid_api_key"}})";
    Server.expect(respond({ServerStep::send(
        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
        "Content-Length: " +
        std::to_string(Body.size()) + "\r\n\r\n" + Body)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::NotAuthenticated);
  }

  // 4. The server sends the head and one text frame, then closes.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(std::string(ChunkedSseHead)),
                           ServerStep::send(chunked(textFrame("Hi"))),
                           ServerStep::sleep(100ms), ServerStep::close()}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    EXPECT_EQ(R.Texts, (std::vector<std::string>{"Hi"}));
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case,
              GenerationError::Kind::TemporarilyUnavailable);
  }

  // 5. deadline-ms 200 with a server that never answers.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::sleep(30s)}));
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(200), *Wait, Start);
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::TimedOut);
    EXPECT_LT(since(Start), 5s);
  }

  // 6. deadline-ms 2000 with a server that sends the head, then waits.
  {
    TestServer Server;
    Server.expect(respond(
        {ServerStep::send(std::string(SseHead)), ServerStep::sleep(30s)}));
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(2000), *Wait, Start);
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case, GenerationError::Kind::TimedOut);
    EXPECT_LT(since(Start), 10s);
  }

  // 7. A cancel from a second thread while next waits.
  {
    TestServer Server;
    Server.expect(respond(
        {ServerStep::send(std::string(SseHead)), ServerStep::sleep(30s)}));
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Start);
    ASSERT_TRUE(Call) << Call.error().Text;
    ChatCall &Ref = **Call;
    std::thread Canceller([&Ref, &Wait]() {
      std::this_thread::sleep_for(100ms);
      Ref.cancel();
      Wait->cancel();
    });
    auto R = drain(Ref, *Wait);
    Canceller.join();
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case, GenerationError::Kind::Cancelled);
    EXPECT_FALSE(Ref.abortCode());
    EXPECT_LT(since(Start), 5s);
  }
  // 7. A cancel after the completion leaves the completion.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(std::string(SseHead)),
                           ServerStep::send(OpenAIStream)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    ASSERT_TRUE(R.Outcome && *R.Outcome);
    (*Call)->cancel();
    Wait->cancel();
    EXPECT_FALSE((*Call)->next(*Wait));
    EXPECT_TRUE((*Call)->outcome());
  }

  // 8. A port with no listener.
  {
    uint16_t Port = 0;
    {
      TestServer Closed;
      Port = Closed.port();
    }
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Port), hello(),
                                *Wait, Clock::now());
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::TemporarilyUnavailable);
  }

  // 9. The server sends a whole stream, then waits 30 s without closing.
  {
    TestServer Server;
    Server.expect(
        respond({ServerStep::send(std::string(SseHead)),
                 ServerStep::send(OpenAIStream), ServerStep::sleep(30s)}));
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Start);
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    ASSERT_TRUE(R.Outcome && *R.Outcome) << R.Outcome->error().Text;
    EXPECT_LT(since(Start), 5s);
  }

  // 10. A 2xx application/json body.
  {
    TestServer Server;
    const std::string Body = R"({"id":"x","choices":[]})";
    Server.expect(respond({ServerStep::send(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        "Content-Length: " +
        std::to_string(Body.size()) + "\r\n\r\n" + Body)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    EXPECT_TRUE(R.Texts.empty());
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case, GenerationError::Kind::Other);
    EXPECT_EQ(R.Outcome->error().Text,
              "the provider reply is not an event stream");
  }

  // 11. deadline-ms 1000 with CallStart 2 s in the past.
  {
    TestServer Server;
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(1000), *Wait, Start - 2s);
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::TimedOut);
    EXPECT_LT(since(Start), 1s);
    EXPECT_TRUE(Server.requests().empty());
  }

  // 12. A null model gives other.
  {
    auto Wait = makeWait();
    auto Call = ChatCall::start(nullptr, hello(), *Wait, Clock::now());
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::Other);
    EXPECT_EQ(Call.error().Text, "no model");
  }

  // 13. A host with a space gives other before any connection.
  {
    TestServer Server;
    auto Bad = std::make_shared<ModelHandle>(
        *openModel(Provider::OpenAI, Server.port()));
    Bad->Endpoint.Host = "bad host";
    auto Wait = makeWait();
    auto Call = ChatCall::start(Bad, hello(), *Wait, Clock::now());
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::Other);
    EXPECT_TRUE(Server.requests().empty());
  }

  // 14. A dropped attachment is reported on the first chunk only.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(std::string(SseHead)),
                           ServerStep::send(OpenAIStream)}));
    auto Request = hello();
    Attachment Csv;
    Csv.MediaType = "text/csv";
    Csv.Bytes = {'a'};
    std::get<UserMessage>(Request.Messages[0]).Content.push_back(Csv);
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                Request, *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    std::vector<Chunk> Chunks;
    while (auto Next = (*Call)->next(*Wait)) {
      Chunks.insert(Chunks.end(), Next->begin(), Next->end());
    }
    ASSERT_EQ(Chunks.size(), 2u);
    ASSERT_EQ(Chunks[0].Adaptations.size(), 1u);
    EXPECT_EQ(Chunks[0].Adaptations[0].Case, Adaptation::Kind::PartDropped);
    EXPECT_EQ(Chunks[0].Adaptations[0].Part, PartKind::Attachment);
    EXPECT_TRUE(Chunks[1].Adaptations.empty());
    auto Outcome = (*Call)->outcome();
    ASSERT_TRUE(Outcome);
    EXPECT_EQ(Outcome->Adaptations.size(), 1u);
  }

  // 15. An abort while next waits gives cancelled and the abort code.
  {
    TestServer Server;
    Server.expect(respond(
        {ServerStep::send(std::string(SseHead)), ServerStep::sleep(30s)}));
    AbortWait Wait;
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), Wait, Start);
    ASSERT_TRUE(Call) << Call.error().Text;
    Wait.Abort = true;
    auto R = drain(**Call, Wait);
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case, GenerationError::Kind::Cancelled);
    ASSERT_TRUE((*Call)->abortCode());
    EXPECT_EQ(*(*Call)->abortCode(), WasmEdge::ErrCode::Value::Interrupted);
    EXPECT_LT(since(Start), 5s);
  }

  // 16. A 500 with a 2 MiB body is read up to 1 MiB and classified.
  {
    TestServer Server;
    const std::string Body(2 * 1024 * 1024, 'x');
    Server.expect(respond({ServerStep::send(errorHead(Body.size()) + Body)}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::TemporarilyUnavailable);
    EXPECT_EQ(Call.error().Text, "HTTP 500");
  }

  // 17. A data line of more than 16 MiB gives other.
  {
    TestServer Server;
    Server.expect(respond(
        {ServerStep::send(std::string(SseHead)),
         ServerStep::send("data: " + std::string(17 * 1024 * 1024, 'x'))}));
    auto Wait = makeWait();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(), *Wait, Clock::now());
    ASSERT_TRUE(Call) << Call.error().Text;
    auto R = drain(**Call, *Wait);
    ASSERT_TRUE(R.Outcome && !*R.Outcome);
    EXPECT_EQ(R.Outcome->error().Case, GenerationError::Kind::Other);
  }

  // 18. deadline-ms 500 with a 500 head and a body that stalls.
  {
    TestServer Server;
    Server.expect(respond({ServerStep::send(errorHead(100) + R"({"error":)"),
                           ServerStep::sleep(30s)}));
    auto Wait = makeWait();
    const auto Start = Clock::now();
    auto Call = ChatCall::start(openModel(Provider::OpenAI, Server.port()),
                                hello(500), *Wait, Start);
    ASSERT_FALSE(Call);
    EXPECT_EQ(Call.error().Case, RequestError::Kind::TemporarilyUnavailable);
    EXPECT_LT(since(Start), 5s);
  }
}

} // namespace
