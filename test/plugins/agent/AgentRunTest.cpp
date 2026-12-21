// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "agentrig.h"
#include "common/span.h"
#include "common/types.h"
#include "core/freeform.h"
#include "core/inference.h"
#include "core/run.h"
#include "testserver.h"
#include "wit/lines.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace WasmEdge;
using namespace WasmEdge::Agent;
using namespace std::literals;
using AgentTest::AgentRig;
using AgentTest::makeModels;
using AgentTest::runAgent;
using AgentTest::ServerScript;
using AgentTest::ServerStep;
using AgentTest::TestServer;

// The fixture agents; see fixtures/agent.wat and fixtures/build.sh.
#include "fixtures/agentfixtures.inc"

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

ServerScript respond(std::vector<ServerStep> Steps) {
  ServerScript Script;
  Script.Steps = std::move(Steps);
  return Script;
}

// The two text pieces of the hello reply, H-e-l and lo; the first is built
// from parts so that codespell does not read it as a typo.
const std::vector<std::string> HelloPieces{std::string("H") + "el", "lo"};

// The hello pieces, a stop frame and [DONE].
ServerScript helloScript() {
  return respond({ServerStep::send(std::string(SseHead)),
                  ServerStep::send(
                      textFrame(HelloPieces[0]) + textFrame(HelloPieces[1]) +
                      R"(data: {"model":"m","choices":[{"index":0,"delta":{},)"
                      R"("finish_reason":"stop"}]})"
                      "\n\ndata: [DONE]\n\n")});
}

AgentRig serverRig(const TestServer &Server) {
  return AgentRig(makeModels(
      "m", "http://127.0.0.1:" + std::to_string(Server.port()) + "/v1"));
}

std::string feedAll(std::string_view Text, size_t Step) {
  FreeformUnwrapper Unwrap;
  std::string Out;
  for (size_t I = 0; I < Text.size(); I += Step) {
    Out += Unwrap.feed(Text.substr(I, Step));
  }
  return Out;
}

template <typename L> void checkChat(Span<const Byte> Wasm) {
  // The server streams the hello pieces and [DONE].
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(Wasm));
    Server.expect(helloScript());
    auto Res = runAgent<L>(Rig, "c1", "hello");
    EXPECT_EQ(Res.Texts, HelloPieces);
    ASSERT_TRUE(Res.Outcome);
    ASSERT_TRUE(*Res.Outcome);
    EXPECT_EQ((*Res.Outcome)->End.Case, Finish::Kind::Done);
    const auto Seen = Server.requests();
    ASSERT_EQ(Seen.size(), 1U);
    EXPECT_EQ(Seen[0].Head.rfind("POST /v1/chat/completions HTTP/1.1\r\n", 0),
              0U);
  }

  // A 401 gives model-refused with not-authenticated.
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(Wasm));
    const std::string Body =
        R"({"error":{"message":"Incorrect API key","code":"invalid_api_key"}})";
    Server.expect(respond({ServerStep::send(
        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
        "Content-Length: " +
        std::to_string(Body.size()) + "\r\n\r\n" + Body)}));
    auto Res = runAgent<L>(Rig, "c2", "hello");
    ASSERT_TRUE(Res.Outcome);
    ASSERT_FALSE(*Res.Outcome);
    EXPECT_EQ(Res.Outcome->error().Case, RunError::Kind::ModelRefused);
    EXPECT_EQ(Res.Outcome->error().Refused.Case,
              RequestError::Kind::NotAuthenticated);
  }

  // A stream cut after one frame gives model-failed.
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(Wasm));
    Server.expect(respond({ServerStep::send(std::string(ChunkedSseHead)),
                           ServerStep::send(chunked(textFrame("Hi"))),
                           ServerStep::sleep(100ms), ServerStep::close()}));
    auto Res = runAgent<L>(Rig, "c3", "hello");
    EXPECT_EQ(Res.Texts, (std::vector<std::string>{"Hi"}));
    ASSERT_TRUE(Res.Outcome);
    ASSERT_FALSE(*Res.Outcome);
    EXPECT_EQ(Res.Outcome->error().Case, RunError::Kind::ModelFailed);
    EXPECT_EQ(Res.Outcome->error().Failure.Case,
              GenerationError::Kind::TemporarilyUnavailable);
  }

  // A drop of the events ends the call and closes the connection.
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(Wasm));
    std::vector<ServerStep> Steps{ServerStep::send(std::string(SseHead))};
    for (int I = 0; I < 300; ++I) {
      Steps.push_back(ServerStep::send(textFrame("x")));
      Steps.push_back(ServerStep::sleep(100ms));
    }
    Server.expect(respond(std::move(Steps)));
    auto Res = runAgent<L>(Rig, "c4", "hello", std::nullopt, 1);
    EXPECT_EQ(Res.Texts, (std::vector<std::string>{"x"}));
    ASSERT_TRUE(Res.Outcome);
    ASSERT_FALSE(*Res.Outcome);
    EXPECT_EQ(Res.Outcome->error().Case, RunError::Kind::Cancelled);
    EXPECT_EQ(Server.requests().size(), 1U);
    ASSERT_TRUE(Res.DroppedAt);
    EXPECT_LT(std::chrono::steady_clock::now() - *Res.DroppedAt, 2s);
  }

  // A message that ends with ? finishes input-required.
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(Wasm));
    Server.expect(helloScript());
    auto Res = runAgent<L>(Rig, "c5", "hello?");
    ASSERT_TRUE(Res.Outcome);
    ASSERT_TRUE(*Res.Outcome);
    EXPECT_EQ((*Res.Outcome)->End.Case, Finish::Kind::InputRequired);
  }
}

TEST(AgentRunTest, Freeform) {
  // Test FreeformUnwrapper.
  // 1. {"input":"a\"b\n"} fed whole gives a"b and a real newline.
  // 2. The same text fed one byte at a time gives the same result.
  // 3. { "input" : "\u00e9"} gives é, also split inside the escape.
  // 4. {"other":1} gives nothing.
  constexpr std::string_view Escaped = R"({"input":"a\"b\n"})";
  constexpr std::string_view Unicode = R"({ "input" : "\u00e9"})";

  // Fed whole.
  EXPECT_EQ(feedAll(Escaped, Escaped.size()), "a\"b\n");
  EXPECT_EQ(FreeformUnwrapper().feed(R"({"input":"c\\d\/"})"), "c\\d/");

  // Fed one byte at a time.
  EXPECT_EQ(feedAll(Escaped, 1), "a\"b\n");

  // A \u escape, whole and split.
  EXPECT_EQ(feedAll(Unicode, Unicode.size()), "\xc3\xa9");
  EXPECT_EQ(feedAll(Unicode, 1), "\xc3\xa9");
  EXPECT_EQ(feedAll(Unicode, 3), "\xc3\xa9");
  EXPECT_EQ(feedAll(R"({"input":"\ud83d\ude00"})", 1), "\xf0\x9f\x98\x80");

  // A raw UTF-8 character split between pieces comes out whole.
  {
    FreeformUnwrapper Unwrap;
    EXPECT_EQ(Unwrap.feed("{\"input\":\"\xc3"), "");
    EXPECT_EQ(Unwrap.feed("\xa9\"}"), "\xc3\xa9");
  }

  // Another shape gives nothing, and so does text after the value.
  EXPECT_EQ(feedAll(R"({"other":1})", 1), "");
  EXPECT_EQ(FreeformUnwrapper().feed(R"({"input":"a"} "b")"), "a");
}

TEST(AgentRunTest, Chat) {
  // Test chat, for both fixtures, with default bound to a test server.
  // 1. The pieces H-e-l and lo, then [DONE], give one text-delta for each
  //    and finish done.
  // 2. A 401 gives model-refused with not-authenticated.
  // 3. The head, one frame and a close give model-failed with
  //    temporarily-unavailable.
  // 4. A drop of the events after the first one closes the connection
  //    within 2 s, and the outcome is cancelled.
  // 5. A message that ends with ? finishes input-required.
  // 6. A 0.4 run and a 0.5 run in turn in one store reach the same server.
  checkChat<Line04>(AgentFixture04);
  checkChat<Line05>(AgentFixture05);

  // Both lines in one store.
  {
    TestServer Server;
    AgentRig Rig = serverRig(Server);
    ASSERT_TRUE(Rig.load(AgentFixture04));
    Server.expect(helloScript());
    auto Res04 = runAgent<Line04>(Rig, "b1", "hello");
    EXPECT_EQ(Res04.Texts, HelloPieces);
    ASSERT_TRUE(Rig.load(AgentFixture05));
    Server.expect(helloScript());
    auto Res05 = runAgent<Line05>(Rig, "b2", "hello");
    EXPECT_EQ(Res05.Texts, HelloPieces);
    EXPECT_EQ(Server.requests().size(), 2U);
  }
}

} // namespace
