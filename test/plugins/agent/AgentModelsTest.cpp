// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "core/models.h"

#include <algorithm>
#include <cstdlib>
#include <gtest/gtest.h>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace WasmEdge::Agent;

ModelBinding bind(std::string Alias, Provider Kind, std::string Model,
                  std::optional<std::string> Url = std::nullopt) {
  return ModelBinding{std::move(Alias), Kind, std::move(Model), std::move(Url)};
}

ModelRegistry makeRegistry(std::vector<ModelBinding> Bindings,
                           std::map<std::string, ModelInfo> Infos = {},
                           Credentials Keys = {}) {
  return ModelRegistry(std::move(Bindings), std::move(Infos), std::move(Keys));
}

bool has(const ModelDescription &Desc, RequestOption Option) {
  return std::find(Desc.SupportedOptions->begin(), Desc.SupportedOptions->end(),
                   Option) != Desc.SupportedOptions->end();
}

class EnvGuard {
public:
  EnvGuard(const char *Name, const char *Value) : Name(Name) {
    if (const char *Old = std::getenv(Name)) {
      Saved = Old;
    }
    setenv(Name, Value, 1);
  }
  ~EnvGuard() {
    if (Saved) {
      setenv(Name, Saved->c_str(), 1);
    } else {
      unsetenv(Name);
    }
  }

private:
  const char *Name;
  std::optional<std::string> Saved;
};

TEST(AgentModelsTest, Open) {
  // Test opening a model alias.
  // 1. The default OpenAI endpoint with a key.
  // 2. A custom loopback URL with no key.
  // 3. An unknown alias.
  // 4. A key with a plain http URL.
  // 5. No key with the default endpoint.
  // 6. Keys from the environment.
  // 7. A custom https URL with no key.
  // 8. A base URL with a query.
  // 9. An alias over 256 bytes.

  // A key opens the default OpenAI endpoint.
  {
    Credentials Keys;
    Keys.OpenAI = "sk-secret";
    auto Reg =
        makeRegistry({bind("default", Provider::OpenAI, "gpt-4o")}, {}, Keys);
    auto Res = Reg.open("default");
    ASSERT_TRUE(Res);
    EXPECT_TRUE((*Res)->Endpoint.Tls);
    EXPECT_EQ((*Res)->Endpoint.Host, "api.openai.com");
    EXPECT_EQ((*Res)->Endpoint.Path, "/v1/chat/completions");
    EXPECT_EQ((*Res)->Key, "sk-secret");
  }

  // A loopback URL needs no key.
  {
    auto Reg = makeRegistry({bind("a", Provider::Anthropic, "claude-opus-5-5",
                                  "http://127.0.0.1:9/")});
    auto Res = Reg.open("a");
    ASSERT_TRUE(Res);
    EXPECT_FALSE((*Res)->Endpoint.Tls);
    EXPECT_EQ((*Res)->Endpoint.Port, 9);
    EXPECT_EQ((*Res)->Endpoint.Path, "/v1/messages");
    EXPECT_FALSE((*Res)->Key);
  }

  // An unknown alias.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "m")});
    auto Res = Reg.open("b");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error().Case, OpenError::Kind::UnknownAlias);
    EXPECT_EQ(Res.error().Text, "b");
  }

  // A key is never sent over plain http to a remote host.
  {
    Credentials Keys;
    Keys.OpenAI = "sk-secret";
    auto Reg = makeRegistry(
        {bind("a", Provider::OpenAI, "m", "http://example.com")}, {}, Keys);
    auto Res = Reg.open("a");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error().Case, OpenError::Kind::Denied);
    EXPECT_EQ(Res.error().Text,
              "refusing to send the API key over plain http to example.com");
    EXPECT_EQ(Res.error().Text.find("sk-secret"), std::string::npos);
  }

  // No key with the default endpoint.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "gpt-4o")});
    auto Res = Reg.open("a");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error().Case, OpenError::Kind::Unavailable);
    EXPECT_EQ(Res.error().Text, "OPENAI_API_KEY is not set");
    auto Reg2 = makeRegistry({bind("a", Provider::Anthropic, "claude-opus-5")});
    auto Res2 = Reg2.open("a");
    ASSERT_FALSE(Res2);
    EXPECT_EQ(Res2.error().Text, "ANTHROPIC_API_KEY is not set");
  }

  // The environment gives keys; empty or control bytes count as unset.
  {
    EnvGuard Anthropic("ANTHROPIC_API_KEY", "sk-ant");
    {
      EnvGuard OpenAI("OPENAI_API_KEY", "");
      Credentials Keys = Credentials::fromEnvironment();
      EXPECT_FALSE(Keys.OpenAI);
      EXPECT_EQ(Keys.Anthropic, "sk-ant");
    }
    {
      EnvGuard OpenAI("OPENAI_API_KEY", "sk-a\nb");
      EXPECT_FALSE(Credentials::fromEnvironment().OpenAI);
    }
    {
      EnvGuard OpenAI("OPENAI_API_KEY", "sk-ok");
      EXPECT_EQ(Credentials::fromEnvironment().OpenAI, "sk-ok");
    }
  }

  // A custom https URL with no key opens without a key.
  {
    auto Reg = makeRegistry(
        {bind("a", Provider::OpenAI, "m", "https://lan.example/v1")});
    auto Res = Reg.open("a");
    ASSERT_TRUE(Res);
    EXPECT_FALSE((*Res)->Key);
    EXPECT_EQ((*Res)->Endpoint.Path, "/v1/chat/completions");
  }

  // A query in the base URL fails.
  {
    auto Reg =
        makeRegistry({bind("a", Provider::OpenAI, "m", "https://h/v1?x=1")});
    auto Res = Reg.open("a");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error().Case, OpenError::Kind::Other);
  }

  // A long alias is too large.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "m")});
    auto Res = Reg.open(std::string(300, 'x'));
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error().Case, OpenError::Kind::TooLarge);
    EXPECT_EQ(Res.error().Size, 300U);
  }
}

TEST(AgentModelsTest, Describe) {
  // Test describing a model.
  // 1. A model in the table.
  // 2. A date suffix matches.
  // 3. A non-date suffix does not match.
  // 4. A model info replaces one field.
  // 5. The supported options of OpenAI models.
  // 6. The traits of Anthropic models.
  // 7. The default endpoint needs no key.

  // A model in the table.
  {
    auto Reg =
        makeRegistry({bind("a", Provider::Anthropic, "claude-opus-5-5")});
    auto Res = Reg.describe("a");
    ASSERT_TRUE(Res);
    EXPECT_EQ(Res->Model, "claude-opus-5-5");
    EXPECT_EQ(Res->ContextLength, 1000000U);
    EXPECT_EQ(Res->MaxOutputTokens, 128000U);
    EXPECT_EQ(Res->Reasoning, true);
    EXPECT_TRUE(Res->Chat);
    EXPECT_FALSE(Res->Embeddings);
  }

  // A date suffix matches the key.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "gpt-4o-2024-08-06")});
    auto Res = Reg.describe("a");
    ASSERT_TRUE(Res);
    EXPECT_EQ(Res->ContextLength, 128000U);
    EXPECT_EQ(Res->MaxOutputTokens, 16384U);
    EXPECT_EQ(Res->Reasoning, false);
  }

  // A suffix that is no date does not match.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "gpt-4o-mini")});
    auto Res = Reg.describe("a");
    ASSERT_TRUE(Res);
    EXPECT_EQ(Res->ContextLength, std::nullopt);
    EXPECT_EQ(Res->MaxOutputTokens, std::nullopt);
    EXPECT_EQ(Res->Reasoning, std::nullopt);
  }

  // A model info replaces only the field that it sets.
  {
    ModelInfo Info;
    Info.ContextLength = 5000;
    auto Reg = makeRegistry({bind("default", Provider::OpenAI, "gpt-4o")},
                            {{"default", Info}});
    auto Res = Reg.describe("default");
    ASSERT_TRUE(Res);
    EXPECT_EQ(Res->ContextLength, 5000U);
    EXPECT_EQ(Res->MaxOutputTokens, 16384U);
  }

  // The supported options of OpenAI models.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "gpt-4o"),
                             bind("b", Provider::OpenAI, "gpt-5")});
    auto A = Reg.describe("a");
    ASSERT_TRUE(A);
    EXPECT_EQ(A->SupportedOptions->size(), 12U);
    EXPECT_TRUE(has(*A, RequestOption::Temperature));
    EXPECT_FALSE(has(*A, RequestOption::Effort));
    EXPECT_FALSE(has(*A, RequestOption::FreeformTools));
    auto B = Reg.describe("b");
    ASSERT_TRUE(B);
    EXPECT_EQ(B->SupportedOptions->size(), 8U);
    EXPECT_TRUE(has(*B, RequestOption::Effort));
    EXPECT_FALSE(has(*B, RequestOption::Temperature));
    EXPECT_EQ(B->ResponseFormats, 7U);
  }

  // The traits of Anthropic models.
  {
    auto Reg = makeRegistry({bind("a", Provider::Anthropic, "claude-opus-5-5",
                                  "http://127.0.0.1:9"),
                             bind("b", Provider::Anthropic, "claude-haiku-4-5",
                                  "http://127.0.0.1:9")});
    auto A = Reg.open("a");
    ASSERT_TRUE(A);
    EXPECT_FALSE((*A)->Traits.ThinkingOff);
    EXPECT_FALSE((*A)->Traits.ForcedToolChoice);
    EXPECT_FALSE((*A)->Traits.Sampling);
    EXPECT_EQ((*A)->Traits.Efforts.size(), 5U);
    EXPECT_EQ((*A)->Description.ResponseFormats, 5U);
    auto B = Reg.open("b");
    ASSERT_TRUE(B);
    EXPECT_TRUE((*B)->Traits.ThinkingBudget);
    EXPECT_FALSE((*B)->Traits.ThinkingAdaptive);
    EXPECT_TRUE((*B)->Traits.Efforts.empty());
  }

  // The default endpoint needs no key to describe.
  {
    auto Reg = makeRegistry({bind("a", Provider::OpenAI, "gpt-4o")});
    EXPECT_TRUE(Reg.describe("a"));
    EXPECT_EQ(Reg.describe("x").error().Case, OpenError::Kind::UnknownAlias);
  }
}

} // namespace
