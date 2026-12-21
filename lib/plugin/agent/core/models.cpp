// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "core/models.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <utility>

namespace WasmEdge {
namespace Agent {

namespace {

constexpr size_t MaxAliasBytes = 256;

using Unex = cxx20::unexpected<OpenError>;

Unex fail(OpenError::Kind Case, std::string Text, uint64_t Size = 0) {
  OpenError Err;
  Err.Case = Case;
  Err.Text = std::move(Text);
  Err.Size = Size;
  return Unex(std::move(Err));
}

std::optional<std::string> cleanKey(std::optional<std::string> Key) {
  if (!Key) {
    return Key;
  }
  if (Key->empty() || std::any_of(Key->begin(), Key->end(), [](char C) {
        const auto U = static_cast<unsigned char>(C);
        return U < 0x20 || U == 0x7F;
      })) {
    return std::nullopt;
  }
  return Key;
}

std::optional<std::string> readKey(const char *Name) {
  const char *Value = std::getenv(Name);
  if (!Value) {
    return std::nullopt;
  }
  return cleanKey(std::string(Value));
}

struct Limits {
  const char *Key;
  uint32_t Context;
  uint32_t MaxOutput;
  bool Reasoning;
};

constexpr std::array<Limits, 18> LimitTable{{
    {"claude-fable-5-2", 1000000, 128000, true},
    {"claude-fable-5-1", 1000000, 128000, true},
    {"claude-fable-5", 1000000, 128000, true},
    {"claude-opus-5-5", 1000000, 128000, true},
    {"claude-opus-5", 1000000, 128000, true},
    {"claude-opus-4-8", 1000000, 128000, true},
    {"claude-opus-4-7", 1000000, 128000, true},
    {"claude-opus-4-6", 1000000, 128000, true},
    {"claude-sonnet-5-5", 1000000, 128000, true},
    {"claude-sonnet-5", 1000000, 128000, true},
    {"claude-sonnet-4-6", 1000000, 128000, true},
    {"claude-haiku-5-5", 1000000, 128000, true},
    {"claude-haiku-4-5", 200000, 64000, true},
    {"gpt-5", 400000, 128000, true},
    {"gpt-4.1", 1047576, 32768, false},
    {"gpt-4o", 128000, 16384, false},
    {"o3", 200000, 100000, true},
    {"o4-mini", 200000, 100000, true},
}};

struct AnthropicRow {
  const char *Key;
  bool Adaptive, Off, OffHighOnly, Budget, Forced, MidSystem;
  bool FourEfforts;
  bool NoEfforts;
};

constexpr std::array<AnthropicRow, 12> AnthropicTable{{
    {"claude-fable-5-2", true, false, false, false, false, true, false, false},
    {"claude-fable-5-1", true, false, false, false, false, true, false, false},
    {"claude-fable-5", true, false, false, false, true, true, false, false},
    {"claude-opus-5-5", true, false, false, false, false, true, false, false},
    {"claude-opus-5", true, false, true, false, true, true, false, false},
    {"claude-opus-4-8", true, true, false, false, true, true, false, false},
    {"claude-opus-4-7", true, true, false, false, true, false, false, false},
    {"claude-opus-4-6", true, true, false, false, true, false, true, false},
    {"claude-sonnet-5-5", true, false, false, false, false, true, false, false},
    {"claude-sonnet-5", true, true, false, false, true, false, false, false},
    {"claude-sonnet-4-6", true, true, false, false, true, false, true, false},
    {"claude-haiku-5-5", true, false, true, false, true, true, false, false},
}};

constexpr AnthropicRow HaikuFourFive = {
    "claude-haiku-4-5", false, true, false, true, true, false, false, true};

std::vector<std::string> efforts(std::initializer_list<const char *> Names) {
  return std::vector<std::string>(Names.begin(), Names.end());
}

bool matches(std::string_view Model, std::string_view Key) {
  if (Model == Key) {
    return true;
  }
  return Model.size() > Key.size() + 1 && Model.substr(0, Key.size()) == Key &&
         Model[Key.size()] == '-' &&
         std::isdigit(static_cast<unsigned char>(Model[Key.size() + 1]));
}

template <typename Row, size_t N>
const Row *findRow(const std::array<Row, N> &Table, std::string_view Model) {
  const Row *Best = nullptr;
  size_t BestLen = 0;
  for (const auto &R : Table) {
    const std::string_view Key = R.Key;
    if (matches(Model, Key) && Key.size() >= BestLen) {
      Best = &R;
      BestLen = Key.size();
    }
  }
  return Best;
}

const Limits *findLimits(std::string_view Model) {
  return findRow(LimitTable, Model);
}

ModelTraits anthropicTraits(std::string_view Model) {
  ModelTraits T;
  T.Sampling = false;
  const AnthropicRow *Row = findRow(AnthropicTable, Model);
  if (!Row && matches(Model, HaikuFourFive.Key)) {
    Row = &HaikuFourFive;
  }
  if (!Row) {
    T.Efforts = efforts({"low", "medium", "high", "xhigh", "max"});
    return T;
  }
  T.ThinkingAdaptive = Row->Adaptive;
  T.ThinkingOff = Row->Off || Row->OffHighOnly;
  T.ThinkingOffAtHighOnly = Row->OffHighOnly;
  T.ThinkingBudget = Row->Budget;
  T.ForcedToolChoice = Row->Forced;
  T.MidSystem = Row->MidSystem;
  if (!Row->NoEfforts) {
    T.Efforts = Row->FourEfforts
                    ? efforts({"low", "medium", "high", "max"})
                    : efforts({"low", "medium", "high", "xhigh", "max"});
  }
  return T;
}

ModelTraits openaiTraits(std::string_view Model) {
  ModelTraits T;
  struct Entry {
    const char *Key;
    int Kind;
  };
  static constexpr std::array<Entry, 5> Table{
      {{"gpt-5", 0}, {"o3", 1}, {"o4-mini", 1}, {"gpt-4.1", 2}, {"gpt-4o", 2}}};
  const Entry *Row = findRow(Table, Model);
  if (!Row) {
    T.Efforts = efforts({"minimal", "low", "medium", "high"});
    return T;
  }
  T.Sampling = Row->Kind == 2;
  if (Row->Kind == 0) {
    T.Efforts = efforts({"minimal", "low", "medium", "high"});
  } else if (Row->Kind == 1) {
    T.Efforts = efforts({"low", "medium", "high"});
  }
  return T;
}

std::string_view keyName(Provider Kind) {
  return Kind == Provider::OpenAI ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY";
}

} // namespace

Credentials Credentials::fromEnvironment() {
  Credentials Out;
  Out.OpenAI = readKey("OPENAI_API_KEY");
  Out.Anthropic = readKey("ANTHROPIC_API_KEY");
  return Out;
}

ModelRegistry::ModelRegistry(std::vector<ModelBinding> Bindings,
                             std::map<std::string, ModelInfo> Infos,
                             Credentials Keys)
    : Bindings(std::move(Bindings)), Infos(std::move(Infos)),
      Keys(std::move(Keys)) {
  this->Keys.OpenAI = cleanKey(std::move(this->Keys.OpenAI));
  this->Keys.Anthropic = cleanKey(std::move(this->Keys.Anthropic));
}

cxx20::expected<std::shared_ptr<ModelHandle>, OpenError>
ModelRegistry::build(std::string_view Alias, bool NeedKey) const {
  if (Alias.size() > MaxAliasBytes) {
    return fail(OpenError::Kind::TooLarge, "the model alias is too long",
                Alias.size());
  }
  const ModelBinding *Found = nullptr;
  for (const auto &B : Bindings) {
    if (B.Alias == Alias) {
      Found = &B;
      break;
    }
  }
  if (!Found) {
    return fail(OpenError::Kind::UnknownAlias, std::string(Alias));
  }

  const bool IsOpenAI = Found->Kind == Provider::OpenAI;
  std::string Base = Found->Url.value_or(
      IsOpenAI ? "https://api.openai.com/v1" : "https://api.anthropic.com");
  auto Parsed = parseUrl(Base);
  if (!Parsed) {
    return fail(OpenError::Kind::Other, Parsed.error());
  }
  if (Parsed->Path.find('?') != std::string::npos) {
    return fail(OpenError::Kind::Other, "the base URL holds a query");
  }
  while (!Parsed->Path.empty() && Parsed->Path.back() == '/') {
    Parsed->Path.pop_back();
  }
  Parsed->Path += IsOpenAI ? "/chat/completions" : "/v1/messages";

  auto Handle = std::make_shared<ModelHandle>();
  Handle->Binding = *Found;
  Handle->Endpoint = std::move(*Parsed);
  const auto &Key = IsOpenAI ? Keys.OpenAI : Keys.Anthropic;
  if (NeedKey) {
    if (Key && !Handle->Endpoint.Tls &&
        !isLoopbackHost(Handle->Endpoint.Host)) {
      return fail(OpenError::Kind::Denied,
                  "refusing to send the API key over plain http to " +
                      Handle->Endpoint.Host);
    }
    if (!Key && !Found->Url) {
      return fail(OpenError::Kind::Unavailable,
                  std::string(keyName(Found->Kind)) + " is not set");
    }
    Handle->Key = Key;
  }

  Handle->Traits =
      IsOpenAI ? openaiTraits(Found->Model) : anthropicTraits(Found->Model);
  ModelDescription &D = Handle->Description;
  D.Model = Found->Model;
  D.Chat = true;
  D.Embeddings = false;
  D.Tools = true;
  if (const Limits *L = findLimits(Found->Model)) {
    D.ContextLength = L->Context;
    D.MaxOutputTokens = L->MaxOutput;
    D.Reasoning = L->Reasoning;
  }
  const auto Bit = [](ResponseFormat F) { return static_cast<uint8_t>(F); };
  D.ResponseFormats = static_cast<uint8_t>(
      Bit(ResponseFormat::Text) | Bit(ResponseFormat::JsonSchema) |
      (IsOpenAI ? Bit(ResponseFormat::JsonObject) : 0));
  if (auto It = Infos.find(std::string(Alias)); It != Infos.end()) {
    const ModelInfo &I = It->second;
    if (I.ContextLength) {
      D.ContextLength = I.ContextLength;
    }
    if (I.MaxOutput) {
      D.MaxOutputTokens = I.MaxOutput;
    }
    if (I.ResponseFormats) {
      D.ResponseFormats = I.ResponseFormats;
    }
    if (I.Reasoning) {
      D.Reasoning = I.Reasoning;
    }
  }
  D.Accepts = std::vector<std::string>{"image/png", "image/jpeg", "image/gif",
                                       "image/webp", "application/pdf"};
  std::vector<RequestOption> Opts;
  if (IsOpenAI) {
    Opts = {RequestOption::Tools,
            RequestOption::ToolChoice,
            RequestOption::ParallelToolCalls,
            RequestOption::ResponseFormat,
            RequestOption::MaxTokens,
            RequestOption::Seed,
            RequestOption::Stop};
  } else {
    Opts = {RequestOption::Tools,
            RequestOption::ToolChoice,
            RequestOption::ParallelToolCalls,
            RequestOption::ResponseFormat,
            RequestOption::Thinking,
            RequestOption::MaxTokens,
            RequestOption::Stop};
  }
  if (!Handle->Traits.Efforts.empty()) {
    Opts.push_back(RequestOption::Effort);
  }
  if (IsOpenAI && Handle->Traits.Sampling) {
    Opts.insert(Opts.end(),
                {RequestOption::Temperature, RequestOption::TopP,
                 RequestOption::FrequencyPenalty,
                 RequestOption::PresencePenalty, RequestOption::LogitBias});
  }
  D.SupportedOptions = std::move(Opts);
  return Handle;
}

cxx20::expected<std::shared_ptr<const ModelHandle>, OpenError>
ModelRegistry::open(std::string_view Alias) const {
  auto Res = build(Alias, true);
  if (!Res) {
    return cxx20::unexpected(Res.error());
  }
  return std::shared_ptr<const ModelHandle>(std::move(*Res));
}

cxx20::expected<ModelDescription, OpenError>
ModelRegistry::describe(std::string_view Alias) const {
  auto Res = build(Alias, false);
  if (!Res) {
    return cxx20::unexpected(Res.error());
  }
  return std::move((*Res)->Description);
}

} // namespace Agent
} // namespace WasmEdge
