// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#pragma once

#include "core/http.h"
#include "core/inference.h"
#include "experimental/expected.hpp"
#include "options/options.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace WasmEdge {
namespace Agent {

struct Credentials {
  std::optional<std::string> OpenAI, Anthropic;

  static Credentials fromEnvironment();
};

struct ModelTraits {
  bool ThinkingAdaptive = true;
  bool ThinkingOff = true;
  bool ThinkingOffAtHighOnly = false;
  bool ThinkingBudget = true;
  bool ForcedToolChoice = true;
  bool MidSystem = true;
  bool Sampling = true;
  std::vector<std::string> Efforts;
};

struct ModelHandle {
  ModelBinding Binding;
  Url Endpoint;
  ModelDescription Description;
  ModelTraits Traits;
  std::optional<std::string> Key;
};

class ModelRegistry {
public:
  ModelRegistry(std::vector<ModelBinding> Bindings,
                std::map<std::string, ModelInfo> Infos, Credentials Keys);

  cxx20::expected<std::shared_ptr<const ModelHandle>, OpenError>
  open(std::string_view Alias) const;
  cxx20::expected<ModelDescription, OpenError>
  describe(std::string_view Alias) const;

private:
  cxx20::expected<std::shared_ptr<ModelHandle>, OpenError>
  build(std::string_view Alias, bool NeedKey) const;

  std::vector<ModelBinding> Bindings;
  std::map<std::string, ModelInfo> Infos;
  Credentials Keys;
};

} // namespace Agent
} // namespace WasmEdge
