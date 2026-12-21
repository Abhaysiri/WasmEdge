// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#pragma once

#include "core/run.h"
#include "experimental/expected.hpp"

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>

namespace WasmEdge {
namespace Agent {

/// Removes control characters except \n and \t, and replaces invalid UTF-8
/// with U+FFFD.
std::string sanitize(std::string_view Text);

struct PrintOptions {
  bool Terminal = false;
  bool Json = false;
  bool ShowReasoning = false;
};

class EventPrinter {
public:
  EventPrinter(PrintOptions Options, std::FILE *Out, std::FILE *Err)
      : Options(Options), Out(Out), Err(Err) {}

  void event(const RunEvent &Event);
  void outcome(const RunOutcome &Outcome);
  void error(const RunError &Error);
  void startError(const StartError &Error);
  /// Ends a run that has no outcome: ends the open lines and forgets the
  /// state of the run.
  void endRun();

private:
  void jsonLine(std::string_view Line);
  void streamText(std::FILE *Stream, std::string_view Text, bool &MidLine);
  void statusLine(std::string_view Line);
  void endLines();
  void step(const Step &Step);
  void finishRun();

  PrintOptions Options;
  std::FILE *Out;
  std::FILE *Err;
  bool OutMidLine = false;
  bool ErrMidLine = false;
  bool SawText = false;
  size_t HiddenReasoning = 0;
};

/// One JSON object per event: {"type":"<case>","data":<value>}.
std::string eventJson(const RunEvent &Event);

std::string outcomeJson(const cxx20::expected<RunOutcome, RunError> &Outcome);

} // namespace Agent
} // namespace WasmEdge
