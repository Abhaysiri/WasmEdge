# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

find_package(OpenSSL 1.1.1 REQUIRED)

wasmedge_add_executable(wasmedgeAgentTests
  AgentAnthropicTest.cpp
  AgentChatTest.cpp
  AgentCommandTest.cpp
  AgentHostTest.cpp
  AgentHttpTest.cpp
  AgentJsonTest.cpp
  AgentModelsTest.cpp
  AgentOpenAITest.cpp
  AgentOptionsTest.cpp
  AgentPrinterTest.cpp
  AgentRunTest.cpp
  AgentSessionTest.cpp
  AgentWitTest.cpp
)

target_link_libraries(wasmedgeAgentTests
  PRIVATE
  wasmedgeAgent
  OpenSSL::SSL
  ${GTEST_BOTH_LIBRARIES}
)

add_test(wasmedgeAgentTests wasmedgeAgentTests)
