// Copyright (c) 2026 LuisaCompute Optimization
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

#ifndef SOURCE_OPT_STRIP_DEAD_PROTOTYPES_PASS_H_
#define SOURCE_OPT_STRIP_DEAD_PROTOTYPES_PASS_H_

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// See optimizer.hpp for documentation.
//
// Removes function declarations (`OpFunction ... OpFunctionEnd` with no body,
// i.e. `Function::IsDeclaration()`) that nothing references. A declaration is
// dead when every single use of its result id is a non-semantic annotation:
// `OpDecorate`/`OpMemberDecorate`/`OpGroupDecorate` and friends, `OpName`, or
// `OpMemberName`. Any other user - `OpFunctionCall`, `OpEntryPoint`,
// `OpExecutionMode`, `OpExecutionModeId`, `OpExtInst` (debug info), a
// `OpConstant`-style initializer, ... - keeps the declaration alive, because
// deleting it would either change link-time semantics or dangle a reference.
//
// Functions that carry a body are never touched: this pass only removes the
// "prototype" form that a front end emits for an externally linked function.
// Use eliminate-dead-functions for unreachable definitions.
class StripDeadPrototypesPass : public Pass {
 public:
  const char* name() const override { return "strip-dead-prototypes"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    // EliminateFunction erases Function objects. CFG, dominator and loop
    // analyses are keyed by Function*, so preserving them would leave dangling
    // keys for later passes in the same pipeline.
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisConstants |
           IRContext::kAnalysisTypes;
  }
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_STRIP_DEAD_PROTOTYPES_PASS_H_
