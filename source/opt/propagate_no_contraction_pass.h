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

#ifndef SOURCE_OPT_PROPAGATE_NO_CONTRACTION_PASS_H_
#define SOURCE_OPT_PROPAGATE_NO_CONTRACTION_PASS_H_

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// See optimizer.hpp for documentation.
//
// Propagates `NoContraction` backwards through floating-point arithmetic.
//
// SPIR-V only allows an implementation to fuse a multiply and an add when
// neither instruction is decorated `NoContraction`. Producers therefore decorate
// the *consuming* instruction (`OpFAdd`) and leave the producer (`OpFMul`)
// undecorated, which means a backend that walks the expression tree forward --
// or a pass that duplicates, merges, or reorders the producer -- can lose the
// constraint. This pass closes that hole by decorating every FP arithmetic
// producer feeding a `NoContraction` instruction, transitively.
//
// The propagation follows the exact set of opcodes whose fused form is what
// `NoContraction` is protecting (mul/add/sub/div/rem/negate, dot products,
// scalar-vector and matrix products, outer products, and `GLSL.std.450` Fma).
// Loads, conversions, and everything else stop the walk: they cannot be
// contracted, so decorating them would be meaningless. This pass is opt-in and
// is not part of any default preset.
class PropagateNoContractionPass : public Pass {
 public:
  const char* name() const override { return "propagate-no-contraction"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping | IRContext::kAnalysisCFG |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis | IRContext::kAnalysisNameMap |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes |
           IRContext::kAnalysisDecorations;
  }

 private:
  // Returns true when |inst| is floating-point arithmetic that `NoContraction`
  // can legitimately apply to.
  bool IsFPArithmeticProducer(const Instruction* inst);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_PROPAGATE_NO_CONTRACTION_PASS_H_
