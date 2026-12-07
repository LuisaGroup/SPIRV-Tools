// Copyright (c) 2024 Google Inc.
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

#ifndef SOURCE_OPT_GVN_HOIST_PASS_H_
#define SOURCE_OPT_GVN_HOIST_PASS_H_

#include <map>
#include <vector>

#include "source/opt/dominator_analysis.h"
#include "source/opt/function.h"
#include "source/opt/ir_context.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// See optimizer.hpp for documentation.
//
// A pass that hoists identical pure instructions from the two arms of a
// structured diamond into the diamond header. This corresponds to the LLVM
// GVNHoist pass, restricted to the value-level subset that is unconditionally
// safe on a GPU:
//
//  * only a whitelist of pure, non-trapping, non-convergent instructions is
//    considered (integer/float arithmetic, bitwise/logical/comparison ops,
//    numeric conversions, composite/vector operations, and the pure subset of
//    GLSL.std.450) -- never a load, store, access chain, call, barrier, image or
//    subgroup operation;
//  * division/remainder are only hoisted when the divisor is a provably
//    non-zero constant, so the hoisted instruction cannot introduce a trap on a
//    path that did not have one;
//  * expressions are matched structurally (opcode + result type + canonicalized
//    operand words) instead of through `ValueNumberTable`, because value
//    numbering requires identical decorations and would therefore miss the two
//    `OpFMul`s that differ only in `NoContraction`/`RelaxedPrecision`;
//  * the FP decorations of the two matched instructions are reconciled, so a
//    `NoContraction` on either arm survives and `RelaxedPrecision` is kept only
//    when both arms had it.
class GVNHoistPass : public Pass {
 public:
  const char* name() const override { return "gvn-hoist"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    // Note: `kAnalysisDecorations` is deliberately absent -- reconciling the FP
    // decorations of two merged instructions mutates the decoration manager.
    // `kAnalysisValueNumberTable` is absent because this pass no longer uses it.
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisCFG |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes;
  }

 private:
  // Upper bound on the number of instructions hoisted out of one diamond, so a
  // pathological diamond cannot blow up the header block.
  static constexpr uint32_t kMaxHoistsPerDiamond = 16;

  // Structural identity of a candidate expression.
  struct ExprKey {
    spv::Op opcode = spv::Op::OpNop;
    uint32_t type_id = 0;
    std::vector<uint32_t> operands;

    bool operator<(const ExprKey& other) const;
  };

  // Attempts to hoist identical instructions from the two successors of |bb|.
  // Returns true if any instructions were hoisted.
  bool HoistFromBlock(BasicBlock* bb, DominatorAnalysis* dom);

  // Returns true when |inst| is a pure, non-trapping, non-convergent
  // instruction that may be executed unconditionally in the diamond header.
  bool IsSafeToHoist(const Instruction* inst);

  // Builds the structural key of |inst|.
  ExprKey MakeExprKey(const Instruction* inst);

  // Returns true when every operand of |inst| is available immediately before
  // |merge| in |bb|.
  bool OperandsAvailableAtHeader(const Instruction* inst, BasicBlock* bb,
                                 Instruction* merge, DominatorAnalysis* dom);

  // Returns true when the non-FP decorations of |a| and |b| are identical.
  bool DecorationsCompatible(const Instruction* a, const Instruction* b);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_GVN_HOIST_PASS_H_
