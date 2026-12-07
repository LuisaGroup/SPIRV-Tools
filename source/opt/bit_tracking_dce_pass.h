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

#ifndef SOURCE_OPT_BIT_TRACKING_DCE_PASS_H_
#define SOURCE_OPT_BIT_TRACKING_DCE_PASS_H_

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// Bit-level dead code elimination (Wave 2a / A13).
//
// VectorDCE removes whole unused *components* of a vector; this pass removes
// unused *bits* of an integer value. It runs two dataflow steps over every
// function:
//
//  1. A forward pass computes, for every tracked integer instruction, the bit
//     positions that are provably zero (`KnownZeroBits`). It visits the basic
//     blocks in structured (dominator/reverse-post) order, so a value defined on
//     a back edge simply contributes "nothing is known" and the result stays
//     conservative.
//
//  2. A backward pass computes the set of bits that are actually *demanded* of
//     every tracked integer instruction (`DemandedBits`), seeded from every
//     non-tracked consumer (a store, a call argument, a bool comparison, ...)
//     with "all bits are needed" and propagated through the pure integer
//     operations, keeping only the bits that can still influence the result.
//
// The rewrite step then replaces an instruction whose demanded bits are all
// provably zero by the integer constant zero, and drops bitwise operations whose
// demanded bits are fully covered by one operand.
//
// Everything the pass rewrites is a pure, side-effect-free integer operation
// inside a basic block: loads, calls, atomics, parameters, constants and undef
// values are opaque boundaries, so no memory or control-flow effect is ever
// reordered or removed. Bit tracking is the standard "known zero / demanded
// bits" formulation, whose soundness rests on the fact that a bit that no
// consumer can observe may hold any value.
class BitTrackingDCEPass : public Pass {
 public:
  BitTrackingDCEPass() = default;

  const char* name() const override { return "bit-tracking-dce"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    // `kAnalysisDecorations` is deliberately NOT claimed: operand forwarding
    // reconciles `RelaxedPrecision` on the surviving operand.
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisCFG |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes;
  }

 private:
  // Maps a result id to a bit mask. Only 64-bit-wide scalars and vectors whose
  // elements are all integers are tracked; every other type has no entry.
  using BitMaskMap = std::unordered_map<uint32_t, uint64_t>;

  // Runs the pass over |function|. Returns true when |function| was modified.
  bool ProcessFunction(Function* function);

  // Returns the tracked integer width (8, 16, 32 or 64) of |type_id| when it is
  // an integer scalar or a vector of integers, and 0 when the type is not
  // tracked (bool, float, pointer, struct, CooperativeVectorNV, ...).
  uint32_t GetTrackedIntWidth(uint32_t type_id);

  // Returns true when |inst| is a pure integer instruction inside a basic block
  // whose result bits this pass tracks. Constants, undefs, function parameters,
  // loads, calls and atomics are rejected.
  bool IsPureTrackedIntOp(Instruction* inst);

  // Returns true and writes the value of |id| into |out_u64| (and |out_s64| when
  // it is not null) when |id| is an integer constant scalar or a splat constant
  // vector (every component has the same integer value). Null constants read as
  // zero. Spec constants and non-splat vectors are rejected.
  bool TryGetUniformIntConstant(uint32_t id, uint64_t* out_u64,
                                int64_t* out_s64);

  // Returns true and writes the uniform constant value held by |id| into |value|
  // when that value does not exceed |limit|. Signed negative constants are
  // rejected because their zero-extended value exceeds any small limit.
  bool TryGetBoundedIntConstant(uint32_t id, uint64_t limit, uint64_t* value);

  // Returns true and writes the in-range shift amount held by |id| into
  // |amount|, i.e. a value in [0, width - 1].
  bool TryGetShiftAmount(uint32_t id, uint32_t width, uint64_t* amount);

  // Step 1: fills |known_zero| with the provably zero bits of every tracked
  // integer instruction of |function|.
  void ComputeKnownZeroBits(Function* function, BitMaskMap* known_zero);

  // Returns the known-zero mask of |id|: the forward dataflow result for a
  // tracked integer instruction of the function, or `~C & WidthMask(W)` for a
  // uniform integer constant, or 0 when nothing is known.
  uint64_t KnownZeroBitsOf(const BitMaskMap& known_zero, uint32_t id);

  // Step 2a: seeds the demanded-bit work list from every non-tracked consumer.
  void SeedDemandedBits(Function* function, BitMaskMap* demanded_bits,
                        std::vector<Instruction*>* worklist);

  // Adds |mask| to the demanded bits of |id| and enqueues its definition when
  // the demand grew. |id| is ignored unless it is a pure tracked integer op.
  void AddDemand(uint32_t id, uint64_t mask, BitMaskMap* demanded_bits,
                 std::vector<Instruction*>* worklist);

  // Step 2b: propagates the demands backwards until the work list is empty.
  void PropagateDemandedBits(const BitMaskMap& known_zero,
                             BitMaskMap* demanded_bits,
                             std::vector<Instruction*>* worklist);

  // Step 3: performs the replacements and kills the instructions that became
  // dead. Returns true when |function| was modified.
  bool RewriteInstructions(Function* function, const BitMaskMap& demanded_bits,
                           const BitMaskMap& known_zero);

  // Returns the id of the zero constant of |type_id| (|width| is its tracked
  // integer width), creating it when needed. Returns 0 on failure.
  uint32_t GetZeroConstantId(uint32_t type_id, uint32_t width);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_BIT_TRACKING_DCE_PASS_H_
