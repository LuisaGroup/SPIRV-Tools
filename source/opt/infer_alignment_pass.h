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

#ifndef SOURCE_OPT_INFER_ALIGNMENT_PASS_H_
#define SOURCE_OPT_INFER_ALIGNMENT_PASS_H_

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// See optimizer.hpp for documentation.
//
// This fork only ever rewrites the literal operand that the `Aligned` bit of an
// *existing* `OpLoad`/`OpStore` memory-access operand requires. It never adds an
// `Alignment` decoration: `Alignment` on an `OpVariable` is only valid for a
// pointer in the `PhysicalStorageBuffer` storage class, so decorating a
// `StorageBuffer`/`Uniform`/`Function`/... variable (or any variable of a
// `Logical` module) would produce an invalid module. Because the pass only
// touches literal memory-access words of existing instructions, the CFG, the
// decorations, the def-use graph, the constant pool and the type table are all
// unchanged, and those analyses are therefore preserved.
class InferAlignmentPass : public Pass {
 public:
  InferAlignmentPass() = default;

  const char* name() const override { return "infer-alignment"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes |
           IRContext::kAnalysisDecorations | IRContext::kAnalysisCFG |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis;
  }

 private:
  // Largest power-of-two byte alignment (capped at |kMaxInferredAlignment|)
  // that is provably a divisor of the byte address |ptr_id| refers to. Returns
  // one when nothing can be proven.
  uint32_t KnownAlignment(uint32_t ptr_id, uint32_t depth = 0);

  // Byte size of the largest integer/float scalar reachable from |type_id|.
  // Returns zero when the type contains no such scalar (`bool`, `void`, opaque
  // types, pointers, ...), which makes the value unusable as an alignment.
  uint32_t LargestScalarByteSize(uint32_t type_id);

  // Natural (std430-like) alignment of |type_id|, capped at
  // |kMaxInferredAlignment|. Returns zero when the type has no alignment proof
  // at all (`bool`, opaque types, empty structs, ...).
  uint32_t NaturalAlignment(uint32_t type_id);

  // Base alignment of a `StorageBuffer`/`Uniform` block, derived from the exact
  // `Offset`/`ArrayStride`/`MatrixStride` layout declared on the pointee struct.
  uint32_t ExplicitBlockBaseAlignment(uint32_t type_id);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_INFER_ALIGNMENT_PASS_H_
