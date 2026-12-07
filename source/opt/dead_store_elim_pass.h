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

#ifndef SOURCE_OPT_DEAD_STORE_ELIM_PASS_H_
#define SOURCE_OPT_DEAD_STORE_ELIM_PASS_H_

#include <cstdint>
#include <vector>

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// Block-local dead store elimination (Wave 2a / A08).
//
// A store whose target is completely overwritten by a later store of the same
// type in the same basic block can never be observed: every read of that
// location between the two stores is checked explicitly, and any intervening
// read of (or write to) memory that may alias the target, every call, barrier,
// atomic, volatile/coherent access and every instruction that ends a
// straight-line region clears the candidate list.
//
// The pass therefore never removes a store across a control-flow edge and never
// relies on MemorySSA; it is the block-local subset of dead store elimination
// that a driver-facing SPIR-V cleanup stage can run unconditionally. It mainly
// removes the redundant spills and zero-initializations of scalarized
// `Function`/`Private` aggregates that the earlier passes leave behind.
class DeadStoreElimPass : public Pass {
 public:
  DeadStoreElimPass() = default;

  const char* name() const override { return "dead-store-elim"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisCFG |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis | IRContext::kAnalysisDecorations |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes;
  }

 private:
  // A store that a later store in the same block may completely overwrite.
  struct OverwrittenStore {
    uint32_t ptr_id;
    uint32_t value_type_id;
  };

  using OverwrittenStoreList = std::vector<OverwrittenStore>;

  // Runs the pass over |function|. Returns true when it was modified.
  bool ProcessFunction(Function* function);

  // Ranks the stores of |block| from the last one backwards and removes the
  // dead ones. Returns true when |block| was modified.
  bool ProcessBlock(BasicBlock* block);

  // Drops every candidate whose pointer may alias |ptr_id|.
  void EraseAliasingStores(OverwrittenStoreList* overwritten, uint32_t ptr_id);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_DEAD_STORE_ELIM_PASS_H_
