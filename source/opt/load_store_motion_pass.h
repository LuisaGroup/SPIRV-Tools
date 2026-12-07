// Copyright (c) 2024 Google LLC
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

#ifndef SOURCE_OPT_LOAD_STORE_MOTION_PASS_H_
#define SOURCE_OPT_LOAD_STORE_MOTION_PASS_H_

#include <cstdint>
#include <vector>

#include "source/opt/basic_block.h"
#include "source/opt/dominator_analysis.h"
#include "source/opt/instruction.h"
#include "source/opt/ir_context.h"
#include "source/opt/mem_dependence_util.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// See optimizer.hpp for documentation.
//
// MergedLoadStoreMotion pass: hoists loads out of diamonds and sinks stores into
// the merge block when both arms access the same address.
//
// Load hoisting turns
//     %h: OpSelectionMerge %m
//         OpBranchConditional %c %l %r
//     %l: ... %x = OpLoad %ptr ...  OpBranch %m
//     %r: ... %y = OpLoad %ptr ...  OpBranch %m
//     %m: ...
// into a single `%z = OpLoad %ptr` in `%h`, which is what gives the following
// `if-conversion` pass a branchless diamond to fold.
//
// Store sinking turns the mirror image (both arms storing the same address) into
// one store in `%m`, with an `OpPhi` for the value when the two arms store
// different values.
//
// Both directions are gated on the alias analysis in mem_dependence_util.h:
// loads are only hoisted when no memory hazard sits between the arm entry and
// the load, and stores are only sunk when nothing after them in their arm may
// observe or clobber the location.
class LoadStoreMotionPass : public Pass {
 public:
  const char* name() const override { return "load-store-motion"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    // `kAnalysisDecorations` is deliberately absent: a merged load may gain a
    // `RelaxedPrecision` decoration.
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisInstrToBlockMapping | IRContext::kAnalysisCFG |
           IRContext::kAnalysisNameMap | IRContext::kAnalysisConstants |
           IRContext::kAnalysisTypes;
  }

 private:
  // Compile-time control limit matching LLVM's MagicCompileTimeControl.
  static constexpr size_t kMagicCompileTimeControl = 250;

  // The evaluated optional `MemoryAccess` operand of a load/store.
  struct MemoryAccessInfo {
    bool has_mask = false;
    uint32_t mask = 0;
    bool has_alignment = false;
    uint32_t alignment = 0;
  };

  // Returns true if |bb| is the head of a structured diamond:
  //   header -> {left, right} -> merge (OpSelectionMerge)
  bool IsDiamondHead(BasicBlock* bb);

  // Returns the merge block of the diamond headed by |bb|.
  // Precondition: IsDiamondHead(bb).
  BasicBlock* GetDiamondMergeBlock(BasicBlock* bb);

  // Returns the "left" and "right" arms of the diamond. The arm with the
  // smaller block id is stored in |arm_a| to provide a deterministic ordering.
  void GetDiamondArms(BasicBlock* header, BasicBlock** arm_a,
                      BasicBlock** arm_b);

  // Counts the number of instructions in a basic block.
  size_t CountInstructions(BasicBlock* bb);

  // Parses the optional memory access operands that start at |mask_index|.
  // Returns false when the instruction is malformed.
  bool ParseMemoryAccess(const Instruction* inst, uint32_t mask_index,
                         MemoryAccessInfo* out);

  // Returns true when the memory access bits are exactly a subset of
  // {None, Aligned, Nontemporal}.
  static bool IsSupportedMemoryAccess(const MemoryAccessInfo& info);

  // Returns true when |a| and |b| can be merged into one access.
  static bool MemoryAccessCompatible(const MemoryAccessInfo& a,
                                     const MemoryAccessInfo& b);

  // Appends the merged memory access operands of |a| and |b| to |operands|.
  static void AppendMergedMemoryAccess(const MemoryAccessInfo& a,
                                       const MemoryAccessInfo& b,
                                       std::vector<Operand>* operands);

  // Returns true when |ptr_id| is available immediately before |merge_inst| in
  // |header|.
  bool PointerAvailableAtHeader(uint32_t ptr_id, BasicBlock* header,
                                Instruction* merge_inst, DominatorAnalysis* dom);

  // Returns true when |ptr_id| either dominates |header| or can be rebuilt
  // there from operands that do.
  bool CanMaterializePointerAtHeader(uint32_t ptr_id, BasicBlock* header,
                                     Instruction* merge_inst,
                                     DominatorAnalysis* dom);

  // Returns a pointer id usable immediately before |merge_inst| in |header|, or
  // 0 when the pointer cannot be materialized there. Cloning an arm-local
  // OpAccessChain inserts a new instruction into |header|.
  uint32_t MaterializePointerAtHeader(uint32_t ptr_id, BasicBlock* header,
                                      Instruction* merge_inst,
                                      DominatorAnalysis* dom);

  // Hoists equivalent loads from both sides of the diamond into |header|.
  // Returns true if any loads were hoisted.
  bool MergeLoads(BasicBlock* header, DominatorAnalysis* dom);

  // Sinks equivalent stores from both sides of the diamond into |merge|.
  // Returns true if any stores were sunk.
  bool MergeStores(BasicBlock* header, BasicBlock* merge,
                   DominatorAnalysis* dom);

  // Finds a load in |arm| that matches |load| (same type, must-alias pointer,
  // compatible memory access). Returns the matching load or nullptr.
  Instruction* FindMatchingLoad(BasicBlock* arm, Instruction* load,
                                uint32_t ptr_id);

  // Finds a store in |arm| that matches |store|. Returns the matching store or
  // nullptr.
  Instruction* FindMatchingStore(BasicBlock* arm, Instruction* store,
                                 uint32_t ptr_id);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_LOAD_STORE_MOTION_PASS_H_
