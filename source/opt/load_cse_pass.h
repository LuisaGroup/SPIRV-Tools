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

#ifndef SOURCE_OPT_LOAD_CSE_PASS_H_
#define SOURCE_OPT_LOAD_CSE_PASS_H_

#include <map>
#include <vector>

#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// Restricted dominating-load common subexpression elimination (Wave 2a / B01).
//
// A repeated `OpLoad` of the same canonicalized pointer can be replaced by the
// first dominating load whenever nothing between the two can have written the
// location. This pass does that with an explicit, deliberately small scope
// instead of a full MemorySSA:
//
//  * Only `Function`, `Private`, `Uniform` and `StorageBuffer` loads with a
//    statically decomposable pointer (root variable plus access-chain indices)
//    are candidates. Anything reached through an `OpBitcast`, an `OpPhi`, an
//    `OpSelect`, a function call result or pointer arithmetic is skipped.
//  * The candidate table is walked along the dominator tree. Every basic block
//    with more than one predecessor, every loop boundary, every barrier, every
//    volatile/coherent access and every atomic drops the entries it could
//    invalidate, so no load is ever hoisted across a merge point or extended
//    across a loop boundary (that would lengthen a live range into a loop and
//    cost the driver its memory-level parallelism).
//  * A store, copy or storing atomic removes exactly the entries whose pointer
//    may alias its target, using the shared alias analysis. Read-only buffers
//    still go through the alias query, because a Luisa kernel may declare a
//    `NonWritable` view that aliases a writable one (`Aliased`). Only a
//    `NonWritable` buffer without the `Aliased` decoration survives an unknown
//    write (an `OpFunctionCall`, a merge point, ...).
//  * Floating-point decorations are reconciled with
//    `ReconcileHoistedDecorations`, so `NoContraction` is never dropped and
//    `RelaxedPrecision` is never widened.
class LoadCSEPass : public Pass {
 public:
  LoadCSEPass() = default;

  const char* name() const override { return "load-cse"; }

  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    // `kAnalysisDecorations` is deliberately NOT claimed: hoisting a load
    // reconciles the decorations of the surviving instruction.
    return IRContext::kAnalysisDefUse | IRContext::kAnalysisCFG |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis | IRContext::kAnalysisConstants |
           IRContext::kAnalysisTypes;
  }

 private:
  // One access chain index, normalized so that duplicate constant ids holding
  // the same integer value compare equal. The sign of the constant is preserved
  // by the normalization, so `int -1` never collides with `uint 0xFFFFFFFF`.
  struct IndexKey {
    bool is_constant;
    uint64_t value_or_id;

    bool operator<(const IndexKey& other) const {
      if (is_constant != other.is_constant) {
        return is_constant < other.is_constant;
      }
      return value_or_id < other.value_or_id;
    }
  };

  // The identity of a load: root variable, storage class, result type, and the
  // full access chain.
  struct LoadKey {
    uint32_t base_var_id;
    uint32_t storage_class;
    uint32_t result_type_id;
    std::vector<IndexKey> indices;

    bool operator<(const LoadKey& other) const {
      if (base_var_id != other.base_var_id) {
        return base_var_id < other.base_var_id;
      }
      if (storage_class != other.storage_class) {
        return storage_class < other.storage_class;
      }
      if (result_type_id != other.result_type_id) {
        return result_type_id < other.result_type_id;
      }
      return indices < other.indices;
    }
  };

  // A dominating load that later loads of the same key may reuse.
  struct LoadEntry {
    Instruction* load_inst;
    uint32_t ptr_id;
    uint32_t base_var_id;
    BasicBlock* bb;
    const Loop* loop;
    bool is_non_writable;
    bool is_aliased;
  };

  using LoadTable = std::map<LoadKey, LoadEntry>;

  // Runs the pass over |function|. Returns true when it was modified.
  bool ProcessFunction(Function* function);

  // Walks one dominator tree node and recurses into its children. |parent_loop|
  // is the innermost loop of the immediate dominator, used to detect a loop
  // boundary crossing.
  void ProcessDominatorNode(DominatorTreeNode* node, const Loop* parent_loop,
                            DominatorAnalysis* dominators, LoopDescriptor* loops,
                            LoadTable* table, bool* modified);

  // Processes the instructions of |bb|, extending |table|.
  void ProcessBlock(BasicBlock* bb, const Loop* cur_loop,
                    DominatorAnalysis* dominators, LoadTable* table,
                    bool* modified);

  // Returns true when every decoration of |id| is either present on
  // |other_id| as well, or is `RelaxedPrecision` / `NoContraction`. Those two
  // are merged by `ReconcileHoistedDecorations`, every other decoration must
  // never be dropped.
  bool HasOnlyRelaxableDecorationDifferences(uint32_t id, uint32_t other_id);

  // Builds the load key of |ptr_id| for a load with result type
  // |result_type_id|. Returns false when the pointer cannot be canonicalized or
  // its storage class is not cached.
  bool BuildLoadKey(uint32_t ptr_id, uint32_t result_type_id, LoadKey* key);

  // Returns true when a load with the given storage class is cached at all.
  static bool IsCacheableStorageClass(spv::StorageClass storage_class);

  // Returns true when |entry| stays valid across an unknown write: the buffer is
  // provably never written and no other variable may alias it.
  static bool SurvivesUnknownWrite(const LoadEntry& entry);

  // Drops every entry that does not survive an unknown write.
  static void EraseEntriesNotSurvivingUnknownWrite(LoadTable* table);

  // Drops every entry whose pointer may alias |ptr_id|.
  void EraseAliasingEntries(LoadTable* table, uint32_t ptr_id);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_LOAD_CSE_PASS_H_
