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

#include "source/opt/load_cse_pass.h"

#include <utility>

#include "source/opt/fp_decoration_util.h"
#include "source/opt/mem_dependence_util.h"

namespace spvtools {
namespace opt {

Pass::Status LoadCSEPass::Process() {
  bool modified = false;
  for (Function& function : *get_module()) {
    if (function.IsDeclaration()) {
      continue;
    }
    modified |= ProcessFunction(&function);
  }
  if (context()->id_overflow()) {
    return Status::Failure;
  }
  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool LoadCSEPass::ProcessFunction(Function* function) {
  if (function->entry().get() == nullptr) {
    return false;
  }
  // Fast path: skip building dominator and loop analyses when the function has
  // fewer than two loads, and only build loop analysis when a loop exists.
  uint32_t load_count = 0;
  bool has_loop = false;
  for (const BasicBlock& bb : *function) {
    for (const Instruction& inst : bb) {
      if (inst.opcode() == spv::Op::OpLoad) {
        ++load_count;
      } else if (inst.opcode() == spv::Op::OpLoopMerge) {
        has_loop = true;
      }
    }
  }
  if (load_count < 2) {
    return false;
  }
  DominatorAnalysis* dominators = context()->GetDominatorAnalysis(function);
  if (dominators == nullptr) {
    return false;
  }
  DominatorTreeNode* root = dominators->GetDomTree().GetRoot();
  if (root == nullptr) {
    return false;
  }
  LoopDescriptor* loops =
      has_loop ? context()->GetLoopDescriptor(function) : nullptr;
  bool modified = false;
  LoadTable table;
  ProcessDominatorNode(root, nullptr, dominators, loops, &table, &modified);
  return modified;
}

void LoadCSEPass::ProcessDominatorNode(DominatorTreeNode* node,
                                       const Loop* parent_loop,
                                       DominatorAnalysis* dominators,
                                       LoopDescriptor* loops, LoadTable* table,
                                       bool* modified) {
  if (node == nullptr) {
    return;
  }
  BasicBlock* bb = node->bb_;
  // The dominator tree is rooted at the CFG's pseudo entry block, which has
  // result id 0 and holds no instructions.
  if (bb != nullptr && bb->id() != 0) {
    const Loop* cur_loop = loops != nullptr ? (*loops)[bb] : nullptr;
    // Register-pressure guard: never carry a load across a loop boundary. The
    // entry into, the exit out of, and the transition between sibling loops all
    // clear the table, so a reused load can never be hoisted into a preheader
    // nor have its live range extended over a loop.
    if (cur_loop != parent_loop) {
      table->clear();
    }
    ProcessBlock(bb, cur_loop, dominators, table, modified);
    parent_loop = cur_loop;
  }

  // Every child is dominated by this node, so it may reuse the entries created
  // here. When there is a single child we reuse |table| in place; when there
  // are siblings each child gets its own snapshot so mutations never leak
  // sideways.
  if (node->children_.size() == 1) {
    ProcessDominatorNode(node->children_[0], parent_loop, dominators, loops,
                         table, modified);
    return;
  }
  for (DominatorTreeNode* child : node->children_) {
    LoadTable child_table = *table;
    ProcessDominatorNode(child, parent_loop, dominators, loops, &child_table,
                         modified);
  }
}

void LoadCSEPass::ProcessBlock(BasicBlock* bb, const Loop* cur_loop,
                               DominatorAnalysis* dominators, LoadTable* table,
                               bool* modified) {
  CFG* cfg = context()->cfg();
  if (cfg != nullptr && cfg->preds(bb->id()).size() > 1) {
    // A merge point: without MemorySSA the only loads that are provably
    // unchanged along every incoming path come from read-only buffers that
    // nothing may alias.
    EraseEntriesNotSurvivingUnknownWrite(table);
  }

  std::vector<Instruction*> to_kill;
  for (Instruction& instruction : *bb) {
    Instruction* inst = &instruction;
    switch (inst->opcode()) {
      case spv::Op::OpLoad: {
        if (IsVolatileOrCoherentAccess(inst, context())) {
          // An observed (volatile/coherent) read is an ordering point of its
          // own; nothing may be reused through it.
          EraseEntriesNotSurvivingUnknownWrite(table);
          break;
        }
        const uint32_t ptr_id =
            inst->NumInOperands() > 0 ? inst->GetSingleWordInOperand(0) : 0;
        LoadKey key;
        if (!BuildLoadKey(ptr_id, inst->type_id(), &key)) {
          break;
        }
        auto it = table->find(key);
        if (it == table->end()) {
          LoadEntry entry;
          entry.load_inst = inst;
          entry.ptr_id = ptr_id;
          entry.base_var_id = key.base_var_id;
          entry.bb = bb;
          entry.loop = cur_loop;
          entry.is_non_writable =
              IsNonWritableBuffer(key.base_var_id, context());
          entry.is_aliased = IsAliasedVariable(key.base_var_id, context());
          table->emplace(std::move(key), entry);
          break;
        }
        LoadEntry& previous = it->second;
        Instruction* previous_load = previous.load_inst;
        if (previous_load == nullptr || previous_load == inst) {
          break;
        }
        // Redundant safety net: the entry must come from the same loop and from
        // a block that dominates this one.
        if (previous.loop != cur_loop || previous.bb == nullptr ||
            dominators == nullptr ||
            !dominators->Dominates(previous.bb, bb)) {
          break;
        }
        // A decoration of this load that the surviving load does not carry can
        // never be dropped, except `RelaxedPrecision` / `NoContraction`, which
        // `ReconcileHoistedDecorations` merges below (union of the requirement,
        // intersection of the permission).
        if (!HasOnlyRelaxableDecorationDifferences(inst->result_id(),
                                                   previous_load->result_id())) {
          break;
        }
        ReconcileHoistedDecorations(context(), previous_load, inst);
        // Drop the names and decorations of the redundant load *before*
        // redirecting its uses, so `ReplaceAllUsesWith` cannot widen
        // `RelaxedPrecision` (or move any other decoration) onto the surviving
        // load.
        context()->KillNamesAndDecorates(inst);
        context()->ReplaceAllUsesWith(inst->result_id(),
                                      previous_load->result_id());
        to_kill.push_back(inst);
        *modified = true;
        break;
      }
      case spv::Op::OpControlBarrier:
      case spv::Op::OpControlBarrierArriveEXT:
      case spv::Op::OpControlBarrierWaitEXT:
      case spv::Op::OpMemoryBarrier:
      case spv::Op::OpMemoryNamedBarrier: {
        // A barrier makes every cached load observable.
        table->clear();
        break;
      }
      case spv::Op::OpFunctionCall: {
        // A call may write any writable pointer, but cannot write a read-only
        // buffer that nothing may alias.
        EraseEntriesNotSurvivingUnknownWrite(table);
        break;
      }
      case spv::Op::OpImageWrite: {
        // An image handle never aliases a buffer variable.
        break;
      }
      default: {
        if (IsVolatileOrCoherentAccess(inst, context())) {
          // Volatile/coherent accesses, atomics, kills and demotions.
          EraseEntriesNotSurvivingUnknownWrite(table);
          break;
        }
        if (!IsMemoryModifier(inst)) {
          break;
        }
        // Every remaining modifier has its target pointer in in-operand 0.
        const uint32_t modified_ptr =
            inst->NumInOperands() > 0 ? inst->GetSingleWordInOperand(0) : 0;
        if (modified_ptr == 0) {
          EraseEntriesNotSurvivingUnknownWrite(table);
          break;
        }
        // The alias query already answers NoAlias for a read-only buffer and
        // MayAlias for an `Aliased` one, so read-only entries are queried too.
        EraseAliasingEntries(table, modified_ptr);
        break;
      }
    }
  }

  for (Instruction* dead : to_kill) {
    if (dead == nullptr || get_def_use_mgr()->NumUsers(dead) != 0) {
      continue;
    }
    context()->KillInst(dead);
  }
}

bool LoadCSEPass::BuildLoadKey(uint32_t ptr_id, uint32_t result_type_id,
                               LoadKey* key) {
  if (ptr_id == 0 || key == nullptr) {
    return false;
  }
  const CanonicalPointer canonical = DecomposePointer(ptr_id, context());
  if (canonical.base_var_id == 0 || canonical.crossed_bitcast) {
    return false;
  }
  if (!IsCacheableStorageClass(canonical.storage_class)) {
    return false;
  }
  key->base_var_id = canonical.base_var_id;
  key->storage_class = static_cast<uint32_t>(canonical.storage_class);
  key->result_type_id = result_type_id;
  key->indices.clear();
  key->indices.reserve(canonical.index_ids.size());
  analysis::ConstantManager* const_mgr = context()->get_constant_mgr();
  for (uint32_t index_id : canonical.index_ids) {
    IndexKey index_key{false, index_id};
    const analysis::Constant* constant =
        const_mgr->FindDeclaredConstant(index_id);
    if (constant != nullptr && constant->type() != nullptr &&
        constant->type()->AsInteger() != nullptr) {
      const analysis::Integer* int_type = constant->type()->AsInteger();
      index_key.is_constant = true;
      // Normalize by mathematical value so two duplicate constant ids collide
      // while a signed -1 never equals an unsigned 0xFFFFFFFF.
      index_key.value_or_id =
          int_type->IsSigned()
              ? static_cast<uint64_t>(constant->GetSignExtendedValue())
              : constant->GetZeroExtendedValue();
    }
    key->indices.push_back(index_key);
  }
  return true;
}

bool LoadCSEPass::IsCacheableStorageClass(spv::StorageClass storage_class) {
  switch (storage_class) {
    case spv::StorageClass::Function:
    case spv::StorageClass::Private:
    case spv::StorageClass::Uniform:
    case spv::StorageClass::StorageBuffer:
      return true;
    default:
      return false;
  }
}

bool LoadCSEPass::HasOnlyRelaxableDecorationDifferences(uint32_t id,
                                                       uint32_t other_id) {
  analysis::DecorationManager* decorations = get_decoration_mgr();
  if (decorations == nullptr) {
    return true;
  }
  const auto mine = decorations->GetDecorationsFor(id, false);
  if (mine.empty()) {
    return true;
  }
  const auto theirs = decorations->GetDecorationsFor(other_id, false);
  for (const Instruction* decoration : mine) {
    if (decoration == nullptr || decoration->NumInOperands() < 2) {
      continue;
    }
    const uint32_t kind = decoration->GetSingleWordInOperand(1);
    if (kind == static_cast<uint32_t>(spv::Decoration::RelaxedPrecision) ||
        kind == static_cast<uint32_t>(spv::Decoration::NoContraction)) {
      continue;
    }
    bool found = false;
    for (const Instruction* other : theirs) {
      if (decorations->AreDecorationsTheSame(decoration, other, true)) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

bool LoadCSEPass::SurvivesUnknownWrite(const LoadEntry& entry) {
  return entry.is_non_writable && !entry.is_aliased;
}

void LoadCSEPass::EraseEntriesNotSurvivingUnknownWrite(LoadTable* table) {
  for (auto it = table->begin(); it != table->end();) {
    if (SurvivesUnknownWrite(it->second)) {
      ++it;
    } else {
      it = table->erase(it);
    }
  }
}

void LoadCSEPass::EraseAliasingEntries(LoadTable* table, uint32_t ptr_id) {
  for (auto it = table->begin(); it != table->end();) {
    if (QueryAlias(ptr_id, it->second.ptr_id, context()) !=
        AliasResult::NoAlias) {
      it = table->erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace opt
}  // namespace spvtools
