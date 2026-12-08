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

#include "source/opt/dead_store_elim_pass.h"

#include "source/opt/mem_dependence_util.h"

namespace spvtools {
namespace opt {
namespace {

// Returns true for the instructions that end a straight-line observation
// region: nothing that was stored before them can be observed by a later store
// in the same block any more, but the stores themselves must not be considered
// overwritten either.
bool EndsStraightLineRegion(const Instruction* inst) {
  switch (inst->opcode()) {
    case spv::Op::OpKill:
    case spv::Op::OpTerminateInvocation:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpEmitVertex:
    case spv::Op::OpEndPrimitive:
      return true;
    default:
      return false;
  }
}

}  // namespace

Pass::Status DeadStoreElimPass::Process() {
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

bool DeadStoreElimPass::ProcessFunction(Function* function) {
  bool modified = false;
  for (BasicBlock& block : *function) {
    modified |= ProcessBlock(&block);
  }
  return modified;
}

void DeadStoreElimPass::EraseAliasingStores(OverwrittenStoreList* overwritten,
                                            uint32_t ptr_id) {
  if (ptr_id == 0) {
    // An unknown pointer may alias anything.
    overwritten->clear();
    return;
  }
  for (auto it = overwritten->begin(); it != overwritten->end();) {
    if (QueryAlias(ptr_id, it->ptr_id, context()) != AliasResult::NoAlias) {
      it = overwritten->erase(it);
    } else {
      ++it;
    }
  }
}

bool DeadStoreElimPass::ProcessBlock(BasicBlock* block) {
  if (block == nullptr || block->begin() == block->end()) {
    return false;
  }
  uint32_t store_count = 0;
  for (const Instruction& inst : *block) {
    if (inst.opcode() == spv::Op::OpStore) {
      if (++store_count >= 2) {
        break;
      }
    }
  }
  if (store_count < 2) {
    return false;
  }
  bool modified = false;
  OverwrittenStoreList overwritten;
  std::vector<Instruction*> to_kill;

  // Walk backwards with a raw cursor: killing an instruction invalidates any
  // iterator, so every candidate is only collected here and removed after the
  // block has been scanned.
  Instruction* head = &*block->begin();
  for (Instruction* inst = block->terminator(); inst != nullptr;
       inst = inst->PreviousNode()) {
    switch (inst->opcode()) {
      case spv::Op::OpStore: {
        if (IsVolatileOrCoherentAccess(inst, context()) ||
            inst->NumInOperands() < 2) {
          overwritten.clear();
          break;
        }
        Instruction* value_def = get_def_use_mgr()->GetDef(
            inst->GetSingleWordInOperand(1));
        if (value_def == nullptr) {
          overwritten.clear();
          break;
        }
        const uint32_t ptr_id = inst->GetSingleWordInOperand(0);
        const uint32_t value_type_id = value_def->type_id();
        bool overwritten_later = false;
        for (const OverwrittenStore& previous : overwritten) {
          // A `MustAlias` target that receives a value of the same type is
          // completely overwritten by the later store.
          if (previous.value_type_id == value_type_id &&
              QueryAlias(ptr_id, previous.ptr_id, context()) ==
                  AliasResult::MustAlias) {
            overwritten_later = true;
            break;
          }
        }
        if (overwritten_later) {
          to_kill.push_back(inst);
          modified = true;
        } else {
          overwritten.push_back({ptr_id, value_type_id});
        }
        break;
      }
      case spv::Op::OpLoad:
      case spv::Op::OpAtomicLoad:
      case spv::Op::OpCooperativeMatrixLoadKHR:
      case spv::Op::OpCooperativeMatrixLoadNV:
      case spv::Op::OpCooperativeVectorLoadNV: {
        if (IsVolatileOrCoherentAccess(inst, context())) {
          overwritten.clear();
          break;
        }
        if (inst->NumInOperands() < 1) {
          overwritten.clear();
          break;
        }
        // A read of the location between the two stores observes the earlier
        // value, so the candidates stop being dead.
        EraseAliasingStores(&overwritten, inst->GetSingleWordInOperand(0));
        break;
      }
      case spv::Op::OpCopyMemory:
      case spv::Op::OpCopyMemorySized: {
        if (IsVolatileOrCoherentAccess(inst, context()) ||
            inst->NumInOperands() < 2) {
          overwritten.clear();
          break;
        }
        // Both the destination (written) and the source (read) may observe a
        // candidate.
        EraseAliasingStores(&overwritten, inst->GetSingleWordInOperand(0));
        EraseAliasingStores(&overwritten, inst->GetSingleWordInOperand(1));
        break;
      }
      case spv::Op::OpCooperativeVectorMatrixMulNV:
      case spv::Op::OpCooperativeVectorMatrixMulAddNV: {
        // Matrix (and optional bias) storage is read without an OpLoad.
        if (IsVolatileOrCoherentAccess(inst, context()) ||
            inst->NumInOperands() < 3) {
          overwritten.clear();
          break;
        }
        EraseAliasingStores(&overwritten, inst->GetSingleWordInOperand(2));
        if (inst->opcode() == spv::Op::OpCooperativeVectorMatrixMulAddNV) {
          if (inst->NumInOperands() < 6) {
            overwritten.clear();
          } else {
            EraseAliasingStores(&overwritten, inst->GetSingleWordInOperand(5));
          }
        }
        break;
      }
      case spv::Op::OpImageRead:
      case spv::Op::OpImageWrite: {
        // An image handle is never a pointer to a buffer variable.
        if (IsVolatileOrCoherentAccess(inst, context())) {
          overwritten.clear();
        }
        break;
      }
      default: {
        // Calls, barriers, storing/RMW atomics (they are memory modifiers and,
        // through `IsVolatileOrCoherentAccess`, always observable) and every
        // instruction that ends a straight-line region may observe or rewrite
        // an arbitrary location. The instruction-by-instruction memory cases
        // are handled by the explicit branches above.
        if (EndsStraightLineRegion(inst) || IsMemoryModifier(inst)) {
          overwritten.clear();
        }
        break;
      }
    }
    if (inst == head) {
      break;
    }
  }

  // `OpStore` has no result id, so removing it can never dangle a use; the
  // stored value stays used by whatever else consumed it.
  for (Instruction* dead : to_kill) {
    if (dead != nullptr) {
      context()->KillInst(dead);
    }
  }
  return modified;
}

}  // namespace opt
}  // namespace spvtools
