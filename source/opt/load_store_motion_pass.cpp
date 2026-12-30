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

#include "source/opt/load_store_motion_pass.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "source/opt/decoration_manager.h"
#include "source/opt/ir_builder.h"
#include "source/opt/ir_context.h"

namespace spvtools {
namespace opt {
namespace {

// In-operand index of the optional `MemoryAccess` operand.
constexpr uint32_t kLoadMaskIndex = 1;
constexpr uint32_t kStoreMaskIndex = 2;

// Returns the optional memory access mask stored at |index|.
bool ReadMemoryAccessMask(const Instruction* inst, uint32_t index,
                          uint32_t* mask) {
  if (inst == nullptr || mask == nullptr) return false;
  if (index >= inst->NumInOperands()) return false;
  const Operand& operand = inst->GetInOperand(index);
  if (operand.words.empty()) return false;
  if (operand.type != SPV_OPERAND_TYPE_MEMORY_ACCESS &&
      operand.type != SPV_OPERAND_TYPE_OPTIONAL_MEMORY_ACCESS) {
    return false;
  }
  *mask = operand.words[0];
  return true;
}

// Returns true when |id| carries a decoration other than `RelaxedPrecision`.
bool HasNonRelaxedPrecisionDecoration(IRContext* ctx, uint32_t id) {
  if (ctx == nullptr || id == 0) return true;
  analysis::DecorationManager* decorations = ctx->get_decoration_mgr();
  if (decorations == nullptr) return true;
  for (const Instruction* inst :
       decorations->GetDecorationsFor(id, /*include_linkage=*/false)) {
    if (inst == nullptr) continue;
    if (inst->opcode() != spv::Op::OpDecorate &&
        inst->opcode() != spv::Op::OpDecorateId &&
        inst->opcode() != spv::Op::OpDecorateString) {
      continue;
    }
    if (inst->NumInOperands() < 2) continue;
    if (inst->GetSingleWordInOperand(1) ==
        uint32_t(spv::Decoration::RelaxedPrecision)) {
      continue;
    }
    return true;
  }
  return false;
}

// Returns the first non-`OpPhi` instruction of |block|, or its terminator.
Instruction* FirstNonPhi(BasicBlock* block) {
  for (Instruction& inst : *block) {
    if (inst.opcode() != spv::Op::OpPhi) return &inst;
  }
  return block->terminator();
}

// Returns true when |type_id| is (or contains) an 8/16-bit integer or 16-bit
// float type whose use is restricted by the module capabilities. This mirrors
// the validator's ValidateSmallTypeUses rule: without the corresponding
// arithmetic capability (Int8 / Int16 / Float16) such a value may only be
// stored, converted or copied, so synthesizing an OpPhi of that type would
// produce invalid SPIR-V.
bool IsLimitedUseSmallType(IRContext* ctx, uint32_t type_id) {
  FeatureManager* features = ctx->get_feature_mgr();
  const bool check_int16 = !features->HasCapability(spv::Capability::Int16);
  const bool check_int8 = !features->HasCapability(spv::Capability::Int8);
  const bool check_float16 = !features->HasCapability(spv::Capability::Float16);
  if (!check_int16 && !check_int8 && !check_float16) return false;

  std::vector<uint32_t> work;
  work.push_back(type_id);
  for (size_t visited = 0; !work.empty() && visited < 1024; ++visited) {
    const uint32_t id = work.back();
    work.pop_back();
    Instruction* inst = ctx->get_def_use_mgr()->GetDef(id);
    if (inst == nullptr) continue;
    switch (inst->opcode()) {
      case spv::Op::OpTypeInt: {
        const uint32_t width = inst->GetSingleWordInOperand(0);
        if ((check_int8 && width == 8) || (check_int16 && width == 16))
          return true;
        break;
      }
      case spv::Op::OpTypeFloat: {
        // Bfloat16 carries a trailing encoding operand and is exempt from the
        // validator's limited-use restriction.
        if (inst->NumInOperands() == 1u) {
          const uint32_t width = inst->GetSingleWordInOperand(0);
          if (check_float16 && width == 16) return true;
        }
        break;
      }
      case spv::Op::OpTypeArray:
      case spv::Op::OpTypeRuntimeArray:
      case spv::Op::OpTypeVector:
      case spv::Op::OpTypeMatrix:
      case spv::Op::OpTypeImage:
      case spv::Op::OpTypeSampledImage:
      case spv::Op::OpTypeCooperativeMatrixNV:
      case spv::Op::OpTypeCooperativeMatrixKHR:
      case spv::Op::OpTypeVectorIdEXT:
        work.push_back(inst->GetSingleWordInOperand(0));
        break;
      case spv::Op::OpTypeStruct:
        for (uint32_t i = 0; i < inst->NumInOperands(); ++i)
          work.push_back(inst->GetSingleWordInOperand(i));
        break;
      default:
        break;
    }
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Diamond shape
// ---------------------------------------------------------------------------

Pass::Status LoadStoreMotionPass::Process() {
  bool modified = false;

  for (Function& func : *get_module()) {
    if (func.IsDeclaration()) continue;

    DominatorAnalysis* dom = context()->GetDominatorAnalysis(&func);
    if (dom == nullptr) continue;

    // Snapshot the block ids: hoisting inserts instructions but never removes
    // blocks, so the ids stay valid.
    std::vector<uint32_t> block_ids;
    for (BasicBlock& bb : func) { block_ids.push_back(bb.id()); }

    for (uint32_t block_id : block_ids) {
      BasicBlock* bb = context()->get_instr_block(block_id);
      if (bb == nullptr) continue;
      if (!IsDiamondHead(bb)) continue;

      if (MergeLoads(bb, dom)) { modified = true; }

      BasicBlock* merge = GetDiamondMergeBlock(bb);
      if (merge != nullptr && MergeStores(bb, merge, dom)) {
        modified = true;
      }
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool LoadStoreMotionPass::IsDiamondHead(BasicBlock* bb) {
  if (bb == nullptr) return false;

  Instruction* terminator = bb->terminator();
  if (terminator == nullptr ||
      terminator->opcode() != spv::Op::OpBranchConditional) {
    return false;
  }
  if (terminator->NumInOperands() < 3) return false;

  Instruction* merge_inst = bb->GetMergeInst();
  if (merge_inst == nullptr ||
      merge_inst->opcode() != spv::Op::OpSelectionMerge) {
    return false;
  }
  if (merge_inst->NumInOperands() < 1) return false;

  // OpBranchConditional: in-operand 0 = condition, 1 = true label,
  // 2 = false label.
  const uint32_t merge_bb_id = merge_inst->GetSingleWordInOperand(0);
  const uint32_t left_id = terminator->GetSingleWordInOperand(1);
  const uint32_t right_id = terminator->GetSingleWordInOperand(2);

  // A diamond needs two *distinct* arms, and neither may be the merge block
  // (which would make this a one-sided `if`).
  if (left_id == right_id) return false;
  if (left_id == merge_bb_id || right_id == merge_bb_id) return false;

  for (uint32_t arm_id : {left_id, right_id}) {
    const std::vector<uint32_t>& preds = cfg()->preds(arm_id);
    if (preds.size() != 1 || preds[0] != bb->id()) return false;
  }

  BasicBlock* left = context()->get_instr_block(left_id);
  BasicBlock* right = context()->get_instr_block(right_id);
  if (left == nullptr || right == nullptr) return false;

  Instruction* left_term = left->terminator();
  Instruction* right_term = right->terminator();
  if (left_term == nullptr || right_term == nullptr) return false;
  if (left_term->opcode() != spv::Op::OpBranch) return false;
  if (right_term->opcode() != spv::Op::OpBranch) return false;
  if (left_term->NumInOperands() < 1 || right_term->NumInOperands() < 1) {
    return false;
  }
  if (left_term->GetSingleWordInOperand(0) != merge_bb_id) return false;
  if (right_term->GetSingleWordInOperand(0) != merge_bb_id) return false;

  return true;
}

BasicBlock* LoadStoreMotionPass::GetDiamondMergeBlock(BasicBlock* bb) {
  if (bb == nullptr) return nullptr;
  Instruction* merge_inst = bb->GetMergeInst();
  if (merge_inst == nullptr || merge_inst->NumInOperands() < 1) return nullptr;
  return context()->get_instr_block(merge_inst->GetSingleWordInOperand(0));
}

void LoadStoreMotionPass::GetDiamondArms(BasicBlock* header,
                                         BasicBlock** arm_a,
                                         BasicBlock** arm_b) {
  if (arm_a != nullptr) *arm_a = nullptr;
  if (arm_b != nullptr) *arm_b = nullptr;
  if (header == nullptr || arm_a == nullptr || arm_b == nullptr) return;
  Instruction* terminator = header->terminator();
  if (terminator == nullptr || terminator->NumInOperands() < 3) return;

  const uint32_t left_id = terminator->GetSingleWordInOperand(1);
  const uint32_t right_id = terminator->GetSingleWordInOperand(2);
  BasicBlock* left_bb = context()->get_instr_block(left_id);
  BasicBlock* right_bb = context()->get_instr_block(right_id);
  if (left_bb == nullptr || right_bb == nullptr) return;

  // Deterministic ordering: the arm with the smaller block id is arm A.
  if (left_id < right_id) {
    *arm_a = left_bb;
    *arm_b = right_bb;
  } else {
    *arm_a = right_bb;
    *arm_b = left_bb;
  }
}

size_t LoadStoreMotionPass::CountInstructions(BasicBlock* bb) {
  if (bb == nullptr) return 0;
  return std::distance(bb->begin(), bb->end());
}

// ---------------------------------------------------------------------------
// Memory access operands
// ---------------------------------------------------------------------------

bool LoadStoreMotionPass::ParseMemoryAccess(const Instruction* inst,
                                            uint32_t mask_index,
                                            MemoryAccessInfo* out) {
  if (inst == nullptr || out == nullptr) return false;
  *out = MemoryAccessInfo{};
  uint32_t mask = 0;
  if (!ReadMemoryAccessMask(inst, mask_index, &mask)) return true;
  out->has_mask = true;
  out->mask = mask;
  if (mask & uint32_t(spv::MemoryAccessMask::Aligned)) {
    const uint32_t alignment_index = mask_index + 1;
    if (alignment_index >= inst->NumInOperands()) return false;
    const Operand& alignment = inst->GetInOperand(alignment_index);
    if (alignment.words.empty()) return false;
    out->has_alignment = true;
    out->alignment = alignment.words[0];
  }
  return true;
}

bool LoadStoreMotionPass::IsSupportedMemoryAccess(
    const MemoryAccessInfo& info) {
  constexpr uint32_t kSupported =
      uint32_t(spv::MemoryAccessMask::Aligned) |
      uint32_t(spv::MemoryAccessMask::Nontemporal);
  return (info.mask & ~kSupported) == 0;
}

bool LoadStoreMotionPass::MemoryAccessCompatible(const MemoryAccessInfo& a,
                                                 const MemoryAccessInfo& b) {
  if (!IsSupportedMemoryAccess(a) || !IsSupportedMemoryAccess(b)) return false;
  return true;
}

void LoadStoreMotionPass::AppendMergedMemoryAccess(
    const MemoryAccessInfo& a, const MemoryAccessInfo& b,
    std::vector<Operand>* operands) {
  if (operands == nullptr) return;

  // `Aligned` survives only when both arms promise an alignment; the merged
  // access must satisfy the weaker of the two. `Nontemporal` survives only when
  // both arms had it.
  const bool both_aligned = a.has_alignment && b.has_alignment;
  const bool both_nontemporal =
      (a.mask & uint32_t(spv::MemoryAccessMask::Nontemporal)) != 0 &&
      (b.mask & uint32_t(spv::MemoryAccessMask::Nontemporal)) != 0;

  uint32_t merged = 0;
  if (both_aligned) merged |= uint32_t(spv::MemoryAccessMask::Aligned);
  if (both_nontemporal) merged |= uint32_t(spv::MemoryAccessMask::Nontemporal);
  if (merged == 0) return;

  operands->push_back({SPV_OPERAND_TYPE_MEMORY_ACCESS, {merged}});
  if (both_aligned) {
    operands->push_back({SPV_OPERAND_TYPE_LITERAL_INTEGER,
                         {std::min(a.alignment, b.alignment)}});
  }
}

// ---------------------------------------------------------------------------
// Pointer materialization
// ---------------------------------------------------------------------------

bool LoadStoreMotionPass::PointerAvailableAtHeader(uint32_t ptr_id,
                                                   BasicBlock* header,
                                                   Instruction* merge_inst,
                                                   DominatorAnalysis* dom) {
  if (ptr_id == 0 || header == nullptr || merge_inst == nullptr ||
      dom == nullptr) {
    return false;
  }
  Instruction* ptr_def = get_def_use_mgr()->GetDef(ptr_id);
  if (ptr_def == nullptr) return false;
  BasicBlock* ptr_block = context()->get_instr_block(ptr_def);
  // Module-scope (a global variable, constant, or type).
  if (ptr_block == nullptr) return true;
  if (ptr_block->id() == header->id()) {
    for (Instruction& inst : *header) {
      if (&inst == ptr_def) return true;
      if (&inst == merge_inst) return false;
    }
    return false;
  }
  return dom->Dominates(ptr_block->id(), header->id());
}

bool LoadStoreMotionPass::CanMaterializePointerAtHeader(
    uint32_t ptr_id, BasicBlock* header, Instruction* merge_inst,
    DominatorAnalysis* dom) {
  if (ptr_id == 0 || header == nullptr || merge_inst == nullptr ||
      dom == nullptr) {
    return false;
  }
  if (PointerAvailableAtHeader(ptr_id, header, merge_inst, dom)) return true;

  Instruction* ptr_def = get_def_use_mgr()->GetDef(ptr_id);
  if (ptr_def == nullptr) return false;
  if (ptr_def->opcode() != spv::Op::OpAccessChain &&
      ptr_def->opcode() != spv::Op::OpInBoundsAccessChain) {
    return false;
  }
  // The chain can be rebuilt in the header when the base pointer and every
  // index are themselves available there.
  bool available = true;
  ptr_def->ForEachInId([&](const uint32_t* id_ptr) {
    if (!available || id_ptr == nullptr) return;
    if (!PointerAvailableAtHeader(*id_ptr, header, merge_inst, dom)) {
      available = false;
    }
  });
  return available;
}

uint32_t LoadStoreMotionPass::MaterializePointerAtHeader(
    uint32_t ptr_id, BasicBlock* header, Instruction* merge_inst,
    DominatorAnalysis* dom) {
  if (ptr_id == 0 || header == nullptr || merge_inst == nullptr ||
      dom == nullptr) {
    return 0;
  }
  if (PointerAvailableAtHeader(ptr_id, header, merge_inst, dom)) return ptr_id;
  if (!CanMaterializePointerAtHeader(ptr_id, header, merge_inst, dom)) return 0;

  Instruction* ptr_def = get_def_use_mgr()->GetDef(ptr_id);
  if (ptr_def == nullptr) return 0;
  const uint32_t new_id = TakeNextId();
  if (new_id == 0) return 0;

  std::unique_ptr<Instruction> clone(ptr_def->Clone(context()));
  clone->SetResultId(new_id);
  Instruction* cloned = clone.release();
  cloned->InsertBefore(merge_inst);
  context()->AnalyzeDefUse(cloned);
  context()->set_instr_block(cloned, header);
  return new_id;
}

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

Instruction* LoadStoreMotionPass::FindMatchingLoad(BasicBlock* arm,
                                                   Instruction* load,
                                                   uint32_t ptr_id) {
  if (arm == nullptr || load == nullptr || ptr_id == 0) return nullptr;
  IRContext* ctx = context();

  MemoryAccessInfo load_access;
  if (!ParseMemoryAccess(load, kLoadMaskIndex, &load_access)) return nullptr;
  if (!IsSupportedMemoryAccess(load_access)) return nullptr;
  const bool load_relaxed =
      ctx->get_decoration_mgr()->HasDecoration(
          load->result_id(), uint32_t(spv::Decoration::RelaxedPrecision));

  for (Instruction& inst : *arm) {
    if (inst.opcode() != spv::Op::OpLoad) continue;
    if (&inst == load) continue;
    if (inst.type_id() != load->type_id()) continue;
    if (inst.NumInOperands() < 1) continue;

    const uint32_t other_ptr_id = inst.GetSingleWordInOperand(0);
    if (QueryAlias(ptr_id, other_ptr_id, ctx) != AliasResult::MustAlias) {
      continue;
    }

    MemoryAccessInfo other_access;
    if (!ParseMemoryAccess(&inst, kLoadMaskIndex, &other_access)) continue;
    if (!MemoryAccessCompatible(load_access, other_access)) continue;

    // A decoration other than RelaxedPrecision on either result would have to be
    // carried over to the merged load; refuse instead of guessing.
    if (HasNonRelaxedPrecisionDecoration(ctx, load->result_id())) continue;
    if (HasNonRelaxedPrecisionDecoration(ctx, inst.result_id())) continue;
    (void)load_relaxed;

    return &inst;
  }
  return nullptr;
}

Instruction* LoadStoreMotionPass::FindMatchingStore(BasicBlock* arm,
                                                    Instruction* store,
                                                    uint32_t ptr_id) {
  if (arm == nullptr || store == nullptr || ptr_id == 0) return nullptr;
  IRContext* ctx = context();

  if (store->NumInOperands() < 2) return nullptr;
  MemoryAccessInfo store_access;
  if (!ParseMemoryAccess(store, kStoreMaskIndex, &store_access)) return nullptr;
  if (!IsSupportedMemoryAccess(store_access)) return nullptr;
  const uint32_t value_a = store->GetSingleWordInOperand(1);

  for (auto it = arm->rbegin(); it != arm->rend(); ++it) {
    Instruction& inst = *it;
    if (inst.opcode() != spv::Op::OpStore) continue;
    if (&inst == store) continue;
    if (inst.NumInOperands() < 2) continue;

    const uint32_t other_ptr_id = inst.GetSingleWordInOperand(0);
    if (QueryAlias(ptr_id, other_ptr_id, ctx) != AliasResult::MustAlias) {
      continue;
    }

    MemoryAccessInfo other_access;
    if (!ParseMemoryAccess(&inst, kStoreMaskIndex, &other_access)) continue;
    if (!MemoryAccessCompatible(store_access, other_access)) continue;

    // The two stored objects must share a type so a single `OpPhi` (or a single
    // store) can represent both.
    Instruction* value_def_a = get_def_use_mgr()->GetDef(value_a);
    Instruction* value_def_b =
        get_def_use_mgr()->GetDef(inst.GetSingleWordInOperand(1));
    if (value_def_a == nullptr || value_def_b == nullptr) continue;
    if (value_def_a->type_id() == 0) continue;
    if (value_def_a->type_id() != value_def_b->type_id()) continue;

    return &inst;
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// Load hoisting
// ---------------------------------------------------------------------------

bool LoadStoreMotionPass::MergeLoads(BasicBlock* header,
                                     DominatorAnalysis* dom) {
  if (header == nullptr || dom == nullptr) return false;

  BasicBlock* arm_a = nullptr;
  BasicBlock* arm_b = nullptr;
  GetDiamondArms(header, &arm_a, &arm_b);
  if (arm_a == nullptr || arm_b == nullptr) return false;

  Instruction* merge_inst = header->GetMergeInst();
  if (merge_inst == nullptr) return false;

  IRContext* ctx = context();
  const size_t size_b = CountInstructions(arm_b);
  size_t num_loads = 0;
  bool merged = false;

  for (auto it = arm_a->begin(); it != arm_a->end();) {
    Instruction& inst = *it;
    ++it;

    if (inst.opcode() != spv::Op::OpLoad) continue;
    if (inst.NumInOperands() < 1) continue;

    const uint32_t ptr_a_id = inst.GetSingleWordInOperand(0);
    if (ctx->get_def_use_mgr()->GetDef(ptr_a_id) == nullptr) continue;

    // Volatile / coherent / atomically-scoped loads may not be merged.
    if (IsVolatileOrCoherentAccess(&inst, ctx)) continue;

    MemoryAccessInfo access_a;
    if (!ParseMemoryAccess(&inst, kLoadMaskIndex, &access_a)) continue;
    if (!IsSupportedMemoryAccess(access_a)) continue;

    // Nothing may read or clobber the location between the arm entry and the
    // load, otherwise moving the load to the header changes its value.
    if (HasMemoryHazardBetween(&*arm_a->begin(), &inst, ptr_a_id,
                               /*check_loads=*/false, ctx)) {
      continue;
    }

    ++num_loads;
    if (num_loads * size_b >= kMagicCompileTimeControl) break;

    Instruction* match = FindMatchingLoad(arm_b, &inst, ptr_a_id);
    if (match == nullptr) continue;
    if (match->NumInOperands() < 1) continue;
    const uint32_t ptr_b_id = match->GetSingleWordInOperand(0);

    if (HasMemoryHazardBetween(&*arm_b->begin(), match, ptr_b_id,
                               /*check_loads=*/false, ctx)) {
      continue;
    }

    Instruction* match_inst = match;
    Instruction* other_inst = &inst;
    const uint32_t other_ptr_id = ptr_b_id;

    MemoryAccessInfo access_b;
    if (!ParseMemoryAccess(match_inst, kLoadMaskIndex, &access_b)) continue;
    if (!MemoryAccessCompatible(access_a, access_b)) continue;

    // Pick (or build) a pointer that is available in the header.
    uint32_t header_ptr_id = 0;
    if (PointerAvailableAtHeader(ptr_a_id, header, merge_inst, dom)) {
      header_ptr_id = ptr_a_id;
    } else if (PointerAvailableAtHeader(other_ptr_id, header, merge_inst, dom)) {
      header_ptr_id = other_ptr_id;
    } else {
      header_ptr_id =
          MaterializePointerAtHeader(ptr_a_id, header, merge_inst, dom);
      if (header_ptr_id == 0) {
        header_ptr_id =
            MaterializePointerAtHeader(other_ptr_id, header, merge_inst, dom);
      }
      if (header_ptr_id == 0) { continue; }
    }

    const uint32_t new_id = TakeNextId();
    if (new_id == 0) continue;

    std::vector<Operand> operands;
    operands.push_back({SPV_OPERAND_TYPE_ID, {header_ptr_id}});
    AppendMergedMemoryAccess(access_a, access_b, &operands);

    auto new_load_inst = std::unique_ptr<Instruction>(new Instruction(
        ctx, spv::Op::OpLoad, other_inst->type_id(), new_id,
        std::move(operands)));
    Instruction* new_load = new_load_inst.release();
    new_load->InsertBefore(merge_inst);
    ctx->AnalyzeDefUse(new_load);
    ctx->set_instr_block(new_load, header);

    if (ctx->get_decoration_mgr()->HasDecoration(
            other_inst->result_id(),
            uint32_t(spv::Decoration::RelaxedPrecision)) &&
        ctx->get_decoration_mgr()->HasDecoration(
            match_inst->result_id(),
            uint32_t(spv::Decoration::RelaxedPrecision))) {
      ctx->get_decoration_mgr()->AddDecoration(
          new_id, uint32_t(spv::Decoration::RelaxedPrecision));
    }

    ctx->ReplaceAllUsesWith(other_inst->result_id(), new_id);
    ctx->ReplaceAllUsesWith(match_inst->result_id(), new_id);
    ctx->KillInst(other_inst);
    ctx->KillInst(match_inst);

    merged = true;
  }

  return merged;
}

// ---------------------------------------------------------------------------
// Store sinking
// ---------------------------------------------------------------------------

bool LoadStoreMotionPass::MergeStores(BasicBlock* header, BasicBlock* merge,
                                      DominatorAnalysis* dom) {
  if (header == nullptr || merge == nullptr || dom == nullptr) return false;

  Instruction* merge_inst = header->GetMergeInst();
  if (merge_inst == nullptr) return false;

  BasicBlock* arm_a = nullptr;
  BasicBlock* arm_b = nullptr;
  GetDiamondArms(header, &arm_a, &arm_b);
  if (arm_a == nullptr || arm_b == nullptr) return false;

  // The merge block must be reachable from exactly the two arms.
  const std::vector<uint32_t>& merge_preds = cfg()->preds(merge->id());
  if (merge_preds.size() != 2) return false;
  const uint32_t first_pred = merge_preds[0];
  const uint32_t second_pred = merge_preds[1];
  const bool preds_match =
      (first_pred == arm_a->id() && second_pred == arm_b->id()) ||
      (first_pred == arm_b->id() && second_pred == arm_a->id());
  if (!preds_match) return false;

  IRContext* ctx = context();
  const size_t size_b = CountInstructions(arm_b);
  size_t num_stores = 0;
  bool merged = false;

  // Walk arm A backwards so the sunk stores are emitted in program order.
  // The cursor is a raw pointer because the instruction that is being sunk is
  // deleted; a reverse iterator would keep pointing at it.
  Instruction* candidate = arm_a->terminator();
  while (candidate != nullptr) {
    Instruction* previous = candidate->PreviousNode();
    Instruction& inst = *candidate;
    candidate = previous;

    if (inst.opcode() != spv::Op::OpStore) continue;
    if (inst.NumInOperands() < 2) continue;

    const uint32_t ptr_a_id = inst.GetSingleWordInOperand(0);
    const uint32_t value_a = inst.GetSingleWordInOperand(1);
    if (ctx->get_def_use_mgr()->GetDef(ptr_a_id) == nullptr) continue;

    if (IsVolatileOrCoherentAccess(&inst, ctx)) continue;

    MemoryAccessInfo access_a;
    if (!ParseMemoryAccess(&inst, kStoreMaskIndex, &access_a)) continue;
    if (!IsSupportedMemoryAccess(access_a)) continue;

    // Nothing after this store in its own arm may observe or clobber the
    // location. Note: inst.NextNode(), because the store itself targets
    // ptr_a_id.
    if (HasMemoryHazardBetween(inst.NextNode(), /*to=*/nullptr, ptr_a_id,
                               /*check_loads=*/true, ctx)) {
      continue;
    }

    ++num_stores;
    if (num_stores * size_b >= kMagicCompileTimeControl) break;

    Instruction* match = FindMatchingStore(arm_b, &inst, ptr_a_id);
    if (match == nullptr) continue;

    const uint32_t ptr_b_id = match->GetSingleWordInOperand(0);
    const uint32_t value_b = match->GetSingleWordInOperand(1);

    if (HasMemoryHazardBetween(match->NextNode(), /*to=*/nullptr, ptr_b_id,
                               /*check_loads=*/true, ctx)) {
      continue;
    }

    MemoryAccessInfo access_b;
    if (!ParseMemoryAccess(match, kStoreMaskIndex, &access_b)) continue;
    if (!MemoryAccessCompatible(access_a, access_b)) continue;

    Instruction* value_def_a = ctx->get_def_use_mgr()->GetDef(value_a);
    if (value_def_a == nullptr) continue;
    const uint32_t val_type_id = value_def_a->type_id();
    if (val_type_id == 0) continue;

    // A synthesized OpPhi of a restricted small type (e.g. an 8-bit storage
    // char without the Int8 capability) would be invalid; leave this store
    // pair in place instead.
    if (value_a != value_b && IsLimitedUseSmallType(ctx, val_type_id))
      continue;

    // Recompute the insertion point on every sunk store: all `OpPhi`s must end
    // up before all `OpStore`s, and later sinks must go before earlier ones to
    // preserve program order.
    Instruction* first_non_phi = FirstNonPhi(merge);
    if (first_non_phi == nullptr) continue;

    uint32_t header_ptr_id = 0;
    if (PointerAvailableAtHeader(ptr_a_id, header, merge_inst, dom)) {
      header_ptr_id = ptr_a_id;
    } else if (PointerAvailableAtHeader(ptr_b_id, header, merge_inst, dom)) {
      header_ptr_id = ptr_b_id;
    } else {
      header_ptr_id =
          MaterializePointerAtHeader(ptr_a_id, header, merge_inst, dom);
      if (header_ptr_id == 0) {
        header_ptr_id =
            MaterializePointerAtHeader(ptr_b_id, header, merge_inst, dom);
      }
      if (header_ptr_id == 0) continue;
    }

    uint32_t stored_value_id = value_a;
    if (value_a != value_b) {
      const uint32_t phi_id = TakeNextId();
      if (phi_id == 0) continue;
      std::vector<Operand> phi_operands{
          {SPV_OPERAND_TYPE_ID, {value_a}},
          {SPV_OPERAND_TYPE_ID, {arm_a->id()}},
          {SPV_OPERAND_TYPE_ID, {value_b}},
          {SPV_OPERAND_TYPE_ID, {arm_b->id()}}};
      auto phi_inst = std::unique_ptr<Instruction>(new Instruction(
          ctx, spv::Op::OpPhi, val_type_id, phi_id, std::move(phi_operands)));
      Instruction* phi = phi_inst.release();
      phi->InsertBefore(first_non_phi);
      ctx->AnalyzeDefUse(phi);
      ctx->set_instr_block(phi, merge);
      stored_value_id = phi_id;
    }

    std::vector<Operand> store_operands;
    store_operands.push_back({SPV_OPERAND_TYPE_ID, {header_ptr_id}});
    store_operands.push_back({SPV_OPERAND_TYPE_ID, {stored_value_id}});
    AppendMergedMemoryAccess(access_a, access_b, &store_operands);

    auto new_store_inst = std::unique_ptr<Instruction>(new Instruction(
        ctx, spv::Op::OpStore, 0, 0, std::move(store_operands)));
    Instruction* new_store = new_store_inst.release();
    new_store->InsertBefore(first_non_phi);
    ctx->AnalyzeDefUse(new_store);
    ctx->set_instr_block(new_store, merge);

    ctx->KillInst(&inst);
    ctx->KillInst(match);

    merged = true;
  }

  return merged;
}

}  // namespace opt
}  // namespace spvtools
