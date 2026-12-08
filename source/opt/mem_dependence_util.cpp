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

#include "source/opt/mem_dependence_util.h"

#include <algorithm>
#include <cstddef>
#include <limits>

#include "source/opt/constants.h"
#include "source/opt/decoration_manager.h"
#include "source/opt/ir_context.h"
#include "source/opt/module.h"

namespace spvtools {
namespace opt {
namespace {

// Maximum number of backward steps DecomposePointer will take before it gives
// up and reports an unknown root.
constexpr uint32_t kMaxPointerWalkDepth = 32;

// Upper bound on the recursive type-size walk.
constexpr uint32_t kMaxTypeSizeDepth = 8;

// Returns the instruction defining |id|, or nullptr.
Instruction* Def(IRContext* ctx, uint32_t id) {
  if (ctx == nullptr || id == 0) return nullptr;
  return ctx->get_def_use_mgr()->GetDef(id);
}

// Returns the pointee type id of the pointer type |ptr_type_id|, or 0.
// `OpTypePointer` has no result type, so the pointee is in-operand 1.
uint32_t PointeeTypeId(IRContext* ctx, uint32_t ptr_type_id) {
  Instruction* ptr_type = Def(ctx, ptr_type_id);
  if (ptr_type == nullptr || ptr_type->opcode() != spv::Op::OpTypePointer ||
      ptr_type->NumInOperands() < 2) {
    return 0;
  }
  return ptr_type->GetSingleWordInOperand(1);
}

// Returns the storage class of the pointer type |ptr_type_id|, or Max.
spv::StorageClass PointerStorageClass(IRContext* ctx, uint32_t ptr_type_id) {
  Instruction* ptr_type = Def(ctx, ptr_type_id);
  if (ptr_type == nullptr || ptr_type->opcode() != spv::Op::OpTypePointer ||
      ptr_type->NumInOperands() < 1) {
    return spv::StorageClass::Max;
  }
  return static_cast<spv::StorageClass>(ptr_type->GetSingleWordInOperand(0));
}

// Returns true when OpMemberDecorate |member| |decoration| is applied to the
// struct type |struct_id|.
bool HasMemberDecoration(IRContext* ctx, uint32_t struct_id, uint32_t member,
                         spv::Decoration decoration) {
  if (ctx == nullptr || struct_id == 0) return false;
  const uint32_t wanted = static_cast<uint32_t>(decoration);
  for (const Instruction& inst : ctx->module()->annotations()) {
    if (inst.opcode() != spv::Op::OpMemberDecorate) continue;
    if (inst.NumInOperands() < 3) continue;
    if (inst.GetSingleWordInOperand(0) != struct_id) continue;
    if (inst.GetSingleWordInOperand(1) != member) continue;
    if (inst.GetSingleWordInOperand(2) == wanted) return true;
  }
  return false;
}

// Returns true when ANY member of the struct type |struct_id| carries
// |decoration|.
bool AnyMemberHasDecoration(IRContext* ctx, uint32_t struct_id,
                            spv::Decoration decoration) {
  if (ctx == nullptr || struct_id == 0) return false;
  const uint32_t wanted = static_cast<uint32_t>(decoration);
  for (const Instruction& inst : ctx->module()->annotations()) {
    if (inst.opcode() != spv::Op::OpMemberDecorate) continue;
    if (inst.NumInOperands() < 3) continue;
    if (inst.GetSingleWordInOperand(0) != struct_id) continue;
    if (inst.GetSingleWordInOperand(2) == wanted) return true;
  }
  return false;
}

// Reads an integer constant (any width, signed or unsigned) from |id|.
bool GetConstantIntValue(IRContext* ctx, uint32_t id, int64_t* out) {
  if (ctx == nullptr || id == 0 || out == nullptr) return false;
  analysis::ConstantManager* const_mgr = ctx->get_constant_mgr();
  if (const_mgr == nullptr) return false;
  const analysis::Constant* cst = const_mgr->FindDeclaredConstant(id);
  if (cst == nullptr) return false;
  const analysis::IntConstant* int_cst = cst->AsIntConstant();
  if (int_cst == nullptr) {
    // An integer null constant is zero.
    if (cst->AsNullConstant() != nullptr) {
      const analysis::Type* type = cst->type();
      if (type != nullptr && type->AsInteger() != nullptr) {
        *out = 0;
        return true;
      }
    }
    return false;
  }
  *out = int_cst->GetSignExtendedValue();
  return true;
}

// ---------------------------------------------------------------------------
// Conservative layout helpers (used to separate distinct struct members).
// ---------------------------------------------------------------------------

// Returns the OpMemberDecorate Offset value for |member| of |struct_id|.
bool GetMemberOffset(IRContext* ctx, uint32_t struct_id, uint64_t member,
                     uint64_t* out) {
  if (ctx == nullptr || struct_id == 0 || out == nullptr) return false;
  const uint32_t wanted = static_cast<uint32_t>(spv::Decoration::Offset);
  for (const Instruction& inst : ctx->module()->annotations()) {
    if (inst.opcode() != spv::Op::OpMemberDecorate) continue;
    if (inst.NumInOperands() < 4) continue;
    if (inst.GetSingleWordInOperand(0) != struct_id) continue;
    if (inst.GetSingleWordInOperand(1) != member) continue;
    if (inst.GetSingleWordInOperand(2) != wanted) continue;
    *out = inst.GetSingleWordInOperand(3);
    return true;
  }
  return false;
}

// Returns the numeric ArrayStride decoration of a type when present.
bool GetArrayStride(IRContext* ctx, uint32_t type_id, uint64_t* out) {
  if (ctx == nullptr || type_id == 0 || out == nullptr) return false;
  const uint32_t wanted = static_cast<uint32_t>(spv::Decoration::ArrayStride);
  for (const Instruction& inst : ctx->module()->annotations()) {
    if (inst.opcode() != spv::Op::OpDecorate) continue;
    if (inst.NumInOperands() < 3) continue;
    if (inst.GetSingleWordInOperand(0) != type_id) continue;
    if (inst.GetSingleWordInOperand(1) != wanted) continue;
    *out = inst.GetSingleWordInOperand(2);
    return true;
  }
  return false;
}

// Conservative byte size of |type_id| derived from layout decorations.
// Returns 0 when the size cannot be determined; every caller must treat 0 as
// "unknown" and answer conservatively.
uint64_t GetConservativeTypeSize(IRContext* ctx, uint32_t type_id,
                                 uint32_t depth) {
  if (ctx == nullptr || type_id == 0 || depth > kMaxTypeSizeDepth) return 0;
  Instruction* type = Def(ctx, type_id);
  if (type == nullptr) return 0;
  switch (type->opcode()) {
    case spv::Op::OpTypeInt:
    case spv::Op::OpTypeFloat: {
      if (type->NumInOperands() < 1) return 0;
      const uint64_t width = type->GetSingleWordInOperand(0);
      if (width == 0 || (width % 8u) != 0u) return 0;
      return width / 8u;
    }
    case spv::Op::OpTypeVector: {
      if (type->NumInOperands() < 2) return 0;
      const uint64_t count = type->GetSingleWordInOperand(1);
      const uint64_t element = GetConservativeTypeSize(
          ctx, type->GetSingleWordInOperand(0), depth + 1);
      if (element == 0) return 0;
      return count * element;
    }
    case spv::Op::OpTypeMatrix: {
      if (type->NumInOperands() < 2) return 0;
      const uint64_t count = type->GetSingleWordInOperand(1);
      const uint64_t column = GetConservativeTypeSize(
          ctx, type->GetSingleWordInOperand(0), depth + 1);
      if (column == 0) return 0;
      return count * column;
    }
    case spv::Op::OpTypeArray: {
      if (type->NumInOperands() < 2) return 0;
      int64_t count = 0;
      if (!GetConstantIntValue(ctx, type->GetSingleWordInOperand(1), &count) ||
          count < 0) {
        return 0;
      }
      uint64_t stride = 0;
      if (!GetArrayStride(ctx, type_id, &stride) || stride == 0) return 0;
      return stride * static_cast<uint64_t>(count);
    }
    case spv::Op::OpTypeStruct: {
      const uint32_t members = type->NumInOperands();
      if (members == 0) return 0;
      uint64_t last_offset = 0;
      if (!GetMemberOffset(ctx, type_id, members - 1, &last_offset)) return 0;
      const uint64_t last_size = GetConservativeTypeSize(
          ctx, type->GetSingleWordInOperand(members - 1), depth + 1);
      if (last_size == 0) return 0;
      return last_offset + last_size;
    }
    default:
      return 0;
  }
}

// Returns true for the storage classes whose memory may be observed through
// another storage class pointer.
bool IsOverlappingStorageClass(spv::StorageClass sc) {
  switch (sc) {
    case spv::StorageClass::Generic:
    case spv::StorageClass::PhysicalStorageBuffer:
    case spv::StorageClass::Max:
      return true;
    default:
      return false;
  }
}

// Classifies a `Uniform` variable's pointee struct:
//   0 = unknown, 1 = UBO (Block, not BufferBlock), 2 = BufferBlock SSBO.
int ClassifyUniformBlock(IRContext* ctx, uint32_t var_id) {
  Instruction* var = Def(ctx, var_id);
  if (var == nullptr) return 0;
  uint32_t pointee_id = PointeeTypeId(ctx, var->type_id());
  // An array of blocks is still a block: unwrap the array.
  for (uint32_t guard = 0; guard < 4 && pointee_id != 0; ++guard) {
    Instruction* pointee = Def(ctx, pointee_id);
    if (pointee == nullptr) return 0;
      if (pointee->opcode() == spv::Op::OpTypeArray ||
          pointee->opcode() == spv::Op::OpTypeRuntimeArray) {
        if (pointee->NumInOperands() < 1) return 0;
        pointee_id = pointee->GetSingleWordInOperand(0);
        continue;
      }
    break;
  }
  if (pointee_id == 0) return 0;
  Instruction* pointee = Def(ctx, pointee_id);
  if (pointee == nullptr || pointee->opcode() != spv::Op::OpTypeStruct) {
    return 0;
  }
  analysis::DecorationManager* deco = ctx->get_decoration_mgr();
  if (deco == nullptr) return 0;
  const bool is_block =
      deco->HasDecoration(pointee_id, spv::Decoration::Block);
  const bool is_buffer_block =
      deco->HasDecoration(pointee_id, spv::Decoration::BufferBlock);
  if (is_buffer_block) return 2;
  if (is_block) return 1;
  return 0;
}

// Returns true when |id| carries Decoration::Restrict or
// Decoration::RestrictPointer.
bool IsRestrict(IRContext* ctx, uint32_t id) {
  if (ctx == nullptr || id == 0) return false;
  analysis::DecorationManager* deco = ctx->get_decoration_mgr();
  if (deco == nullptr) return false;
  return deco->HasDecoration(id, spv::Decoration::Restrict) ||
         deco->HasDecoration(id, spv::Decoration::RestrictPointer);
}

// Advances |cur_type_id| one aggregate level down, using the constant member
// value |constant_member| when the current type is a struct.
// Returns false when the resulting type cannot be determined.
bool AdvancePointeeType(IRContext* ctx, uint32_t* cur_type_id, uint32_t index_id,
                        bool* is_struct) {
  if (cur_type_id == nullptr || *cur_type_id == 0) return false;
  Instruction* type = Def(ctx, *cur_type_id);
  if (type == nullptr) return false;
  if (is_struct != nullptr) *is_struct = false;
  switch (type->opcode()) {
    case spv::Op::OpTypeStruct: {
      if (is_struct != nullptr) *is_struct = true;
      int64_t member = 0;
      if (!GetConstantIntValue(ctx, index_id, &member)) return false;
      if (member < 0 ||
          static_cast<uint32_t>(member) >= type->NumInOperands()) {
        return false;
      }
      *cur_type_id =
          type->GetSingleWordInOperand(static_cast<uint32_t>(member));
      return true;
    }
    case spv::Op::OpTypeArray:
    case spv::Op::OpTypeRuntimeArray: {
      if (type->NumInOperands() < 1) return false;
      *cur_type_id = type->GetSingleWordInOperand(0);
      return true;
    }
    case spv::Op::OpTypeVector:
    case spv::Op::OpTypeMatrix: {
      if (type->NumInOperands() < 1) return false;
      *cur_type_id = type->GetSingleWordInOperand(0);
      return true;
    }
    default:
      return false;
  }
}

// Returns the number of extra logical operands a memory access mask attaches
// (the alignment literal and the two memory-scope ids).
uint32_t MemoryAccessExtraOperandCount(uint32_t mask) {
  uint32_t count = 0;
  if (mask & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) ++count;
  if (mask &
      static_cast<uint32_t>(spv::MemoryAccessMask::MakePointerAvailable)) {
    ++count;
  }
  if (mask & static_cast<uint32_t>(spv::MemoryAccessMask::MakePointerVisible)) {
    ++count;
  }
  return count;
}

// Reads the optional memory access mask of a load/store/copy instruction.
// |index| is the logical in-operand index the mask would occupy.
bool ReadMemoryAccessMask(const Instruction* inst, uint32_t index,
                          uint32_t* mask) {
  if (inst == nullptr || mask == nullptr) return false;
  if (index >= inst->NumInOperands()) return false;
  const Operand& operand = inst->GetInOperand(index);
  if (operand.words.empty()) return false;
  const bool is_memory_access =
      operand.type == SPV_OPERAND_TYPE_MEMORY_ACCESS ||
      operand.type == SPV_OPERAND_TYPE_OPTIONAL_MEMORY_ACCESS;
  if (!is_memory_access) return false;
  *mask = operand.words[0];
  return true;
}

// Appends the pointer ids an instruction dereferences.
void CollectAccessPointerIds(const Instruction* inst,
                             std::vector<uint32_t>* ptr_ids) {
  if (inst == nullptr || ptr_ids == nullptr) return;
  auto push = [ptr_ids](uint32_t id) {
    if (id != 0) ptr_ids->push_back(id);
  };
  switch (inst->opcode()) {
    case spv::Op::OpCopyMemory:
    case spv::Op::OpCopyMemorySized:
      if (inst->NumInOperands() >= 1) push(inst->GetSingleWordInOperand(0));
      if (inst->NumInOperands() >= 2) push(inst->GetSingleWordInOperand(1));
      break;
    case spv::Op::OpLoad:
    case spv::Op::OpStore:
    default:
      if (inst->NumInOperands() >= 1) push(inst->GetSingleWordInOperand(0));
      break;
  }
}

// Returns true when |ptr_id|, its root variable, or any struct member traversed
// on the way to the root is decorated Volatile or Coherent.
bool HasVolatileOrCoherentDecoration(IRContext* ctx, uint32_t ptr_id) {
  if (ctx == nullptr || ptr_id == 0) return false;
  analysis::DecorationManager* deco = ctx->get_decoration_mgr();
  if (deco == nullptr) return false;
  if (deco->HasDecoration(ptr_id, spv::Decoration::Volatile) ||
      deco->HasDecoration(ptr_id, spv::Decoration::Coherent)) {
    return true;
  }
  CanonicalPointer canon = DecomposePointer(ptr_id, ctx);
  if (canon.base_var_id != 0 &&
      (deco->HasDecoration(canon.base_var_id, spv::Decoration::Volatile) ||
       deco->HasDecoration(canon.base_var_id, spv::Decoration::Coherent))) {
    return true;
  }
  if (canon.base_var_id == 0 || canon.index_ids.empty()) return false;
  Instruction* base = Def(ctx, canon.base_var_id);
  if (base == nullptr) return false;
  uint32_t cur_type = PointeeTypeId(ctx, base->type_id());
  for (uint32_t index_id : canon.index_ids) {
    if (cur_type == 0) return false;
    Instruction* type = Def(ctx, cur_type);
    if (type == nullptr) return false;
    if (type->opcode() == spv::Op::OpTypeStruct) {
      int64_t member = 0;
      if (GetConstantIntValue(ctx, index_id, &member) && member >= 0 &&
          static_cast<uint32_t>(member) < type->NumInOperands()) {
        if (HasMemberDecoration(ctx, cur_type, static_cast<uint32_t>(member),
                                spv::Decoration::Volatile) ||
            HasMemberDecoration(ctx, cur_type, static_cast<uint32_t>(member),
                                spv::Decoration::Coherent)) {
          return true;
        }
      } else if (AnyMemberHasDecoration(ctx, cur_type,
                                        spv::Decoration::Volatile) ||
                 AnyMemberHasDecoration(ctx, cur_type,
                                        spv::Decoration::Coherent)) {
        // Dynamic member index: conservatively treat every member as
        // qualified.
        return true;
      }
    }
    if (!AdvancePointeeType(ctx, &cur_type, index_id, nullptr)) return false;
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// DecomposePointer
// ---------------------------------------------------------------------------

CanonicalPointer DecomposePointer(uint32_t ptr_id, IRContext* ctx) {
  CanonicalPointer result;
  if (ptr_id == 0 || ctx == nullptr) return result;

  // Levels collected leaf-to-root; flattened root-to-leaf at the end.
  std::vector<std::vector<uint32_t>> levels;
  bool crossed_bitcast = false;
  uint32_t current = ptr_id;

  auto finish = [&](uint32_t base_id, spv::StorageClass sc) {
    result.base_var_id = base_id;
    result.storage_class = sc;
    result.crossed_bitcast = crossed_bitcast;
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
      result.index_ids.insert(result.index_ids.end(), it->begin(), it->end());
    }
  };

  for (uint32_t depth = 0; depth < kMaxPointerWalkDepth; ++depth) {
    Instruction* def = ctx->get_def_use_mgr()->GetDef(current);
    if (def == nullptr) return CanonicalPointer{};
    switch (def->opcode()) {
      case spv::Op::OpCopyObject: {
        if (def->NumInOperands() < 1) return CanonicalPointer{};
        current = def->GetSingleWordInOperand(0);
        break;
      }
      case spv::Op::OpBitcast: {
        if (def->NumInOperands() < 1) return CanonicalPointer{};
        crossed_bitcast = true;
        current = def->GetSingleWordInOperand(0);
        break;
      }
      case spv::Op::OpPtrAccessChain:
      case spv::Op::OpInBoundsPtrAccessChain: {
        // Dynamic element offset: the resulting address is pointer arithmetic
        // that this analysis does not model. Report an unknown root.
        return CanonicalPointer{};
      }
      case spv::Op::OpAccessChain:
      case spv::Op::OpInBoundsAccessChain: {
        if (def->NumInOperands() < 1) return CanonicalPointer{};
        std::vector<uint32_t> level;
        level.reserve(def->NumInOperands() - 1);
        for (uint32_t i = 1; i < def->NumInOperands(); ++i) {
          level.push_back(def->GetSingleWordInOperand(i));
        }
        levels.push_back(std::move(level));
        current = def->GetSingleWordInOperand(0);
        break;
      }
      case spv::Op::OpVariable: {
        spv::StorageClass sc = PointerStorageClass(ctx, def->type_id());
        if (sc == spv::StorageClass::Max && def->NumInOperands() >= 1) {
          sc = static_cast<spv::StorageClass>(def->GetSingleWordInOperand(0));
        }
        finish(def->result_id(), sc);
        return result;
      }
      case spv::Op::OpFunctionParameter: {
        finish(def->result_id(), PointerStorageClass(ctx, def->type_id()));
        return result;
      }
      default:
        // OpPhi, OpSelect, OpFunctionCall, OpConvertUToPtr, OpLoad, ... yield a
        // pointer whose origin this analysis cannot establish.
        return CanonicalPointer{};
    }
  }
  // Depth budget exhausted.
  return CanonicalPointer{};
}

// ---------------------------------------------------------------------------
// IsAliasedVariable / IsNonWritableBuffer
// ---------------------------------------------------------------------------

bool IsAliasedVariable(uint32_t var_id, IRContext* ctx) {
  if (var_id == 0 || ctx == nullptr) return false;
  analysis::DecorationManager* deco = ctx->get_decoration_mgr();
  if (deco == nullptr) return false;
  return deco->HasDecoration(var_id, spv::Decoration::Aliased) ||
         deco->HasDecoration(var_id, spv::Decoration::AliasedPointer);
}

bool IsNonWritableBuffer(uint32_t var_id, IRContext* ctx) {
  if (var_id == 0 || ctx == nullptr) return false;
  analysis::DecorationManager* deco = ctx->get_decoration_mgr();
  if (deco == nullptr) return false;
  if (deco->HasDecoration(var_id, spv::Decoration::NonWritable)) return true;

  Instruction* var = Def(ctx, var_id);
  if (var == nullptr) return false;
  const spv::StorageClass sc = PointerStorageClass(ctx, var->type_id());
  const uint32_t pointee_id = PointeeTypeId(ctx, var->type_id());
  Instruction* pointee = Def(ctx, pointee_id);

  switch (sc) {
    case spv::StorageClass::UniformConstant: {
      // A storage image (Sampled == 2) is writable through OpImageWrite; every
      // other UniformConstant resource (sampler, sampled image, texel buffer,
      // acceleration structure) is read-only.
      if (pointee != nullptr && pointee->opcode() == spv::Op::OpTypeImage &&
          pointee->NumInOperands() >= 6 &&
          pointee->GetSingleWordInOperand(5) == 2u) {
        return false;
      }
      return true;
    }
    case spv::StorageClass::PushConstant:
    case spv::StorageClass::Input:
      return true;
    case spv::StorageClass::Uniform: {
      if (ClassifyUniformBlock(ctx, var_id) == 1) return true;  // UBO
      break;
    }
    default:
      break;
  }

  // Any buffer whose pointee struct has at least one member, all decorated
  // NonWritable, is read-only.
  uint32_t struct_id = pointee_id;
  for (uint32_t guard = 0; guard < 4 && struct_id != 0; ++guard) {
    Instruction* type = Def(ctx, struct_id);
    if (type == nullptr) return false;
    if (type->opcode() == spv::Op::OpTypeArray ||
        type->opcode() == spv::Op::OpTypeRuntimeArray) {
      if (type->NumInOperands() < 1) return false;
      struct_id = type->GetSingleWordInOperand(0);
      continue;
    }
    break;
  }
  Instruction* struct_type = Def(ctx, struct_id);
  if (struct_type == nullptr ||
      struct_type->opcode() != spv::Op::OpTypeStruct) {
    return false;
  }
  const uint32_t member_count = struct_type->NumInOperands();
  if (member_count == 0) return false;
  for (uint32_t member = 0; member < member_count; ++member) {
    if (!HasMemberDecoration(ctx, struct_id, member,
                             spv::Decoration::NonWritable)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// IsVolatileOrCoherentAccess
// ---------------------------------------------------------------------------

bool IsVolatileOrCoherentAccess(const Instruction* mem_inst, IRContext* ctx) {
  if (mem_inst == nullptr || ctx == nullptr) return true;

  // Atomics are inherently synchronized accesses.
  switch (mem_inst->opcode()) {
    case spv::Op::OpAtomicLoad:
    case spv::Op::OpAtomicStore:
    case spv::Op::OpAtomicExchange:
    case spv::Op::OpAtomicCompareExchange:
    case spv::Op::OpAtomicCompareExchangeWeak:
    case spv::Op::OpAtomicIIncrement:
    case spv::Op::OpAtomicIDecrement:
    case spv::Op::OpAtomicIAdd:
    case spv::Op::OpAtomicISub:
    case spv::Op::OpAtomicSMin:
    case spv::Op::OpAtomicUMin:
    case spv::Op::OpAtomicSMax:
    case spv::Op::OpAtomicUMax:
    case spv::Op::OpAtomicAnd:
    case spv::Op::OpAtomicOr:
    case spv::Op::OpAtomicXor:
    case spv::Op::OpAtomicFAddEXT:
    case spv::Op::OpAtomicFMinEXT:
    case spv::Op::OpAtomicFMaxEXT:
    case spv::Op::OpAtomicFlagTestAndSet:
    case spv::Op::OpAtomicFlagClear:
      return true;
    default:
      break;
  }

  constexpr uint32_t kObservedMask =
      static_cast<uint32_t>(spv::MemoryAccessMask::Volatile) |
      static_cast<uint32_t>(spv::MemoryAccessMask::MakePointerAvailable) |
      static_cast<uint32_t>(spv::MemoryAccessMask::MakePointerVisible) |
      static_cast<uint32_t>(spv::MemoryAccessMask::NonPrivatePointer);

  uint32_t mask = 0;
  switch (mem_inst->opcode()) {
    case spv::Op::OpLoad: {
      if (ReadMemoryAccessMask(mem_inst, 1u, &mask) && (mask & kObservedMask)) {
        return true;
      }
      break;
    }
    case spv::Op::OpStore: {
      if (ReadMemoryAccessMask(mem_inst, 2u, &mask) && (mask & kObservedMask)) {
        return true;
      }
      break;
    }
    case spv::Op::OpCopyMemory: {
      if (ReadMemoryAccessMask(mem_inst, 2u, &mask) && (mask & kObservedMask)) {
        return true;
      }
      // The source mask, when present, follows the target mask (plus its
      // alignment / memory-scope operands).
      const uint32_t second_index = 2u + 1u + MemoryAccessExtraOperandCount(mask);
      mask = 0;
      if (ReadMemoryAccessMask(mem_inst, second_index, &mask) &&
          (mask & kObservedMask)) {
        return true;
      }
      break;
    }
    case spv::Op::OpCopyMemorySized: {
      if (ReadMemoryAccessMask(mem_inst, 3u, &mask) && (mask & kObservedMask)) {
        return true;
      }
      const uint32_t second_index = 3u + 1u + MemoryAccessExtraOperandCount(mask);
      mask = 0;
      if (ReadMemoryAccessMask(mem_inst, second_index, &mask) &&
          (mask & kObservedMask)) {
        return true;
      }
      break;
    }
    default:
      break;
  }

  std::vector<uint32_t> ptr_ids;
  CollectAccessPointerIds(mem_inst, &ptr_ids);
  for (uint32_t ptr_id : ptr_ids) {
    if (HasVolatileOrCoherentDecoration(ctx, ptr_id)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// QueryAlias
// ---------------------------------------------------------------------------

namespace {

// Rule 4 of QueryAlias: two distinct base variables.
AliasResult CompareDistinctBases(const CanonicalPointer& a,
                                 const CanonicalPointer& b, IRContext* ctx) {
  // Storage classes that may address the same bytes as another storage class:
  // a Generic pointer can be cast from (and to) any logical pointer, and a
  // PhysicalStorageBuffer pointer can address anything.
  const bool a_overlaps = IsOverlappingStorageClass(a.storage_class);
  const bool b_overlaps = IsOverlappingStorageClass(b.storage_class);
  if (a.storage_class != b.storage_class) {
    if (a_overlaps || b_overlaps) return AliasResult::MayAlias;
    return AliasResult::NoAlias;
  }
  // Same storage class from here on; the storage classes that can reach
  // unrelated memory are handled conservatively below.
  if (a_overlaps) return AliasResult::MayAlias;

  // A pointer parameter may have been handed an arbitrary address.
  Instruction* base_a = Def(ctx, a.base_var_id);
  Instruction* base_b = Def(ctx, b.base_var_id);
  if ((base_a != nullptr &&
       base_a->opcode() == spv::Op::OpFunctionParameter) ||
      (base_b != nullptr &&
       base_b->opcode() == spv::Op::OpFunctionParameter)) {
    return AliasResult::MayAlias;
  }

  const spv::StorageClass sc = a.storage_class;
  switch (sc) {
    case spv::StorageClass::Function:
    case spv::StorageClass::Private:
    case spv::StorageClass::Workgroup:
    case spv::StorageClass::Input:
    case spv::StorageClass::Output:
    case spv::StorageClass::PushConstant:
    case spv::StorageClass::UniformConstant:
      // Distinct variables of these storage classes can never overlap.
      return AliasResult::NoAlias;
    case spv::StorageClass::Uniform:
    case spv::StorageClass::StorageBuffer:
      break;
    default:
      return AliasResult::MayAlias;
  }

  // Buffer storage: Luisa aliases buffer views across bindings by default, so
  // two distinct buffers may overlap unless the module proves otherwise.
  if (IsAliasedVariable(a.base_var_id, ctx) ||
      IsAliasedVariable(b.base_var_id, ctx)) {
    return AliasResult::MayAlias;
  }
    if (IsRestrict(ctx, a.base_var_id) && IsRestrict(ctx, b.base_var_id)) {
      return AliasResult::NoAlias;
    }
  if (IsNonWritableBuffer(a.base_var_id, ctx) &&
      IsNonWritableBuffer(b.base_var_id, ctx)) {
    return AliasResult::NoAlias;
  }
  if (sc == spv::StorageClass::Uniform) {
    const int class_a = ClassifyUniformBlock(ctx, a.base_var_id);
    const int class_b = ClassifyUniformBlock(ctx, b.base_var_id);
    // A (read-only) UBO and a BufferBlock live in different descriptor kinds and
    // cannot address the same bytes.
    if ((class_a == 1 && class_b == 2) || (class_a == 2 && class_b == 1)) {
      return AliasResult::NoAlias;
    }
  }
  return AliasResult::MayAlias;
}

// Rule 5 of QueryAlias: the same base variable, compared index by index.
AliasResult CompareSameBase(const CanonicalPointer& a, const CanonicalPointer& b,
                            IRContext* ctx) {
  if (a.crossed_bitcast || b.crossed_bitcast) return AliasResult::MayAlias;

  Instruction* base = Def(ctx, a.base_var_id);
  if (base == nullptr) return AliasResult::MayAlias;
  uint32_t cur_type = PointeeTypeId(ctx, base->type_id());

  const size_t common = std::min(a.index_ids.size(), b.index_ids.size());
  for (size_t i = 0; i < common; ++i) {
    const uint32_t index_a = a.index_ids[i];
    const uint32_t index_b = b.index_ids[i];
    int64_t val_a = 0;
    int64_t val_b = 0;
    const bool const_a = GetConstantIntValue(ctx, index_a, &val_a);
    const bool const_b = GetConstantIntValue(ctx, index_b, &val_b);

    if (index_a == index_b || (const_a && const_b && val_a == val_b)) {
      // Same index: keep descending.
      Instruction* type = Def(ctx, cur_type);
      if (type == nullptr) return AliasResult::MayAlias;
      if (type->opcode() == spv::Op::OpTypeStruct) {
        const uint32_t member_index = const_a ? index_a : index_b;
        if (!AdvancePointeeType(ctx, &cur_type, member_index, nullptr)) {
          // Dynamic struct member index: the members cannot be separated.
          return AliasResult::MayAlias;
        }
      } else if (!AdvancePointeeType(ctx, &cur_type, index_a, nullptr)) {
        return AliasResult::MayAlias;
      }
      continue;
    }

    if (!const_a || !const_b) {
      // At least one dynamic index: cannot separate the accessed locations.
      return AliasResult::MayAlias;
    }

    Instruction* type = Def(ctx, cur_type);
    if (type == nullptr) return AliasResult::MayAlias;
    if (type->opcode() == spv::Op::OpTypeStruct) {
      if (val_a < 0 || val_b < 0) return AliasResult::MayAlias;
      const auto member_a = static_cast<uint32_t>(val_a);
      const auto member_b = static_cast<uint32_t>(val_b);
      if (member_a >= type->NumInOperands() ||
          member_b >= type->NumInOperands()) {
        return AliasResult::MayAlias;
      }
      uint64_t off_a = 0;
      uint64_t off_b = 0;
      const bool has_off_a = GetMemberOffset(ctx, cur_type, member_a, &off_a);
      const bool has_off_b = GetMemberOffset(ctx, cur_type, member_b, &off_b);
      if (!has_off_a && !has_off_b) {
        // A struct without explicit layout (Function/Private/Workgroup
        // aggregates): two distinct members are disjoint.
        return AliasResult::NoAlias;
      }
      if (!has_off_a || !has_off_b) return AliasResult::MayAlias;
      if (off_a == off_b) return AliasResult::MayAlias;
      const uint32_t low_member = off_a < off_b ? member_a : member_b;
      const uint64_t low_offset = std::min(off_a, off_b);
      const uint64_t high_offset = std::max(off_a, off_b);
      const uint64_t low_size = GetConservativeTypeSize(
          ctx, type->GetSingleWordInOperand(low_member), 0);
      if (low_size != 0 && low_offset + low_size <= high_offset) {
        return AliasResult::NoAlias;
      }
      return AliasResult::MayAlias;
    }
    if (type->opcode() == spv::Op::OpTypeArray ||
        type->opcode() == spv::Op::OpTypeRuntimeArray ||
        type->opcode() == spv::Op::OpTypeVector ||
        type->opcode() == spv::Op::OpTypeMatrix) {
      uint64_t stride = 0;
      if (GetArrayStride(ctx, cur_type, &stride) && stride == 0) {
        return AliasResult::MayAlias;
      }
      // Distinct constant element indices address distinct elements.
      return AliasResult::NoAlias;
    }
    return AliasResult::MayAlias;
  }

  if (a.index_ids.size() == b.index_ids.size()) return AliasResult::MustAlias;
  // One chain is a strict prefix of the other: a whole aggregate versus one of
  // its members.
  return AliasResult::MayAlias;
}

}  // namespace

AliasResult QueryAlias(uint32_t ptr_a, uint32_t ptr_b, IRContext* ctx) {
  if (ptr_a == 0 || ptr_b == 0 || ctx == nullptr) return AliasResult::MayAlias;
  if (ptr_a == ptr_b) return AliasResult::MustAlias;

  const CanonicalPointer a = DecomposePointer(ptr_a, ctx);
  const CanonicalPointer b = DecomposePointer(ptr_b, ctx);
  if (a.base_var_id == 0 || b.base_var_id == 0) return AliasResult::MayAlias;

  if (a.base_var_id != b.base_var_id) {
    return CompareDistinctBases(a, b, ctx);
  }
  return CompareSameBase(a, b, ctx);
}

// ---------------------------------------------------------------------------
// HasMemoryHazardBetween
// ---------------------------------------------------------------------------

bool HasMemoryHazardBetween(const Instruction* from, const Instruction* to,
                            uint32_t ptr_id, bool check_loads,
                            IRContext* ctx) {
  if (ctx == nullptr) return true;

  for (const Instruction* curr = from; curr != nullptr && curr != to;
       curr = curr->NextNode()) {
    // Anything that can leave the straight-line region, synchronize with other
    // invocations, or terminate the invocation is a hard hazard.
    switch (curr->opcode()) {
      case spv::Op::OpFunctionCall:
      case spv::Op::OpControlBarrier:
      case spv::Op::OpControlBarrierArriveEXT:
      case spv::Op::OpControlBarrierWaitEXT:
      case spv::Op::OpMemoryBarrier:
      case spv::Op::OpMemoryNamedBarrier:
      case spv::Op::OpKill:
      case spv::Op::OpTerminateInvocation:
      case spv::Op::OpDemoteToHelperInvocation:
      case spv::Op::OpUnreachable:
      case spv::Op::OpReturn:
      case spv::Op::OpReturnValue:
        return true;
      default:
        break;
    }

    if (IsMemoryModifier(curr)) {
      if (IsVolatileOrCoherentAccess(curr, ctx)) return true;
      if (curr->NumInOperands() < 1) return true;
      const uint32_t mod_ptr_id = curr->GetSingleWordInOperand(0);
      if (QueryAlias(mod_ptr_id, ptr_id, ctx) != AliasResult::NoAlias) {
        return true;
      }
      // A copy also reads its source.
      if (check_loads && (curr->opcode() == spv::Op::OpCopyMemory ||
                          curr->opcode() == spv::Op::OpCopyMemorySized) &&
          curr->NumInOperands() >= 2) {
        const uint32_t src_id = curr->GetSingleWordInOperand(1);
        if (QueryAlias(src_id, ptr_id, ctx) != AliasResult::NoAlias) {
          return true;
        }
      }
    }

    if (!check_loads && curr->opcode() != spv::Op::OpLoad) continue;

    switch (curr->opcode()) {
      case spv::Op::OpLoad:
      case spv::Op::OpAtomicLoad:
      case spv::Op::OpCooperativeMatrixLoadKHR:
      case spv::Op::OpCooperativeMatrixLoadNV:
      case spv::Op::OpCooperativeVectorLoadNV:
      case spv::Op::OpImageRead: {
        if (IsVolatileOrCoherentAccess(curr, ctx)) return true;
        if (check_loads && curr->NumInOperands() >= 1) {
          const uint32_t read_ptr_id = curr->GetSingleWordInOperand(0);
          if (QueryAlias(read_ptr_id, ptr_id, ctx) != AliasResult::NoAlias) {
            return true;
          }
        }
        break;
      }
      case spv::Op::OpCooperativeVectorMatrixMulNV:
      case spv::Op::OpCooperativeVectorMatrixMulAddNV: {
        if (IsVolatileOrCoherentAccess(curr, ctx)) return true;
        if (check_loads) {
          if (curr->NumInOperands() < 3) return true;
          const uint32_t matrix_id = curr->GetSingleWordInOperand(2);
          if (QueryAlias(matrix_id, ptr_id, ctx) != AliasResult::NoAlias) {
            return true;
          }
          if (curr->opcode() == spv::Op::OpCooperativeVectorMatrixMulAddNV) {
            if (curr->NumInOperands() < 6) return true;
            const uint32_t bias_id = curr->GetSingleWordInOperand(5);
            if (QueryAlias(bias_id, ptr_id, ctx) != AliasResult::NoAlias) {
              return true;
            }
          }
        }
        break;
      }
      case spv::Op::OpCopyMemory:
      case spv::Op::OpCopyMemorySized: {
        if (IsVolatileOrCoherentAccess(curr, ctx)) return true;
        if (check_loads && curr->NumInOperands() >= 2) {
          const uint32_t src_id = curr->GetSingleWordInOperand(1);
          if (QueryAlias(src_id, ptr_id, ctx) != AliasResult::NoAlias) {
            return true;
          }
        }
        break;
      }
      default:
        break;
    }
  }
  return false;
}

}  // namespace opt
}  // namespace spvtools
