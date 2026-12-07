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

#include "source/opt/infer_alignment_pass.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "source/opt/constants.h"
#include "source/opt/decoration_manager.h"
#include "source/opt/def_use_manager.h"
#include "source/opt/instruction.h"
#include "source/opt/ir_context.h"
#include "source/opt/module.h"
#include "source/opt/types.h"

namespace spvtools {
namespace opt {

namespace {

constexpr uint32_t kOpLoadInOperandPointer = 0u;
constexpr uint32_t kOpLoadInOperandMemoryOperands = 1u;
constexpr uint32_t kOpStoreInOperandPointer = 0u;
constexpr uint32_t kOpStoreInOperandObject = 1u;
constexpr uint32_t kOpStoreInOperandMemoryOperands = 2u;

// Maximum alignment to infer (16 bytes = 128 bits).
constexpr uint32_t kMaxInferredAlignment = 16u;

// Depth guard for the recursive pointer/type walks.
constexpr uint32_t kMaxWalkDepth = 64u;

[[nodiscard]] constexpr bool IsPowerOfTwo(uint32_t value) noexcept {
  return value != 0u && (value & (value - 1u)) == 0u;
}

// Largest power of two that divides |value|, capped at |kMaxInferredAlignment|.
// A zero offset restricts nothing.
[[nodiscard]] uint32_t LargestPow2DivisorCapped(uint64_t value) noexcept {
  if (value == 0u) {
    return kMaxInferredAlignment;
  }
  const uint64_t lowest_bit = value & (~value + 1u);
  return static_cast<uint32_t>(
      std::min<uint64_t>(lowest_bit, kMaxInferredAlignment));
}

// The storage classes whose load/store alignment this pass models. Everything
// else (`Input`, `Output`, `PushConstant`, `UniformConstant`, `Image`, ...) is
// left completely alone.
[[nodiscard]] constexpr bool IsSupportedStorageClass(
    spv::StorageClass storage_class) noexcept {
  switch (storage_class) {
    case spv::StorageClass::StorageBuffer:
    case spv::StorageClass::Uniform:
    case spv::StorageClass::Workgroup:
    case spv::StorageClass::Function:
    case spv::StorageClass::Private:
    case spv::StorageClass::PhysicalStorageBuffer:
      return true;
    default:
      return false;
  }
}

// These storage classes only carry alignment through explicit layout
// decorations (`Offset`, `ArrayStride`, `MatrixStride`); there is no implicit
// natural layout to fall back on.
[[nodiscard]] constexpr bool RequiresExplicitLayout(
    spv::StorageClass storage_class) noexcept {
  return storage_class == spv::StorageClass::StorageBuffer ||
         storage_class == spv::StorageClass::Uniform ||
         storage_class == spv::StorageClass::PhysicalStorageBuffer;
}

// Decodes an operand-sized (at most 64 bit) non-negative integer constant. A
// negative signed value, a non-integer type, or an id that is not a declared
// constant all make the index "not statically known".
[[nodiscard]] bool GetNonNegativeConstant(IRContext* context, uint32_t id,
                                          uint64_t* out_value) {
  const analysis::Constant* constant =
      context->get_constant_mgr()->FindDeclaredConstant(id);
  if (constant == nullptr) {
    return false;
  }
  const analysis::IntConstant* int_constant = constant->AsIntConstant();
  if (int_constant == nullptr) {
    return false;
  }
  const analysis::Integer* int_type = int_constant->type()->AsInteger();
  if (int_type == nullptr || int_type->width() > 64u) {
    return false;
  }
  if (int_type->IsSigned() && int_constant->GetSignExtendedValue() < 0) {
    return false;
  }
  *out_value = int_constant->GetZeroExtendedValue();
  return true;
}

// Finds the (member) decoration instruction of |id| whose operand |index| is
// |decoration|. Decoration groups are resolved by the decoration manager.
[[nodiscard]] const Instruction* FindDecorationInstruction(
    IRContext* context, uint32_t id, spv::Decoration decoration,
    bool member_decoration) {
  const auto wanted = static_cast<uint32_t>(decoration);
  for (const Instruction* candidate :
       context->get_decoration_mgr()->GetDecorationsFor(id, false)) {
    if (candidate == nullptr) {
      continue;
    }
    const spv::Op opcode = candidate->opcode();
    if (member_decoration) {
      if (opcode != spv::Op::OpMemberDecorate || candidate->NumInOperands() < 3u) {
        continue;
      }
      if (candidate->GetSingleWordInOperand(2) == wanted) {
        return candidate;
      }
    } else {
      if ((opcode != spv::Op::OpDecorate &&
           opcode != spv::Op::OpDecorateId) ||
          candidate->NumInOperands() < 2u) {
        continue;
      }
      if (candidate->GetSingleWordInOperand(1) == wanted) {
        return candidate;
      }
    }
  }
  return nullptr;
}

// Pointee type id of a pointer id, or zero when |pointer_id| is not a pointer in
// the `OpTypePointer` sense (`OpTypeUntypedPointerKHR`, non-pointer types, ...).
[[nodiscard]] uint32_t PointeeTypeId(IRContext* context,
                                     uint32_t pointer_id) {
  Instruction* def = context->get_def_use_mgr()->GetDef(pointer_id);
  if (def == nullptr) {
    return 0u;
  }
  Instruction* type_inst = context->get_def_use_mgr()->GetDef(def->type_id());
  if (type_inst == nullptr ||
      type_inst->opcode() != spv::Op::OpTypePointer) {
    return 0u;
  }
  return type_inst->GetSingleWordInOperand(1);
}

}  // namespace

uint32_t InferAlignmentPass::LargestScalarByteSize(uint32_t type_id) {
  if (type_id == 0u) {
    return 0u;
  }
  analysis::DefUseManager* def_use_mgr = get_def_use_mgr();
  const Instruction* type_inst = def_use_mgr->GetDef(type_id);
  if (type_inst == nullptr) {
    return 0u;
  }
  switch (type_inst->opcode()) {
    case spv::Op::OpTypeInt:
    case spv::Op::OpTypeFloat: {
      const uint32_t width = type_inst->GetSingleWordInOperand(0);
      return width < 8u ? 0u : width / 8u;
    }
    case spv::Op::OpTypeVector:
    case spv::Op::OpTypeMatrix:
    case spv::Op::OpTypeArray:
    case spv::Op::OpTypeRuntimeArray:
      return LargestScalarByteSize(type_inst->GetSingleWordInOperand(0));
    case spv::Op::OpTypeStruct: {
      uint32_t largest = 0u;
      for (uint32_t i = 0u; i < type_inst->NumInOperands(); ++i) {
        const uint32_t member_largest =
            LargestScalarByteSize(type_inst->GetSingleWordInOperand(i));
        if (member_largest == 0u) {
          // A `bool` (or any other scalar-less) member means the aggregate has
          // no scalar size at all.
          return 0u;
        }
        largest = std::max(largest, member_largest);
      }
      return largest;
    }
    default:
      // `OpTypeBool`, `OpTypePointer`, `OpTypeVoid`, opaque types, ...: no
      // integer or float scalar to align.
      return 0u;
  }
}

uint32_t InferAlignmentPass::NaturalAlignment(uint32_t type_id) {
  if (type_id == 0u) {
    return 0u;
  }
  analysis::DefUseManager* def_use_mgr = get_def_use_mgr();
  const Instruction* type_inst = def_use_mgr->GetDef(type_id);
  if (type_inst == nullptr) {
    return 0u;
  }
  switch (type_inst->opcode()) {
    case spv::Op::OpTypeInt:
    case spv::Op::OpTypeFloat: {
      const uint32_t width = type_inst->GetSingleWordInOperand(0);
      return width < 8u ? 0u : width / 8u;
    }
    case spv::Op::OpTypeVector: {
      const uint32_t component_count = type_inst->GetSingleWordInOperand(1);
      const uint32_t scalar_size =
          LargestScalarByteSize(type_inst->GetSingleWordInOperand(0));
      if (scalar_size == 0u) {
        return 0u;
      }
      const uint32_t multiplier = component_count == 2u ? 2u : 4u;
      return std::min(multiplier * scalar_size, kMaxInferredAlignment);
    }
    case spv::Op::OpTypeMatrix:
      return NaturalAlignment(type_inst->GetSingleWordInOperand(0));
    case spv::Op::OpTypeArray:
    case spv::Op::OpTypeRuntimeArray:
      return NaturalAlignment(type_inst->GetSingleWordInOperand(0));
    case spv::Op::OpTypeStruct: {
      if (type_inst->NumInOperands() == 0u) {
        return 0u;
      }
      uint32_t largest = 0u;
      for (uint32_t i = 0u; i < type_inst->NumInOperands(); ++i) {
        const uint32_t member_alignment =
            NaturalAlignment(type_inst->GetSingleWordInOperand(i));
        if (member_alignment == 0u) {
          return 0u;
        }
        largest = std::max(largest, member_alignment);
      }
      return std::min(largest, kMaxInferredAlignment);
    }
    case spv::Op::OpTypePointer:
      return NaturalAlignment(type_inst->GetSingleWordInOperand(1));
    default:
      return 0u;
  }
}

uint32_t InferAlignmentPass::ExplicitBlockBaseAlignment(uint32_t type_id) {
  analysis::DefUseManager* def_use_mgr = get_def_use_mgr();
  const Instruction* type_inst = def_use_mgr->GetDef(type_id);
  if (type_inst == nullptr || type_inst->opcode() != spv::Op::OpTypeStruct) {
    const uint32_t natural = NaturalAlignment(type_id);
    return natural == 0u ? 1u : std::min(natural, kMaxInferredAlignment);
  }

  uint32_t base = NaturalAlignment(type_id);
  if (base == 0u) {
    return 1u;
  }
  for (uint32_t member = 0u; member < type_inst->NumInOperands(); ++member) {
    const uint32_t member_type_id =
        type_inst->GetSingleWordInOperand(member);
    const uint32_t member_natural = NaturalAlignment(member_type_id);
    if (member_natural == 0u) {
      return 1u;
    }
    // A block member always has an explicit `Offset`.
    const Instruction* offset_decoration = nullptr;
    for (const Instruction* candidate :
         get_decoration_mgr()->GetDecorationsFor(type_id, false)) {
      if (candidate == nullptr ||
          candidate->opcode() != spv::Op::OpMemberDecorate ||
          candidate->NumInOperands() < 3u ||
          candidate->GetSingleWordInOperand(1) != member ||
          static_cast<spv::Decoration>(
              candidate->GetSingleWordInOperand(2)) != spv::Decoration::Offset) {
        continue;
      }
      offset_decoration = candidate;
      break;
    }
    if (offset_decoration == nullptr ||
        offset_decoration->NumInOperands() < 4u) {
      return 1u;
    }
    const uint32_t offset = offset_decoration->GetSingleWordInOperand(3);
    if (offset != 0u && (offset % member_natural) != 0u) {
      base = std::gcd(base, LargestPow2DivisorCapped(offset));
    }
    const Instruction* member_type_inst = def_use_mgr->GetDef(member_type_id);
    if (member_type_inst == nullptr) {
      return 1u;
    }
    if (member_type_inst->opcode() == spv::Op::OpTypeArray ||
        member_type_inst->opcode() == spv::Op::OpTypeRuntimeArray) {
      const Instruction* stride_decoration =
          FindDecorationInstruction(context(), member_type_id,
                                    spv::Decoration::ArrayStride, false);
      if (stride_decoration == nullptr ||
          stride_decoration->NumInOperands() < 3u) {
        return 1u;
      }
      const uint32_t stride = stride_decoration->GetSingleWordInOperand(2);
      if (stride == 0u) {
        return 1u;
      }
      base = std::gcd(base, LargestPow2DivisorCapped(stride));
    }
  }
  return std::min(base, kMaxInferredAlignment);
}

uint32_t InferAlignmentPass::KnownAlignment(uint32_t ptr_id, uint32_t depth) {
  if (ptr_id == 0u || depth > kMaxWalkDepth) {
    return 1u;
  }
  analysis::DefUseManager* def_use_mgr = get_def_use_mgr();
  Instruction* def = def_use_mgr->GetDef(ptr_id);
  if (def == nullptr) {
    return 1u;
  }
  Instruction* ptr_type_inst = def_use_mgr->GetDef(def->type_id());
  if (ptr_type_inst == nullptr ||
      ptr_type_inst->opcode() != spv::Op::OpTypePointer) {
    return 1u;
  }
  const auto storage_class = static_cast<spv::StorageClass>(
      ptr_type_inst->GetSingleWordInOperand(0));
  const bool requires_explicit_layout = RequiresExplicitLayout(storage_class);
  switch (def->opcode()) {
    case spv::Op::OpVariable: {
      // A literal `Alignment` decoration is the only decoration-based proof the
      // pass trusts, and it is never *added* here.
      if (const Instruction* alignment_decoration = FindDecorationInstruction(
              context(), ptr_id, spv::Decoration::Alignment, false)) {
        if (alignment_decoration->NumInOperands() >= 3u) {
          const uint32_t value =
              alignment_decoration->GetSingleWordInOperand(2);
          if (IsPowerOfTwo(value)) {
            return std::min(value, kMaxInferredAlignment);
          }
        }
      }
      const uint32_t pointee_type_id =
          ptr_type_inst->GetSingleWordInOperand(1);
      if (storage_class == spv::StorageClass::PhysicalStorageBuffer) {
        // A physical-storage-buffer pointer has no implicit alignment proof.
        return 1u;
      }
      if (storage_class == spv::StorageClass::StorageBuffer ||
          storage_class == spv::StorageClass::Uniform) {
        return ExplicitBlockBaseAlignment(pointee_type_id);
      }
      if (storage_class == spv::StorageClass::Function ||
          storage_class == spv::StorageClass::Private ||
          storage_class == spv::StorageClass::Workgroup) {
        const uint32_t natural = NaturalAlignment(pointee_type_id);
        return natural == 0u ? 1u : std::min(natural, kMaxInferredAlignment);
      }
      return 1u;
    }
    case spv::Op::OpAccessChain:
    case spv::Op::OpInBoundsAccessChain: {
      const uint32_t base_id = def->GetSingleWordInOperand(0);
      uint32_t align = KnownAlignment(base_id, depth + 1u);
      if (!IsPowerOfTwo(align) || align <= 1u) {
        return 1u;
      }
      uint32_t cur_type_id = PointeeTypeId(context(), base_id);
      // In SPIR-V an array of matrices inside a struct member carries the
      // `MatrixStride`/`RowMajor` of that member, so these flags survive an
      // array step and are only cleared by the matrix step itself.
      bool has_member_matrix_stride = false;
      uint32_t member_matrix_stride = 0u;
      bool member_row_major = false;
      for (uint32_t i = 1u; i < def->NumInOperands(); ++i) {
        const uint32_t index_id = def->GetSingleWordInOperand(i);
        uint64_t constant_index = 0u;
        const bool index_is_constant =
            GetNonNegativeConstant(context(), index_id, &constant_index);
        const Instruction* cur_type_inst = def_use_mgr->GetDef(cur_type_id);
        if (cur_type_inst == nullptr) {
          return 1u;
        }
        switch (cur_type_inst->opcode()) {
          case spv::Op::OpTypeStruct: {
            if (!index_is_constant ||
                constant_index >= cur_type_inst->NumInOperands()) {
              return 1u;
            }
            const auto member = static_cast<uint32_t>(constant_index);
            has_member_matrix_stride = false;
            member_matrix_stride = 0u;
            member_row_major = false;
            bool has_offset = false;
            uint32_t offset = 0u;
            for (const Instruction* decoration :
                 get_decoration_mgr()->GetDecorationsFor(cur_type_id, false)) {
              if (decoration == nullptr ||
                  decoration->opcode() != spv::Op::OpMemberDecorate ||
                  decoration->NumInOperands() < 3u ||
                  decoration->GetSingleWordInOperand(1) != member) {
                continue;
              }
              switch (static_cast<spv::Decoration>(
                  decoration->GetSingleWordInOperand(2))) {
                case spv::Decoration::Offset:
                  if (decoration->NumInOperands() >= 4u) {
                    has_offset = true;
                    offset = decoration->GetSingleWordInOperand(3);
                  }
                  break;
                case spv::Decoration::MatrixStride:
                  if (decoration->NumInOperands() >= 4u) {
                    has_member_matrix_stride = true;
                    member_matrix_stride =
                        decoration->GetSingleWordInOperand(3);
                  }
                  break;
                case spv::Decoration::RowMajor:
                  member_row_major = true;
                  break;
                default:
                  break;
              }
            }
            if (requires_explicit_layout) {
              if (!has_offset) {
                return 1u;
              }
              if (offset != 0u) {
                align = std::gcd(align, LargestPow2DivisorCapped(offset));
              }
            } else {
              const uint32_t member_natural = NaturalAlignment(
                  cur_type_inst->GetSingleWordInOperand(member));
              if (member_natural == 0u) {
                return 1u;
              }
              align = std::min(align, member_natural);
            }
            cur_type_id = cur_type_inst->GetSingleWordInOperand(member);
            break;
          }
          case spv::Op::OpTypeArray:
          case spv::Op::OpTypeRuntimeArray: {
            const uint32_t element_type_id =
                cur_type_inst->GetSingleWordInOperand(0);
            if (requires_explicit_layout) {
              const Instruction* stride_decoration =
                  FindDecorationInstruction(context(), cur_type_id,
                                            spv::Decoration::ArrayStride,
                                            false);
              if (stride_decoration == nullptr ||
                  stride_decoration->NumInOperands() < 3u) {
                return 1u;
              }
              const uint32_t stride = stride_decoration->GetSingleWordInOperand(2);
              if (stride == 0u) {
                return 1u;
              }
              if (index_is_constant) {
                if (constant_index == 0u) {
                  // The first element sits exactly at the block base.
                } else if (constant_index <=
                           UINT64_MAX / static_cast<uint64_t>(stride)) {
                  align = std::gcd(
                      align,
                      LargestPow2DivisorCapped(
                          constant_index * static_cast<uint64_t>(stride)));
                } else {
                  align =
                      std::gcd(align, LargestPow2DivisorCapped(stride));
                }
              } else {
                align = std::gcd(align, LargestPow2DivisorCapped(stride));
              }
            } else {
              const uint32_t element_natural = NaturalAlignment(element_type_id);
              if (element_natural == 0u) {
                return 1u;
              }
              if (!index_is_constant || constant_index != 0u) {
                align = std::gcd(align, element_natural);
              }
            }
            cur_type_id = element_type_id;
            break;
          }
          case spv::Op::OpTypeMatrix: {
            const uint32_t column_type_id =
                cur_type_inst->GetSingleWordInOperand(0);
            if (requires_explicit_layout) {
              if (member_row_major) {
                const uint32_t scalar_bytes =
                    LargestScalarByteSize(column_type_id);
                if (scalar_bytes == 0u) {
                  return 1u;
                }
                if (index_is_constant) {
                  if (constant_index != 0u) {
                    if (constant_index <=
                        UINT64_MAX / static_cast<uint64_t>(scalar_bytes)) {
                      align = std::gcd(
                          align, LargestPow2DivisorCapped(
                                     constant_index *
                                     static_cast<uint64_t>(scalar_bytes)));
                    } else {
                      align = std::gcd(align, scalar_bytes);
                    }
                  }
                } else {
                  align = std::gcd(align, scalar_bytes);
                }
              } else {
                if (!has_member_matrix_stride || member_matrix_stride == 0u) {
                  return 1u;
                }
                if (index_is_constant) {
                  if (constant_index != 0u) {
                    if (constant_index <=
                        UINT64_MAX / static_cast<uint64_t>(
                                        member_matrix_stride)) {
                      align = std::gcd(
                          align,
                          LargestPow2DivisorCapped(
                              constant_index *
                              static_cast<uint64_t>(member_matrix_stride)));
                    } else {
                      align = std::gcd(
                          align,
                          LargestPow2DivisorCapped(member_matrix_stride));
                    }
                  }
                } else {
                  align = std::gcd(
                      align, LargestPow2DivisorCapped(member_matrix_stride));
                }
              }
            } else {
              const uint32_t column_natural = NaturalAlignment(column_type_id);
              if (column_natural == 0u) {
                return 1u;
              }
              if (!index_is_constant || constant_index != 0u) {
                align = std::gcd(align, column_natural);
              }
            }
            has_member_matrix_stride = false;
            member_matrix_stride = 0u;
            member_row_major = false;
            cur_type_id = column_type_id;
            break;
          }
          case spv::Op::OpTypeVector: {
            const uint32_t scalar_type_id =
                cur_type_inst->GetSingleWordInOperand(0);
            const uint32_t scalar_bytes = LargestScalarByteSize(scalar_type_id);
            if (scalar_bytes == 0u) {
              return 1u;
            }
            if (index_is_constant) {
              if (constant_index != 0u) {
                if (constant_index <=
                    UINT64_MAX / static_cast<uint64_t>(scalar_bytes)) {
                  align = std::gcd(
                      align, LargestPow2DivisorCapped(
                                 constant_index *
                                 static_cast<uint64_t>(scalar_bytes)));
                } else {
                  align = std::gcd(align, scalar_bytes);
                }
              }
            } else {
              align = std::gcd(align, scalar_bytes);
            }
            cur_type_id = scalar_type_id;
            break;
          }
          default:
            return 1u;
        }
      }
      return align;
    }
    case spv::Op::OpBitcast: {
      const uint32_t source_align =
          KnownAlignment(def->GetSingleWordInOperand(0), depth + 1u);
      const uint32_t destination_natural =
          NaturalAlignment(ptr_type_inst->GetSingleWordInOperand(1));
      if (destination_natural == 0u) {
        return 1u;
      }
      return std::min(source_align, destination_natural);
    }
    case spv::Op::OpCopyObject:
      return KnownAlignment(def->GetSingleWordInOperand(0), depth + 1u);
    default:
      return 1u;
  }
}

Pass::Status InferAlignmentPass::Process() {
  if (get_module()->GetMemoryModel() == nullptr) {
    return Status::SuccessWithoutChange;
  }
  // Both the `Logical` and the `PhysicalStorageBuffer64` addressing models are
  // supported: the pass only rewrites the literal `Aligned` memory-access
  // operand of an existing `OpLoad`/`OpStore`, which is legal in either model.
  bool modified = false;
  for (auto& function : *get_module()) {
    for (auto& block : function) {
      for (auto& inst : block) {
        const spv::Op opcode = inst.opcode();
        if (opcode != spv::Op::OpLoad && opcode != spv::Op::OpStore) {
          continue;
        }
        const bool is_load = opcode == spv::Op::OpLoad;
        const uint32_t ptr_id = inst.GetSingleWordInOperand(
            is_load ? kOpLoadInOperandPointer : kOpStoreInOperandPointer);
        const uint32_t memory_operand_index =
            is_load ? kOpLoadInOperandMemoryOperands
                    : kOpStoreInOperandMemoryOperands;

        // Only pointers of a modelled storage class are considered.
        Instruction* ptr_def = get_def_use_mgr()->GetDef(ptr_id);
        if (ptr_def == nullptr) {
          continue;
        }
        const Instruction* ptr_type_inst =
            get_def_use_mgr()->GetDef(ptr_def->type_id());
        if (ptr_type_inst == nullptr ||
            ptr_type_inst->opcode() != spv::Op::OpTypePointer) {
          continue;
        }
        if (!IsSupportedStorageClass(static_cast<spv::StorageClass>(
                ptr_type_inst->GetSingleWordInOperand(0)))) {
          continue;
        }

        // The accessed type decides the smallest scalar the annotation has to
        // cover. A `bool`/opaque access has no alignment proof at all.
        uint32_t accessed_type_id = 0u;
        if (is_load) {
          accessed_type_id = inst.type_id();
        } else {
          const Instruction* object = get_def_use_mgr()->GetDef(
              inst.GetSingleWordInOperand(kOpStoreInOperandObject));
          if (object == nullptr) {
            continue;
          }
          accessed_type_id = object->type_id();
        }
        const uint32_t min_scalar = LargestScalarByteSize(accessed_type_id);
        if (min_scalar == 0u) {
          continue;
        }
        const uint32_t known =
            std::min(KnownAlignment(ptr_id), kMaxInferredAlignment);
        if (!IsPowerOfTwo(known) || known <= 1u || known < min_scalar) {
          continue;
        }

        if (inst.NumInOperands() <= memory_operand_index) {
          // No memory-access operand at all: append a fresh `Aligned` mask and
          // its literal.
          inst.AddOperand(Operand{
              SPV_OPERAND_TYPE_MEMORY_ACCESS,
              {static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)}});
          inst.AddOperand(Operand{SPV_OPERAND_TYPE_LITERAL_INTEGER, {known}});
          modified = true;
          continue;
        }

        const uint32_t current_mask =
            inst.GetSingleWordInOperand(memory_operand_index);
        // `Volatile`, `Nontemporal` and non-private accesses carry semantics
        // this pass must not disturb.
        constexpr uint32_t untouchable =
            static_cast<uint32_t>(spv::MemoryAccessMask::Volatile) |
            static_cast<uint32_t>(spv::MemoryAccessMask::Nontemporal) |
            static_cast<uint32_t>(
                spv::MemoryAccessMask::NonPrivatePointerKHR);
        if ((current_mask & untouchable) != 0u) {
          continue;
        }
        if ((current_mask & static_cast<uint32_t>(
                                spv::MemoryAccessMask::Aligned)) != 0u) {
          // Never downgrade an existing (possibly hand-written) literal.
          if (inst.NumInOperands() <= memory_operand_index + 1u) {
            continue;
          }
          const uint32_t current_alignment =
              inst.GetSingleWordInOperand(memory_operand_index + 1u);
          if (known > current_alignment) {
            inst.SetInOperand(memory_operand_index + 1u, {known});
            modified = true;
          }
          continue;
        }

        // Add the `Aligned` bit and insert its literal immediately after the
        // mask word: in the SPIR-V binary the alignment literal always directly
        // follows the mask, even before `MakePointerAvailable`/
        // `MakePointerVisible` scope ids.
        inst.SetInOperand(
            memory_operand_index,
            {current_mask |
             static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)});
        Instruction::OperandList new_operands;
        new_operands.reserve(inst.NumInOperands() + 1u);
        for (uint32_t i = 0u; i < inst.NumInOperands(); ++i) {
          new_operands.push_back(inst.GetInOperand(i));
          if (i == memory_operand_index) {
            new_operands.push_back(
                Operand{SPV_OPERAND_TYPE_LITERAL_INTEGER, {known}});
          }
        }
        inst.SetInOperands(std::move(new_operands));
        modified = true;
      }
    }
  }
  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
