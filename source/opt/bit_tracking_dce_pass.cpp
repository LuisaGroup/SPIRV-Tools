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

#include "source/opt/bit_tracking_dce_pass.h"

#include <list>
#include <utility>

#include "source/opt/fp_decoration_util.h"

namespace spvtools {
namespace opt {
namespace {

constexpr uint64_t kAllBits = ~uint64_t{0};

// Returns the mask with the low |width| bits set. Never shifts by 64 or more.
uint64_t WidthMask(uint32_t width) {
  if (width == 0) {
    return 0;
  }
  if (width >= 64) {
    return kAllBits;
  }
  return (uint64_t{1} << width) - 1ull;
}

// Returns the highest bit position set in |mask| (0 for an empty mask).
uint32_t HighestSetBit(uint64_t mask) {
  uint32_t highest = 0;
  while (mask != 0) {
    mask >>= 1;
    ++highest;
  }
  return highest == 0 ? 0 : highest - 1;
}

// Returns the mask of the bits from 0 up to and including |highest|.
uint64_t LowBitsThrough(uint32_t highest) {
  if (highest >= 63) {
    return kAllBits;
  }
  return (uint64_t{1} << (highest + 1)) - 1ull;
}

}  // namespace

Pass::Status BitTrackingDCEPass::Process() {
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

bool BitTrackingDCEPass::ProcessFunction(Function* function) {
  bool has_tracked = false;
  for (BasicBlock& bb : *function) {
    for (Instruction& inst : bb) {
      if (IsPureTrackedIntOp(&inst)) {
        has_tracked = true;
        break;
      }
    }
    if (has_tracked) {
      break;
    }
  }
  if (!has_tracked) {
    return false;
  }

  BitMaskMap known_zero;
  ComputeKnownZeroBits(function, &known_zero);

  BitMaskMap demanded_bits;
  std::vector<Instruction*> worklist;
  SeedDemandedBits(function, &demanded_bits, &worklist);
  PropagateDemandedBits(known_zero, &demanded_bits, &worklist);

  return RewriteInstructions(function, demanded_bits, known_zero);
}

uint32_t BitTrackingDCEPass::GetTrackedIntWidth(uint32_t type_id) {
  if (type_id == 0) {
    return 0;
  }
  const analysis::Type* type = context()->get_type_mgr()->GetType(type_id);
  if (type == nullptr) {
    return 0;
  }
  const analysis::Integer* int_type = type->AsInteger();
  if (int_type == nullptr) {
    // A vector of integers is tracked as a whole; a CooperativeVectorNV, a
    // bool, a float, a pointer, or a struct/array/matrix is not.
    const analysis::Vector* vec_type = type->AsVector();
    if (vec_type == nullptr) {
      return 0;
    }
    int_type = vec_type->element_type()->AsInteger();
    if (int_type == nullptr) {
      return 0;
    }
  }
  switch (int_type->width()) {
    case 8:
    case 16:
    case 32:
    case 64:
      return int_type->width();
    default:
      return 0;
  }
}

bool BitTrackingDCEPass::IsPureTrackedIntOp(Instruction* inst) {
  if (inst == nullptr || inst->result_id() == 0 || inst->type_id() == 0) {
    return false;
  }
  // Only instructions that live in a basic block are rewritten. This rejects
  // module-level constants and undefs as well as OpFunctionParameter.
  if (context()->get_instr_block(inst) == nullptr) {
    return false;
  }
  if (GetTrackedIntWidth(inst->type_id()) == 0) {
    return false;
  }
  switch (inst->opcode()) {
    case spv::Op::OpBitwiseAnd:
    case spv::Op::OpBitwiseOr:
    case spv::Op::OpBitwiseXor:
    case spv::Op::OpNot:
    case spv::Op::OpShiftLeftLogical:
    case spv::Op::OpShiftRightLogical:
    case spv::Op::OpShiftRightArithmetic:
    case spv::Op::OpUConvert:
    case spv::Op::OpSConvert:
    case spv::Op::OpBitFieldUExtract:
    case spv::Op::OpBitFieldSExtract:
    case spv::Op::OpBitFieldInsert:
    case spv::Op::OpIAdd:
    case spv::Op::OpISub:
    case spv::Op::OpIMul:
    case spv::Op::OpSNegate:
    case spv::Op::OpSelect:
    case spv::Op::OpPhi:
    case spv::Op::OpCopyObject:
      return true;
    default:
      return false;
  }
}

bool BitTrackingDCEPass::TryGetUniformIntConstant(uint32_t id, uint64_t* out_u64,
                                                  int64_t* out_s64) {
  if (id == 0) {
    return false;
  }
  analysis::ConstantManager* const_mgr = context()->get_constant_mgr();
  const analysis::Constant* constant = const_mgr->FindDeclaredConstant(id);
  if (constant == nullptr || constant->type() == nullptr) {
    return false;
  }
  const analysis::Type* type = constant->type();
  if (type->AsInteger() != nullptr) {
    if (constant->AsNullConstant() == nullptr &&
        constant->AsIntConstant() == nullptr) {
      return false;
    }
    if (out_u64 != nullptr) {
      *out_u64 = constant->GetZeroExtendedValue();
    }
    if (out_s64 != nullptr) {
      *out_s64 = constant->GetSignExtendedValue();
    }
    return true;
  }
  const analysis::Vector* vec_type = type->AsVector();
  if (vec_type == nullptr || vec_type->element_type()->AsInteger() == nullptr) {
    return false;
  }
  if (constant->AsNullConstant() != nullptr) {
    // OpConstantNull fills every component with zero.
    if (out_u64 != nullptr) {
      *out_u64 = 0;
    }
    if (out_s64 != nullptr) {
      *out_s64 = 0;
    }
    return true;
  }
  const analysis::VectorConstant* vec_constant =
      constant->AsVectorConstant();
  if (vec_constant == nullptr) {
    return false;
  }
  const auto& components = vec_constant->GetComponents();
  if (components.empty()) {
    return false;
  }
  uint64_t uniform_u64 = 0;
  int64_t uniform_s64 = 0;
  for (size_t i = 0; i < components.size(); ++i) {
    const analysis::Constant* component = components[i];
    if (component == nullptr || component->AsIntConstant() == nullptr) {
      return false;
    }
    uint64_t component_u64 = component->GetZeroExtendedValue();
    if (i == 0) {
      uniform_u64 = component_u64;
      uniform_s64 = component->GetSignExtendedValue();
    } else if (component_u64 != uniform_u64) {
      // Not a splat vector: the value is not uniform, so no bit-level fact may
      // be derived from it.
      return false;
    }
  }
  if (out_u64 != nullptr) {
    *out_u64 = uniform_u64;
  }
  if (out_s64 != nullptr) {
    *out_s64 = uniform_s64;
  }
  return true;
}

bool BitTrackingDCEPass::TryGetBoundedIntConstant(uint32_t id, uint64_t limit,
                                                  uint64_t* value) {
  if (value == nullptr) {
    return false;
  }
  uint64_t constant_value = 0;
  int64_t signed_value = 0;
  if (!TryGetUniformIntConstant(id, &constant_value, &signed_value)) {
    return false;
  }
  // Explicitly reject negative signed constants regardless of `limit`.
  const analysis::Constant* constant =
      context()->get_constant_mgr()->FindDeclaredConstant(id);
  if (constant != nullptr && constant->type() != nullptr) {
    const analysis::Integer* int_type = constant->type()->AsInteger();
    if (int_type == nullptr && constant->type()->AsVector() != nullptr) {
      int_type = constant->type()->AsVector()->element_type()->AsInteger();
    }
    if (int_type != nullptr && int_type->IsSigned() && signed_value < 0) {
      return false;
    }
  }
  if (constant_value > limit) {
    return false;
  }
  *value = constant_value;
  return true;
}

bool BitTrackingDCEPass::TryGetShiftAmount(uint32_t id, uint32_t width,
                                           uint64_t* amount) {
  if (width == 0) {
    return false;
  }
  return TryGetBoundedIntConstant(id, static_cast<uint64_t>(width) - 1ull,
                                  amount);
}

uint64_t BitTrackingDCEPass::KnownZeroBitsOf(const BitMaskMap& known_zero,
                                             uint32_t id) {
  auto it = known_zero.find(id);
  if (it != known_zero.end()) {
    return it->second;
  }
  // A uniform integer constant is not part of the forward dataflow (it has no
  // block), but its zero bits are statically known: `~C & WidthMask(W)`. Every
  // `OpBitwiseAnd`/`Or`/`Xor` transfer below relies on this, which is what makes
  // `D & ~kz(const C)` collapse to `D & C`.
  uint64_t constant_value = 0;
  if (!TryGetUniformIntConstant(id, &constant_value, nullptr)) {
    return 0;
  }
  Instruction* def = context()->get_def_use_mgr()->GetDef(id);
  if (def == nullptr) {
    return 0;
  }
  const uint32_t width = GetTrackedIntWidth(def->type_id());
  if (width == 0) {
    return 0;
  }
  return ~constant_value & WidthMask(width);
}

void BitTrackingDCEPass::ComputeKnownZeroBits(Function* function,
                                              BitMaskMap* known_zero) {
  known_zero->clear();
  std::list<BasicBlock*> order;
  cfg()->ComputeStructuredOrder(function, &*function->begin(), &order);
  for (BasicBlock* block : order) {
    for (Instruction& instruction : *block) {
      Instruction* inst = &instruction;
      const uint32_t result_id = inst->result_id();
      if (result_id == 0) {
        continue;
      }
      const uint32_t width = GetTrackedIntWidth(inst->type_id());
      if (width == 0) {
        continue;
      }
      const uint64_t width_mask = WidthMask(width);
      uint64_t known_zero_bits = 0ull;

      // Bits that are provably zero no matter what the operands hold.
      uint64_t constant_value = 0;
      if (TryGetUniformIntConstant(result_id, &constant_value, nullptr)) {
        (*known_zero)[result_id] = ~constant_value & width_mask;
        continue;
      }

      switch (inst->opcode()) {
        case spv::Op::OpBitwiseAnd: {
          if (inst->NumInOperands() != 2) {
            break;
          }
          uint64_t left = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          uint64_t right = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(1));
          known_zero_bits = left | right;
          break;
        }
        case spv::Op::OpBitwiseOr:
        case spv::Op::OpBitwiseXor: {
          if (inst->NumInOperands() != 2) {
            break;
          }
          uint64_t left = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          uint64_t right = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(1));
          known_zero_bits = left & right;
          break;
        }
        case spv::Op::OpShiftLeftLogical: {
          if (inst->NumInOperands() != 2) {
            break;
          }
          uint64_t amount = 0;
          if (!TryGetShiftAmount(inst->GetSingleWordInOperand(1), width,
                                 &amount)) {
            break;
          }
          uint64_t operand = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          known_zero_bits =
              ((operand << amount) | WidthMask(static_cast<uint32_t>(amount))) &
              width_mask;
          break;
        }
        case spv::Op::OpShiftRightLogical: {
          if (inst->NumInOperands() != 2) {
            break;
          }
          uint64_t amount = 0;
          if (!TryGetShiftAmount(inst->GetSingleWordInOperand(1), width,
                                 &amount)) {
            break;
          }
          uint64_t operand = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          known_zero_bits =
              (operand >> amount) |
              (width_mask &
               ~WidthMask(width - static_cast<uint32_t>(amount)));
          break;
        }
        case spv::Op::OpUConvert: {
          if (inst->NumInOperands() != 1) {
            break;
          }
          Instruction* operand =
              context()->get_def_use_mgr()->GetDef(
                  inst->GetSingleWordInOperand(0));
          if (operand == nullptr) {
            break;
          }
          const uint32_t operand_width =
              GetTrackedIntWidth(operand->type_id());
          if (operand_width == 0) {
            break;
          }
          uint64_t operand_known_zero =
              KnownZeroBitsOf(*known_zero, operand->result_id());
          if (width > operand_width) {
            known_zero_bits =
                operand_known_zero |
                (width_mask & ~WidthMask(operand_width));
          } else {
            known_zero_bits = operand_known_zero & width_mask;
          }
          break;
        }
        case spv::Op::OpBitFieldUExtract: {
          if (inst->NumInOperands() != 3) {
            break;
          }
          uint64_t offset = 0;
          uint64_t count = 0;
          if (!TryGetBoundedIntConstant(inst->GetSingleWordInOperand(1), width,
                                        &offset) ||
              !TryGetBoundedIntConstant(inst->GetSingleWordInOperand(2), width,
                                        &count) ||
              offset + count > width || offset >= 64) {
            break;
          }
          uint64_t base = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          const uint64_t count_mask = WidthMask(static_cast<uint32_t>(count));
          known_zero_bits =
              (((base >> offset) & count_mask) |
               (width_mask & ~count_mask)) &
              width_mask;
          break;
        }
        case spv::Op::OpSelect: {
          if (inst->NumInOperands() != 3) {
            break;
          }
          uint64_t if_true = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(1));
          uint64_t if_false = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(2));
          known_zero_bits = if_true & if_false;
          break;
        }
        case spv::Op::OpCopyObject: {
          if (inst->NumInOperands() != 1) {
            break;
          }
          known_zero_bits = KnownZeroBitsOf(
              *known_zero, inst->GetSingleWordInOperand(0));
          break;
        }
        default:
          // OpPhi and every other instruction: nothing is known. A loop-carried
          // value is deliberately included here because the structured order
          // visits the header before the back-edge definition, so claiming
          // anything about it would be unsound.
          break;
      }
      (*known_zero)[result_id] = known_zero_bits & width_mask;
    }
  }
}

void BitTrackingDCEPass::SeedDemandedBits(
    Function* function, BitMaskMap* demanded_bits,
    std::vector<Instruction*>* worklist) {
  function->ForEachInst([this, demanded_bits, worklist](Instruction* inst) {
    if (inst->IsCommonDebugInstr()) {
      return;
    }
    if (IsPureTrackedIntOp(inst)) {
      // Tracked consumers are handled by the backward propagation below, which
      // knows exactly which bits of an operand they can observe.
      return;
    }
    // Every other user (store, call, bool comparison, branch condition, ...)
    // observes all bits of its operands.
    inst->ForEachInId([this, demanded_bits, worklist](const uint32_t* id) {
      AddDemand(*id, kAllBits, demanded_bits, worklist);
    });
  });
}

void BitTrackingDCEPass::AddDemand(uint32_t id, uint64_t mask,
                                   BitMaskMap* demanded_bits,
                                   std::vector<Instruction*>* worklist) {
  if (id == 0 || mask == 0) {
    return;
  }
  Instruction* def = context()->get_def_use_mgr()->GetDef(id);
  if (!IsPureTrackedIntOp(def)) {
    return;
  }
  const uint32_t width = GetTrackedIntWidth(def->type_id());
  if (width == 0) {
    return;
  }
  mask &= WidthMask(width);
  if (mask == 0) {
    return;
  }
  uint64_t& current = (*demanded_bits)[id];
  const uint64_t next = current | mask;
  if (next != current) {
    current = next;
    worklist->push_back(def);
  }
}

void BitTrackingDCEPass::PropagateDemandedBits(
    const BitMaskMap& known_zero, BitMaskMap* demanded_bits,
    std::vector<Instruction*>* worklist) {
  for (size_t i = 0; i < worklist->size(); ++i) {
    Instruction* inst = (*worklist)[i];
    const uint32_t result_id = inst->result_id();
    auto demanded_it = demanded_bits->find(result_id);
    if (demanded_it == demanded_bits->end()) {
      continue;
    }
    const uint64_t demanded = demanded_it->second;
    if (demanded == 0) {
      continue;
    }
    const uint32_t width = GetTrackedIntWidth(inst->type_id());
    if (width == 0) {
      continue;
    }
    const uint64_t width_mask = WidthMask(width);
    if ((demanded & ~KnownZeroBitsOf(known_zero, result_id)) == 0) {
      // Every demanded bit is already known to be zero, so no operand has to
      // produce anything: the rewrite step replaces this instruction with 0.
      continue;
    }

    switch (inst->opcode()) {
      case spv::Op::OpBitwiseAnd: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t left_id = inst->GetSingleWordInOperand(0);
        const uint32_t right_id = inst->GetSingleWordInOperand(1);
        // A bit that one side drives to zero comes from the other side only.
        AddDemand(left_id, demanded & ~KnownZeroBitsOf(known_zero, right_id),
                  demanded_bits, worklist);
        AddDemand(right_id, demanded & ~KnownZeroBitsOf(known_zero, left_id),
                  demanded_bits, worklist);
        break;
      }
      case spv::Op::OpBitwiseOr: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t left_id = inst->GetSingleWordInOperand(0);
        const uint32_t right_id = inst->GetSingleWordInOperand(1);
        uint64_t demand_left = demanded & ~KnownZeroBitsOf(known_zero, left_id);
        uint64_t demand_right =
            demanded & ~KnownZeroBitsOf(known_zero, right_id);
        uint64_t constant = 0;
        // A bit a constant operand drives to one never depends on the other
        // side.
        if (TryGetUniformIntConstant(right_id, &constant, nullptr)) {
          demand_left &= ~constant;
        }
        if (TryGetUniformIntConstant(left_id, &constant, nullptr)) {
          demand_right &= ~constant;
        }
        AddDemand(left_id, demand_left, demanded_bits, worklist);
        AddDemand(right_id, demand_right, demanded_bits, worklist);
        break;
      }
      case spv::Op::OpBitwiseXor: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t left_id = inst->GetSingleWordInOperand(0);
        const uint32_t right_id = inst->GetSingleWordInOperand(1);
        AddDemand(left_id, demanded & ~KnownZeroBitsOf(known_zero, left_id),
                  demanded_bits, worklist);
        AddDemand(right_id, demanded & ~KnownZeroBitsOf(known_zero, right_id),
                  demanded_bits, worklist);
        break;
      }
      case spv::Op::OpNot: {
        if (inst->NumInOperands() != 1) {
          break;
        }
        AddDemand(inst->GetSingleWordInOperand(0), demanded, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpShiftLeftLogical: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t value_id = inst->GetSingleWordInOperand(0);
        const uint32_t amount_id = inst->GetSingleWordInOperand(1);
        uint64_t amount = 0;
        if (!TryGetShiftAmount(amount_id, width, &amount)) {
          AddDemand(value_id, width_mask, demanded_bits, worklist);
          AddDemand(amount_id, kAllBits, demanded_bits, worklist);
          break;
        }
        AddDemand(value_id, demanded >> amount, demanded_bits, worklist);
        break;
      }
      case spv::Op::OpShiftRightLogical: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t value_id = inst->GetSingleWordInOperand(0);
        const uint32_t amount_id = inst->GetSingleWordInOperand(1);
        uint64_t amount = 0;
        if (!TryGetShiftAmount(amount_id, width, &amount)) {
          AddDemand(value_id, width_mask, demanded_bits, worklist);
          AddDemand(amount_id, kAllBits, demanded_bits, worklist);
          break;
        }
        AddDemand(value_id, (demanded << amount) & width_mask, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpShiftRightArithmetic: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t value_id = inst->GetSingleWordInOperand(0);
        const uint32_t amount_id = inst->GetSingleWordInOperand(1);
        uint64_t amount = 0;
        if (!TryGetShiftAmount(amount_id, width, &amount)) {
          AddDemand(value_id, width_mask, demanded_bits, worklist);
          AddDemand(amount_id, kAllBits, demanded_bits, worklist);
          break;
        }
        uint64_t value_demand = (demanded << amount) & width_mask;
        const uint64_t sign_fill =
            amount == 0
                ? 0ull
                : (width_mask & ~WidthMask(width - static_cast<uint32_t>(amount)));
        if ((demanded & sign_fill) != 0) {
          // A demanded replicated sign bit needs the source sign bit.
          value_demand |= (uint64_t{1} << (width - 1));
        }
        AddDemand(value_id, value_demand, demanded_bits, worklist);
        break;
      }
      case spv::Op::OpUConvert: {
        if (inst->NumInOperands() != 1) {
          break;
        }
        const uint32_t value_id = inst->GetSingleWordInOperand(0);
        Instruction* value_def =
            context()->get_def_use_mgr()->GetDef(value_id);
        if (value_def == nullptr) {
          break;
        }
        const uint32_t value_width = GetTrackedIntWidth(value_def->type_id());
        if (value_width == 0) {
          break;
        }
        AddDemand(value_id, demanded & WidthMask(value_width) & width_mask,
                  demanded_bits, worklist);
        break;
      }
      case spv::Op::OpSConvert: {
        if (inst->NumInOperands() != 1) {
          break;
        }
        const uint32_t value_id = inst->GetSingleWordInOperand(0);
        Instruction* value_def =
            context()->get_def_use_mgr()->GetDef(value_id);
        if (value_def == nullptr) {
          break;
        }
        const uint32_t value_width = GetTrackedIntWidth(value_def->type_id());
        if (value_width == 0) {
          break;
        }
        if (width <= value_width) {
          AddDemand(value_id, demanded & width_mask, demanded_bits, worklist);
          break;
        }
        uint64_t value_demand = demanded & WidthMask(value_width);
        if ((demanded & (width_mask & ~WidthMask(value_width))) != 0) {
          // A demanded sign-extended bit needs the narrower sign bit.
          value_demand |= (uint64_t{1} << (value_width - 1));
        }
        AddDemand(value_id, value_demand, demanded_bits, worklist);
        break;
      }
      case spv::Op::OpBitFieldUExtract: {
        if (inst->NumInOperands() != 3) {
          break;
        }
        const uint32_t base_id = inst->GetSingleWordInOperand(0);
        const uint32_t offset_id = inst->GetSingleWordInOperand(1);
        const uint32_t count_id = inst->GetSingleWordInOperand(2);
        uint64_t offset = 0;
        uint64_t count = 0;
        if (!TryGetBoundedIntConstant(offset_id, width, &offset) ||
            !TryGetBoundedIntConstant(count_id, width, &count) ||
            offset + count > width || offset >= 64) {
          AddDemand(base_id, width_mask, demanded_bits, worklist);
          AddDemand(offset_id, kAllBits, demanded_bits, worklist);
          AddDemand(count_id, kAllBits, demanded_bits, worklist);
          break;
        }
        AddDemand(base_id,
                  ((demanded & WidthMask(static_cast<uint32_t>(count)))
                   << offset) &
                      width_mask,
                  demanded_bits, worklist);
        break;
      }
      case spv::Op::OpBitFieldSExtract: {
        if (inst->NumInOperands() != 3) {
          break;
        }
        const uint32_t base_id = inst->GetSingleWordInOperand(0);
        const uint32_t offset_id = inst->GetSingleWordInOperand(1);
        const uint32_t count_id = inst->GetSingleWordInOperand(2);
        uint64_t offset = 0;
        uint64_t count = 0;
        if (!TryGetBoundedIntConstant(offset_id, width, &offset) ||
            !TryGetBoundedIntConstant(count_id, width, &count) || count == 0 ||
            offset + count > width || offset >= 64) {
          AddDemand(base_id, width_mask, demanded_bits, worklist);
          AddDemand(offset_id, kAllBits, demanded_bits, worklist);
          AddDemand(count_id, kAllBits, demanded_bits, worklist);
          break;
        }
        const uint64_t count_mask = WidthMask(static_cast<uint32_t>(count));
        uint64_t base_demand = ((demanded & count_mask) << offset) & width_mask;
        if ((demanded & (width_mask & ~count_mask)) != 0) {
          // A demanded sign-extended bit needs the sign bit of the field.
          base_demand |= (uint64_t{1} << (offset + count - 1));
        }
        AddDemand(base_id, base_demand, demanded_bits, worklist);
        break;
      }
      case spv::Op::OpBitFieldInsert: {
        if (inst->NumInOperands() != 4) {
          break;
        }
        const uint32_t base_id = inst->GetSingleWordInOperand(0);
        const uint32_t insert_id = inst->GetSingleWordInOperand(1);
        const uint32_t offset_id = inst->GetSingleWordInOperand(2);
        const uint32_t count_id = inst->GetSingleWordInOperand(3);
        uint64_t offset = 0;
        uint64_t count = 0;
        if (!TryGetBoundedIntConstant(offset_id, width, &offset) ||
            !TryGetBoundedIntConstant(count_id, width, &count) ||
            offset + count > width || offset >= 64) {
          AddDemand(base_id, width_mask, demanded_bits, worklist);
          AddDemand(insert_id, width_mask, demanded_bits, worklist);
          AddDemand(offset_id, kAllBits, demanded_bits, worklist);
          AddDemand(count_id, kAllBits, demanded_bits, worklist);
          break;
        }
        const uint64_t field =
            (WidthMask(static_cast<uint32_t>(count)) << offset) & width_mask;
        AddDemand(base_id, demanded & ~field, demanded_bits, worklist);
        AddDemand(insert_id, (demanded & field) >> offset, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpIAdd:
      case spv::Op::OpISub:
      case spv::Op::OpIMul: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        // Only the bits up to the highest demanded bit can influence the
        // result: every carry chain above it has nothing to contribute.
        const uint64_t value_demand =
            LowBitsThrough(HighestSetBit(demanded)) & width_mask;
        AddDemand(inst->GetSingleWordInOperand(0), value_demand, demanded_bits,
                  worklist);
        AddDemand(inst->GetSingleWordInOperand(1), value_demand, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpSNegate: {
        if (inst->NumInOperands() != 1) {
          break;
        }
        const uint64_t value_demand =
            LowBitsThrough(HighestSetBit(demanded)) & width_mask;
        AddDemand(inst->GetSingleWordInOperand(0), value_demand, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpSelect: {
        if (inst->NumInOperands() != 3) {
          break;
        }
        AddDemand(inst->GetSingleWordInOperand(1), demanded, demanded_bits,
                  worklist);
        AddDemand(inst->GetSingleWordInOperand(2), demanded, demanded_bits,
                  worklist);
        break;
      }
      case spv::Op::OpPhi: {
        // In-operands alternate between a value and its incoming block label.
        for (uint32_t i = 0; i + 1 < inst->NumInOperands(); i += 2) {
          AddDemand(inst->GetSingleWordInOperand(i), demanded, demanded_bits,
                    worklist);
        }
        break;
      }
      case spv::Op::OpCopyObject: {
        if (inst->NumInOperands() != 1) {
          break;
        }
        AddDemand(inst->GetSingleWordInOperand(0), demanded, demanded_bits,
                  worklist);
        break;
      }
      default:
        break;
    }
  }
}

uint32_t BitTrackingDCEPass::GetZeroConstantId(uint32_t type_id,
                                               uint32_t width) {
  if (type_id == 0 || width == 0) {
    return 0;
  }
  analysis::ConstantManager* const_mgr = context()->get_constant_mgr();
  const analysis::Type* type = context()->get_type_mgr()->GetType(type_id);
  if (type == nullptr) {
    return 0;
  }
  if (type->AsVector() != nullptr) {
    return const_mgr->GetNullConstId(type);
  }
  const analysis::Integer* int_type = type->AsInteger();
  if (int_type == nullptr) {
    return 0;
  }
  const analysis::Constant* zero =
      const_mgr->GetConstant(int_type, std::vector<uint32_t>(width == 64 ? 2u : 1u, 0u));
  if (zero == nullptr) {
    return 0;
  }
  Instruction* zero_inst = const_mgr->GetDefiningInstruction(zero, type_id);
  return zero_inst != nullptr ? zero_inst->result_id() : 0;
}

bool BitTrackingDCEPass::RewriteInstructions(
    Function* function, const BitMaskMap& demanded_bits,
    const BitMaskMap& known_zero) {
  bool modified = false;
  analysis::DefUseManager* def_use_mgr = context()->get_def_use_mgr();
  std::vector<Instruction*> to_kill;

  function->ForEachInst([this, def_use_mgr, &demanded_bits, &known_zero,
                         &to_kill, &modified](Instruction* inst) {
    if (!IsPureTrackedIntOp(inst)) {
      return;
    }
    const uint32_t result_id = inst->result_id();
    const uint32_t width = GetTrackedIntWidth(inst->type_id());
    if (width == 0) {
      return;
    }
    const uint64_t width_mask = WidthMask(width);
    auto demanded_it = demanded_bits.find(result_id);
    const uint64_t demanded =
        demanded_it == demanded_bits.end() ? 0ull : demanded_it->second;
    const uint64_t known_zero_bits = KnownZeroBitsOf(known_zero, result_id);

    if (demanded == 0 || (demanded & ~known_zero_bits) == 0) {
      // Nothing that can be observed depends on a non-zero bit of this value.
      const uint32_t zero_id = GetZeroConstantId(inst->type_id(), width);
      if (zero_id == 0) {
        return;
      }
      // Drop the names and decorations of the dying instruction *before* its
      // uses are redirected: otherwise `ReplaceAllUsesWith` would retarget the
      // OpName/OpDecorate of this value onto the constant.
      context()->KillNamesAndDecorates(inst);
      if (result_id != zero_id) {
        context()->ReplaceAllUsesWith(result_id, zero_id);
      }
      if (def_use_mgr->NumUsers(inst) == 0) {
        to_kill.push_back(inst);
        modified = true;
      }
      return;
    }

    switch (inst->opcode()) {
      case spv::Op::OpBitwiseOr:
      case spv::Op::OpBitwiseXor: {
        if (inst->NumInOperands() != 2) {
          break;
        }
        const uint32_t left_id = inst->GetSingleWordInOperand(0);
        const uint32_t right_id = inst->GetSingleWordInOperand(1);
        Instruction* left_def = def_use_mgr->GetDef(left_id);
        Instruction* right_def = def_use_mgr->GetDef(right_id);
        uint64_t constant = 0;
        // For `OpBitwiseOr`, a constant that forces every demanded bit to 1
        // makes the other operand irrelevant even when it is not a tracked op.
        const bool left_covers_or =
            inst->opcode() == spv::Op::OpBitwiseOr &&
            TryGetUniformIntConstant(left_id, &constant, nullptr) &&
            (demanded & ~constant) == 0;
        const bool right_covers_or =
            inst->opcode() == spv::Op::OpBitwiseOr &&
            TryGetUniformIntConstant(right_id, &constant, nullptr) &&
            (demanded & ~constant) == 0;
        // All demanded bits of one side come from the other side alone, so the
        // whole operation is the other operand.
        if (((demanded & ~KnownZeroBitsOf(known_zero, right_id)) == 0 ||
             left_covers_or) &&
            left_def != nullptr && left_def->type_id() == inst->type_id()) {
          ReconcileHoistedDecorations(context(), left_def, inst);
          context()->KillNamesAndDecorates(inst);
          context()->ReplaceAllUsesWith(result_id, left_id);
          to_kill.push_back(inst);
          modified = true;
          break;
        }
        if (((demanded & ~KnownZeroBitsOf(known_zero, left_id)) == 0 ||
             right_covers_or) &&
            right_def != nullptr && right_def->type_id() == inst->type_id()) {
          ReconcileHoistedDecorations(context(), right_def, inst);
          context()->KillNamesAndDecorates(inst);
          context()->ReplaceAllUsesWith(result_id, right_id);
          to_kill.push_back(inst);
          modified = true;
          break;
        }
        break;
      }
      case spv::Op::OpBitFieldInsert: {
        if (inst->NumInOperands() != 4) {
          break;
        }
        const uint32_t base_id = inst->GetSingleWordInOperand(0);
        uint64_t offset = 0;
        uint64_t count = 0;
        if (!TryGetBoundedIntConstant(inst->GetSingleWordInOperand(2), width,
                                      &offset) ||
            !TryGetBoundedIntConstant(inst->GetSingleWordInOperand(3), width,
                                      &count) ||
            offset + count > width || offset >= 64) {
          break;
        }
        const uint64_t field =
            (WidthMask(static_cast<uint32_t>(count)) << offset) & width_mask;
        Instruction* base_def = def_use_mgr->GetDef(base_id);
        // No demanded bit lies inside the inserted field, so the whole result is
        // the base value.
        if ((demanded & field) == 0 && base_def != nullptr &&
            base_def->type_id() == inst->type_id()) {
          ReconcileHoistedDecorations(context(), base_def, inst);
          context()->KillNamesAndDecorates(inst);
          context()->ReplaceAllUsesWith(result_id, base_id);
          to_kill.push_back(inst);
          modified = true;
        }
        break;
      }
      default:
        break;
    }
  });

  // Kill in reverse so a definition is only removed after every instruction it
  // feeds has already been processed.
  for (size_t i = to_kill.size(); i > 0; --i) {
    Instruction* dead = to_kill[i - 1];
    if (def_use_mgr->NumUsers(dead) != 0) {
      continue;
    }
    context()->KillInst(dead);
  }
  return modified;
}

}  // namespace opt
}  // namespace spvtools
