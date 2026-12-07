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

#include "source/opt/gvn_hoist_pass.h"

#include <algorithm>
#include <map>
#include <vector>

#include "source/latest_version_glsl_std_450_header.h"
#include "source/opt/constants.h"
#include "source/opt/decoration_manager.h"
#include "source/opt/dominator_analysis.h"
#include "source/opt/fp_decoration_util.h"
#include "source/opt/ir_context.h"

namespace spvtools {
namespace opt {
namespace {

// Returns true when |op| is a binary operator whose operands may be swapped
// without changing the value number of the expression.
bool IsCommutativeOp(spv::Op op) {
  switch (op) {
    case spv::Op::OpIAdd:
    case spv::Op::OpIMul:
    case spv::Op::OpFAdd:
    case spv::Op::OpFMul:
    case spv::Op::OpBitwiseAnd:
    case spv::Op::OpBitwiseOr:
    case spv::Op::OpBitwiseXor:
    case spv::Op::OpLogicalAnd:
    case spv::Op::OpLogicalOr:
    case spv::Op::OpIEqual:
    case spv::Op::OpINotEqual:
    case spv::Op::OpFOrdEqual:
    case spv::Op::OpFUnordEqual:
    case spv::Op::OpFOrdNotEqual:
    case spv::Op::OpFUnordNotEqual:
      return true;
    default:
      return false;
  }
}

// Returns true when the GLSL.std.450 instruction number |opcode| is a pure,
// non-trapping function of its arguments.
bool IsPureGlslStd450(uint32_t opcode) {
  switch (static_cast<GLSLstd450>(opcode)) {
    case GLSLstd450FAbs:
    case GLSLstd450SAbs:
    case GLSLstd450FSign:
    case GLSLstd450SSign:
    case GLSLstd450Floor:
    case GLSLstd450Ceil:
    case GLSLstd450Trunc:
    case GLSLstd450Fract:
    case GLSLstd450Sqrt:
    case GLSLstd450InverseSqrt:
    case GLSLstd450FMin:
    case GLSLstd450FMax:
    case GLSLstd450FClamp:
    case GLSLstd450SMin:
    case GLSLstd450SMax:
    case GLSLstd450SClamp:
    case GLSLstd450UMin:
    case GLSLstd450UMax:
    case GLSLstd450UClamp:
    case GLSLstd450FMix:
    case GLSLstd450Sin:
    case GLSLstd450Cos:
    case GLSLstd450Exp:
    case GLSLstd450Exp2:
    case GLSLstd450Log:
    case GLSLstd450Log2:
    case GLSLstd450Pow:
    case GLSLstd450Fma:
      return true;
    default:
      return false;
  }
}

// Returns true when every scalar component of the float constant |cst| is
// non-zero (neither +0.0 nor -0.0).
bool IsNonZeroFloatConstant(const analysis::Constant* cst) {
  if (cst == nullptr) return false;
  if (const analysis::VectorConstant* vec = cst->AsVectorConstant()) {
    for (const analysis::Constant* component : vec->GetComponents()) {
      if (!IsNonZeroFloatConstant(component)) return false;
    }
    return !vec->GetComponents().empty();
  }
  const analysis::FloatConstant* float_cst = cst->AsFloatConstant();
  if (float_cst == nullptr) return false;
  const std::vector<uint32_t>& words = float_cst->words();
  const uint32_t width = float_cst->type() != nullptr &&
                                 float_cst->type()->AsFloat() != nullptr
                             ? float_cst->type()->AsFloat()->width()
                             : 32u;
  switch (width) {
    case 16:
      return !words.empty() && (words[0] & 0x7fffu) != 0u;
    case 32:
      return !words.empty() && (words[0] & 0x7fffffffu) != 0u;
    case 64:
      return words.size() >= 2 &&
             ((words[1] & 0x7fffffffu) != 0u || words[0] != 0u);
    default:
      return false;
  }
}

// Returns true when every scalar component of the integer constant |cst| is
// non-zero, and (when |reject_minus_one| is set) none of them is -1.
bool IsNonZeroIntConstant(const analysis::Constant* cst, bool signed_values,
                          bool reject_minus_one) {
  if (cst == nullptr) return false;
  if (const analysis::VectorConstant* vec = cst->AsVectorConstant()) {
    for (const analysis::Constant* component : vec->GetComponents()) {
      if (!IsNonZeroIntConstant(component, signed_values, reject_minus_one)) {
        return false;
      }
    }
    return !vec->GetComponents().empty();
  }
  const analysis::IntConstant* int_cst = cst->AsIntConstant();
  if (int_cst == nullptr) return false;
  if (signed_values) {
    const int64_t value = int_cst->GetSignExtendedValue();
    if (value == 0) return false;
    if (reject_minus_one && value == -1) return false;
    return true;
  }
  return int_cst->GetZeroExtendedValue() != 0;
}

// Returns true when the divisor (in-operand 1) of |inst| is a constant that
// cannot make the operation trap.
bool HasProvablyNonZeroDivisor(IRContext* ctx, const Instruction* inst) {
  if (ctx == nullptr || inst == nullptr || inst->NumInOperands() < 2) {
    return false;
  }
  analysis::ConstantManager* const_mgr = ctx->get_constant_mgr();
  if (const_mgr == nullptr) return false;
  const uint32_t divisor_id = inst->GetSingleWordInOperand(1);
  const analysis::Constant* divisor = const_mgr->FindDeclaredConstant(divisor_id);
  if (divisor == nullptr) {
    Instruction* divisor_def = ctx->get_def_use_mgr()->GetDef(divisor_id);
    if (divisor_def == nullptr) return false;
    divisor = const_mgr->GetConstantFromInst(divisor_def);
  }
  if (divisor == nullptr) return false;

  switch (inst->opcode()) {
    case spv::Op::OpSDiv:
    case spv::Op::OpSRem:
      // Signed integer min / -1 is undefined; also skip the zero divisor.
      return IsNonZeroIntConstant(divisor, /*signed_values=*/true,
                                  /*reject_minus_one=*/true);
    case spv::Op::OpUDiv:
    case spv::Op::OpUMod:
      return IsNonZeroIntConstant(divisor, /*signed_values=*/false,
                                  /*reject_minus_one=*/false);
    case spv::Op::OpFDiv:
    case spv::Op::OpFRem:
    case spv::Op::OpFMod:
      return IsNonZeroFloatConstant(divisor);
    default:
      return false;
  }
}

// Returns true when |id| resolves to an `OpExtInstImport` naming
// "GLSL.std.450".
bool IsGlslStd450Import(IRContext* ctx, uint32_t id) {
  for (const Instruction& import : ctx->module()->ext_inst_imports()) {
    if (import.result_id() != id) continue;
    if (import.NumInOperands() < 1) return false;
    return import.GetInOperand(0).AsString() == "GLSL.std.450";
  }
  return false;
}

// Collects the decorations on |id| other than `NoContraction` and
// `RelaxedPrecision`, normalized as (decoration, extra operand words) tuples and
// sorted, so two instructions can be compared for "same other decorations".
std::vector<std::vector<uint32_t>> CollectNonFPDecorations(IRContext* ctx,
                                                           uint32_t id) {
  std::vector<std::vector<uint32_t>> decorations;
  if (ctx == nullptr || id == 0) return decorations;
  analysis::DecorationManager* manager = ctx->get_decoration_mgr();
  if (manager == nullptr) return decorations;
  for (const Instruction* inst :
       manager->GetDecorationsFor(id, /*include_linkage=*/false)) {
    if (inst == nullptr) continue;
    if (inst->opcode() != spv::Op::OpDecorate &&
        inst->opcode() != spv::Op::OpDecorateId &&
        inst->opcode() != spv::Op::OpDecorateString) {
      continue;
    }
    if (inst->NumInOperands() < 2) continue;
    const uint32_t decoration = inst->GetSingleWordInOperand(1);
    if (decoration == uint32_t(spv::Decoration::NoContraction) ||
        decoration == uint32_t(spv::Decoration::RelaxedPrecision)) {
      continue;
    }
    std::vector<uint32_t> entry;
    for (uint32_t i = 1; i < inst->NumInOperands(); ++i) {
      const Operand& operand = inst->GetInOperand(i);
      entry.push_back(operand.words.empty() ? 0u : operand.words[0]);
    }
    decorations.push_back(std::move(entry));
  }
  std::sort(decorations.begin(), decorations.end());
  return decorations;
}

}  // namespace

bool GVNHoistPass::ExprKey::operator<(const ExprKey& other) const {
  if (opcode != other.opcode) {
    return static_cast<uint32_t>(opcode) < static_cast<uint32_t>(other.opcode);
  }
  if (type_id != other.type_id) return type_id < other.type_id;
  return operands < other.operands;
}

Pass::Status GVNHoistPass::Process() {
  bool modified = false;

  for (Function& func : *get_module()) {
    if (func.IsDeclaration()) continue;

    DominatorAnalysis* dom = context()->GetDominatorAnalysis(&func);
    if (dom == nullptr) continue;

    // Walk the blocks of the function. Every block is checked for the diamond
    // pattern; hoisting from a successor modifies the header, so the blocks are
    // re-fetched through the CFG on each iteration.
    std::vector<uint32_t> block_ids;
    for (BasicBlock& bb : func) { block_ids.push_back(bb.id()); }
    for (uint32_t block_id : block_ids) {
      BasicBlock* bb = context()->get_instr_block(block_id);
      if (bb == nullptr) continue;
      if (HoistFromBlock(bb, dom)) { modified = true; }
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool GVNHoistPass::HoistFromBlock(BasicBlock* bb, DominatorAnalysis* dom) {
  if (bb == nullptr || dom == nullptr) return false;

  Instruction* terminator = bb->terminator();
  if (terminator == nullptr ||
      terminator->opcode() != spv::Op::OpBranchConditional) {
    return false;
  }
  Instruction* merge = bb->GetMergeInst();
  if (merge == nullptr || merge->opcode() != spv::Op::OpSelectionMerge) {
    return false;
  }
  if (terminator->NumInOperands() < 3 || merge->NumInOperands() < 1) {
    return false;
  }

  // OpBranchConditional: in-operand 0 = condition, 1 = true label,
  // 2 = false label.
  const uint32_t true_id = terminator->GetSingleWordInOperand(1);
  const uint32_t false_id = terminator->GetSingleWordInOperand(2);
  if (true_id == false_id) return false;
  const uint32_t merge_id = merge->GetSingleWordInOperand(0);
  if (true_id == merge_id || false_id == merge_id) return false;

  BasicBlock* true_block = cfg()->block(true_id);
  BasicBlock* false_block = cfg()->block(false_id);
  if (true_block == nullptr || false_block == nullptr) return false;

  // Both arms must have |bb| as their unique predecessor, otherwise "the same
  // expression is computed on both paths" does not imply it is computed once.
  for (BasicBlock* arm : {true_block, false_block}) {
    const std::vector<uint32_t>& preds = cfg()->preds(arm->id());
    if (preds.size() != 1 || preds[0] != bb->id()) return false;
  }

  // Collect the pure expressions of the true arm.
  std::map<ExprKey, Instruction*> value_map;
  for (Instruction& inst : *true_block) {
    if (!IsSafeToHoist(&inst)) continue;
    value_map.emplace(MakeExprKey(&inst), &inst);
  }
  if (value_map.empty()) return false;

  bool changed = false;
  uint32_t hoisted_count = 0;

  for (auto it = false_block->begin(); it != false_block->end();) {
    Instruction& inst = *it;
    ++it;
    if (hoisted_count >= kMaxHoistsPerDiamond) break;
    if (!IsSafeToHoist(&inst)) continue;

    auto found = value_map.find(MakeExprKey(&inst));
    if (found == value_map.end()) continue;
    Instruction* true_inst = found->second;
    if (true_inst == nullptr) {
      value_map.erase(found);
      continue;
    }
    // Never hoist the same instruction twice: once it moved into the header it
    // is no longer a candidate from the true arm.
    if (context()->get_instr_block(true_inst) != true_block) {
      value_map.erase(found);
      continue;
    }
    if (true_inst->type_id() != inst.type_id()) continue;
    if (!DecorationsCompatible(true_inst, &inst)) continue;
    if (!OperandsAvailableAtHeader(true_inst, bb, merge, dom)) continue;
    if (!OperandsAvailableAtHeader(&inst, bb, merge, dom)) continue;

    // Reconcile the FP decorations before the removed instruction disappears.
    ReconcileHoistedDecorations(context(), true_inst, &inst);

    // Move the true-arm instruction to just before the OpSelectionMerge so it
    // executes unconditionally in the header.
    true_inst->RemoveFromList();
    true_inst->InsertBefore(merge);
    context()->set_instr_block(true_inst, bb);

    context()->ReplaceAllUsesWith(inst.result_id(), true_inst->result_id());
    context()->KillInst(&inst);

    value_map.erase(found);
    changed = true;
    ++hoisted_count;
  }

  return changed;
}

bool GVNHoistPass::IsSafeToHoist(const Instruction* inst) {
  if (inst == nullptr) return false;
  if (inst->result_id() == 0 || inst->type_id() == 0) return false;

  switch (inst->opcode()) {
    // Integer / float arithmetic.
    case spv::Op::OpIAdd:
    case spv::Op::OpISub:
    case spv::Op::OpIMul:
    case spv::Op::OpFAdd:
    case spv::Op::OpFSub:
    case spv::Op::OpFMul:
    case spv::Op::OpFNegate:
    case spv::Op::OpSNegate:
    // Bitwise and shifts (no trap on any GPU target).
    case spv::Op::OpBitwiseOr:
    case spv::Op::OpBitwiseXor:
    case spv::Op::OpBitwiseAnd:
    case spv::Op::OpShiftRightLogical:
    case spv::Op::OpShiftRightArithmetic:
    case spv::Op::OpShiftLeftLogical:
    case spv::Op::OpNot:
    // Logical.
    case spv::Op::OpLogicalEqual:
    case spv::Op::OpLogicalNotEqual:
    case spv::Op::OpLogicalOr:
    case spv::Op::OpLogicalAnd:
    case spv::Op::OpLogicalNot:
    case spv::Op::OpSelect:
    // Comparisons.
    case spv::Op::OpIEqual:
    case spv::Op::OpINotEqual:
    case spv::Op::OpUGreaterThan:
    case spv::Op::OpSGreaterThan:
    case spv::Op::OpUGreaterThanEqual:
    case spv::Op::OpSGreaterThanEqual:
    case spv::Op::OpULessThan:
    case spv::Op::OpSLessThan:
    case spv::Op::OpULessThanEqual:
    case spv::Op::OpSLessThanEqual:
    case spv::Op::OpFOrdEqual:
    case spv::Op::OpFUnordEqual:
    case spv::Op::OpFOrdNotEqual:
    case spv::Op::OpFUnordNotEqual:
    case spv::Op::OpFOrdLessThan:
    case spv::Op::OpFUnordLessThan:
    case spv::Op::OpFOrdGreaterThan:
    case spv::Op::OpFUnordGreaterThan:
    case spv::Op::OpFOrdLessThanEqual:
    case spv::Op::OpFUnordLessThanEqual:
    case spv::Op::OpFOrdGreaterThanEqual:
    case spv::Op::OpFUnordGreaterThanEqual:
    // Numeric conversions.
    case spv::Op::OpConvertFToU:
    case spv::Op::OpConvertFToS:
    case spv::Op::OpConvertSToF:
    case spv::Op::OpConvertUToF:
    case spv::Op::OpUConvert:
    case spv::Op::OpSConvert:
    case spv::Op::OpFConvert:
    case spv::Op::OpBitcast:
    // Composite and vector operations.
    case spv::Op::OpCompositeConstruct:
    case spv::Op::OpCompositeExtract:
    case spv::Op::OpCompositeInsert:
    case spv::Op::OpVectorShuffle:
    case spv::Op::OpVectorExtractDynamic:
    case spv::Op::OpVectorInsertDynamic:
    // Linear algebra.
    case spv::Op::OpVectorTimesScalar:
    case spv::Op::OpMatrixTimesScalar:
    case spv::Op::OpVectorTimesMatrix:
    case spv::Op::OpMatrixTimesVector:
    case spv::Op::OpMatrixTimesMatrix:
    case spv::Op::OpOuterProduct:
    case spv::Op::OpDot:
    // Bit manipulation.
    case spv::Op::OpBitFieldInsert:
    case spv::Op::OpBitFieldSExtract:
    case spv::Op::OpBitFieldUExtract:
    case spv::Op::OpBitReverse:
    case spv::Op::OpBitCount:
      return true;
    case spv::Op::OpExtInst: {
      if (inst->NumInOperands() < 2) return false;
      if (!IsGlslStd450Import(context(), inst->GetSingleWordInOperand(0))) {
        return false;
      }
      return IsPureGlslStd450(inst->GetSingleWordInOperand(1));
    }
    case spv::Op::OpSDiv:
    case spv::Op::OpUDiv:
    case spv::Op::OpSRem:
    case spv::Op::OpUMod:
    case spv::Op::OpFDiv:
    case spv::Op::OpFRem:
    case spv::Op::OpFMod:
      // Hoistable only when the divisor provably cannot trap.
      return HasProvablyNonZeroDivisor(context(), inst);
    default:
      // Everything else is rejected, explicitly including OpLoad, OpStore,
      // OpAccessChain, OpFunctionCall, OpGroup*, OpControlBarrier,
      // OpMemoryBarrier, OpImage*, OpAtomic*, OpRayQuery*, and the derivative
      // and quad operations.
      return false;
  }
}

GVNHoistPass::ExprKey GVNHoistPass::MakeExprKey(const Instruction* inst) {
  ExprKey key;
  if (inst == nullptr) return key;
  key.opcode = inst->opcode();
  key.type_id = inst->type_id();
  key.operands.reserve(inst->NumInOperands());
  for (uint32_t i = 0; i < inst->NumInOperands(); ++i) {
    const Operand& operand = inst->GetInOperand(i);
    if (operand.words.empty()) {
      key.operands.push_back(0);
      continue;
    }
    // A literal operand (a composite extract index, a shuffle mask word, an
    // extended-instruction number, ...) is not an SSA id and is compared by its
    // raw word.
    key.operands.push_back(operand.words[0]);
  }
  if (IsCommutativeOp(key.opcode) && key.operands.size() == 2) {
    if (key.operands[1] < key.operands[0]) {
      std::swap(key.operands[0], key.operands[1]);
    }
  }
  return key;
}

bool GVNHoistPass::OperandsAvailableAtHeader(const Instruction* inst,
                                            BasicBlock* bb, Instruction* merge,
                                            DominatorAnalysis* dom) {
  if (inst == nullptr || bb == nullptr || merge == nullptr || dom == nullptr) {
    return false;
  }
  bool available = true;
  inst->ForEachInId([&](const uint32_t* id_ptr) {
    if (!available || id_ptr == nullptr) return;
    const uint32_t operand_id = *id_ptr;
    if (operand_id == 0) return;
    Instruction* operand_def = get_def_use_mgr()->GetDef(operand_id);
    if (operand_def == nullptr) return;
    BasicBlock* operand_block = context()->get_instr_block(operand_def);
    // A global constant, type, variable, or function parameter.
    if (operand_block == nullptr) return;
    if (operand_block->id() == bb->id()) {
      // It must be defined strictly before the OpSelectionMerge in the header.
      for (Instruction& header_inst : *bb) {
        if (&header_inst == operand_def) return;
        if (&header_inst == merge) {
          available = false;
          return;
        }
      }
      available = false;
      return;
    }
    if (!dom->Dominates(operand_block->id(), bb->id())) {
      available = false;
    }
  });
  return available;
}

bool GVNHoistPass::DecorationsCompatible(const Instruction* a,
                                        const Instruction* b) {
  if (a == nullptr || b == nullptr) return false;
  return CollectNonFPDecorations(context(), a->result_id()) ==
         CollectNonFPDecorations(context(), b->result_id());
}

}  // namespace opt
}  // namespace spvtools
