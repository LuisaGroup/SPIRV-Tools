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

#include "source/opt/propagate_no_contraction_pass.h"

#include <vector>

#include "source/latest_version_glsl_std_450_header.h"
#include "source/opt/fp_decoration_util.h"
#include "source/opt/instruction.h"
#include "source/opt/ir_context.h"

namespace spvtools {
namespace opt {
namespace {

// Returns true when |inst| is an `OpExtInst` that selects GLSL.std.450 Fma.
bool IsGlslFma(IRContext* ctx, const Instruction* inst) {
  if (inst == nullptr || inst->opcode() != spv::Op::OpExtInst) return false;
  if (inst->NumInOperands() < 2) return false;
  if (inst->GetSingleWordInOperand(1) !=
      static_cast<uint32_t>(GLSLstd450Fma)) {
    return false;
  }
  const uint32_t set_id = inst->GetSingleWordInOperand(0);
  if (ctx->get_feature_mgr()->GetExtInstImportId_GLSLstd450() == set_id) {
    return true;
  }
  for (const Instruction& import : ctx->module()->ext_inst_imports()) {
    if (import.result_id() != set_id) continue;
    if (import.NumInOperands() < 1) return false;
    return import.GetInOperand(0).AsString() == "GLSL.std.450";
  }
  return false;
}

}  // namespace

bool PropagateNoContractionPass::IsFPArithmeticProducer(
    const Instruction* inst) {
  if (inst == nullptr) return false;
  switch (inst->opcode()) {
    case spv::Op::OpFMul:
    case spv::Op::OpFAdd:
    case spv::Op::OpFSub:
    case spv::Op::OpFDiv:
    case spv::Op::OpFRem:
    case spv::Op::OpFMod:
    case spv::Op::OpFNegate:
    case spv::Op::OpDot:
    case spv::Op::OpVectorTimesScalar:
    case spv::Op::OpMatrixTimesScalar:
    case spv::Op::OpVectorTimesMatrix:
    case spv::Op::OpMatrixTimesVector:
    case spv::Op::OpMatrixTimesMatrix:
    case spv::Op::OpOuterProduct:
      return true;
    case spv::Op::OpExtInst:
      return IsGlslFma(context(), inst);
    default:
      return false;
  }
}

Pass::Status PropagateNoContractionPass::Process() {
  bool modified = false;
  std::vector<Instruction*> worklist;

  // Seed with every `NoContraction` value in every function body.
  for (Function& function : *get_module()) {
    if (function.IsDeclaration()) continue;
    for (BasicBlock& block : function) {
      for (Instruction& inst : block) {
        if (inst.result_id() == 0) continue;
        if (HasNoContraction(context(), inst.result_id())) {
          worklist.push_back(&inst);
        }
      }
    }
  }

  // Walk the operands backwards; a `NoContraction` value constrains every FP
  // arithmetic producer it is computed from.
  while (!worklist.empty()) {
    Instruction* inst = worklist.back();
    worklist.pop_back();
    std::vector<uint32_t> operand_ids;
    inst->ForEachInId([&operand_ids](const uint32_t* id) {
      if (id != nullptr) operand_ids.push_back(*id);
    });
    for (uint32_t operand_id : operand_ids) {
      Instruction* def = get_def_use_mgr()->GetDef(operand_id);
      if (def == nullptr) continue;
      if (!IsFPArithmeticProducer(def)) continue;
      const uint32_t def_id = def->result_id();
      if (def_id == 0) continue;
      if (HasNoContraction(context(), def_id)) continue;
      context()->get_decoration_mgr()->AddDecoration(
          def_id, uint32_t(spv::Decoration::NoContraction));
      modified = true;
      worklist.push_back(def);
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
