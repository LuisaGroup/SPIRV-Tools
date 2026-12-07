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

#ifndef SOURCE_OPT_FP_DECORATION_UTIL_H_
#define SOURCE_OPT_FP_DECORATION_UTIL_H_

#include <cstdint>
#include <initializer_list>

#include "source/opt/decoration_manager.h"
#include "source/opt/instruction.h"
#include "source/opt/ir_context.h"

namespace spvtools {
namespace opt {

// Helpers shared by the passes that move, merge, or delete floating-point
// instructions. Moving an FP instruction across a merge point can silently drop
// a `NoContraction` requirement (which is a correctness constraint under strict
// math) or spread `RelaxedPrecision` onto a value that was not decorated with
// it (which changes the numerics the author asked for). Both are handled here
// so every pass makes the same decision.

// Returns true when |id| carries |decoration|.
inline bool HasDecoration(IRContext* ctx, uint32_t id,
                          spv::Decoration decoration) {
  if (ctx == nullptr || id == 0) return false;
  analysis::DecorationManager* decorations = ctx->get_decoration_mgr();
  if (decorations == nullptr) return false;
  return decorations->HasDecoration(id, decoration);
}

// Returns true when |id| must not be contracted into a neighbouring operation.
inline bool HasNoContraction(IRContext* ctx, uint32_t id) {
  return HasDecoration(ctx, id, spv::Decoration::NoContraction);
}

// Returns true when |id| is allowed to be computed at reduced precision.
inline bool HasRelaxedPrecision(IRContext* ctx, uint32_t id) {
  return HasDecoration(ctx, id, spv::Decoration::RelaxedPrecision);
}

// Returns true when |type_id| is a floating-point scalar, a vector of floats, or
// a matrix of floats.
inline bool IsFloatingPointType(IRContext* ctx, uint32_t type_id) {
  if (ctx == nullptr || type_id == 0) return false;
  Instruction* type = ctx->get_def_use_mgr()->GetDef(type_id);
  if (type == nullptr) return false;
  switch (type->opcode()) {
    case spv::Op::OpTypeFloat:
      return true;
    case spv::Op::OpTypeVector:
    case spv::Op::OpTypeMatrix: {
      // A matrix is a vector of columns, so the column type is itself a vector
      // of floats. Recurse instead of assuming one level.
      if (type->NumInOperands() < 1) return false;
      return IsFloatingPointType(ctx, type->GetSingleWordInOperand(0));
    }
    default:
      return false;
  }
}

// Reconciles the FP decorations of two instructions that are about to become
// one: |kept| survives, |removed| is deleted and every use of it is redirected
// to |kept|.
//
//  - `NoContraction` is a requirement, so it is *unioned*: if the removed
//    instruction needed it, the surviving one must need it too.
//  - `RelaxedPrecision` is a permission, so it is *intersected*: if the removed
//    instruction did not carry it, the surviving instruction must not either.
inline void ReconcileHoistedDecorations(IRContext* ctx, Instruction* kept,
                                       const Instruction* removed) {
  if (ctx == nullptr || kept == nullptr || removed == nullptr) return;
  analysis::DecorationManager* decorations = ctx->get_decoration_mgr();
  if (decorations == nullptr) return;

  if (HasNoContraction(ctx, removed->result_id()) &&
      !HasNoContraction(ctx, kept->result_id())) {
    decorations->AddDecoration(
        kept->result_id(), uint32_t(spv::Decoration::NoContraction));
  }

  if (HasRelaxedPrecision(ctx, kept->result_id()) &&
      !HasRelaxedPrecision(ctx, removed->result_id())) {
    decorations->RemoveDecorationsFrom(
        kept->result_id(), [](const Instruction& inst) {
          return inst.opcode() == spv::Op::OpDecorate &&
                 inst.GetSingleWordInOperand(1) ==
                     uint32_t(spv::Decoration::RelaxedPrecision);
        });
  }
}

// Propagates the FP decorations of the |sources| onto |replacement|.
//
//  - `NoContraction` is added when ANY source carries it.
//  - `RelaxedPrecision` is added only when at least one source has a
//    floating-point type AND every floating-point source carries it, so a
//    single strict-precision operand keeps the whole expression precise.
inline void PropagateFPDecorations(IRContext* ctx, Instruction* replacement,
                                   std::initializer_list<uint32_t> sources) {
  if (ctx == nullptr || replacement == nullptr) return;
  analysis::DecorationManager* decorations = ctx->get_decoration_mgr();
  if (decorations == nullptr) return;

  const uint32_t replacement_id = replacement->result_id();
  if (replacement_id == 0) return;

  bool any_no_contraction = false;
  bool any_fp_source = false;
  bool all_fp_relaxed = true;
  for (uint32_t source_id : sources) {
    if (source_id == 0) continue;
    if (HasNoContraction(ctx, source_id)) { any_no_contraction = true; }
    Instruction* source = ctx->get_def_use_mgr()->GetDef(source_id);
    if (source == nullptr) continue;
    if (!IsFloatingPointType(ctx, source->type_id())) continue;
    any_fp_source = true;
    if (!HasRelaxedPrecision(ctx, source_id)) { all_fp_relaxed = false; }
  }

  if (any_no_contraction && !HasNoContraction(ctx, replacement_id)) {
    decorations->AddDecoration(replacement_id,
                               uint32_t(spv::Decoration::NoContraction));
  }
  if (any_fp_source && all_fp_relaxed &&
      !HasRelaxedPrecision(ctx, replacement_id)) {
    decorations->AddDecoration(replacement_id,
                               uint32_t(spv::Decoration::RelaxedPrecision));
  }
}

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_FP_DECORATION_UTIL_H_
