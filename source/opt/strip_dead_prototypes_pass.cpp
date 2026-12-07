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

#include "source/opt/strip_dead_prototypes_pass.h"

#include <cstdint>
#include <unordered_set>

#include "source/opt/eliminate_dead_functions_util.h"
#include "source/opt/ir_context.h"

namespace spvtools {
namespace opt {

Pass::Status StripDeadPrototypesPass::Process() {
  // An entry point names a function that is never "called" in the module, so
  // treat every id referenced by an OpEntryPoint as live before the user check
  // below. (An OpEntryPoint is itself a user of the id, so this is belt and
  // braces; keeping the explicit set documents the intent and keeps the pass
  // correct if the user walk is ever narrowed to call-like users.)
  std::unordered_set<uint32_t> entry_points;
  for (auto& entry : get_module()->entry_points()) {
    entry_points.insert(entry.GetSingleWordInOperand(1));
  }

  bool modified = false;
  for (auto func_iter = get_module()->begin();
       func_iter != get_module()->end();) {
    auto func_id = func_iter->result_id();
    // Only prototypes are candidates. A definition is owned by
    // eliminate-dead-functions, which looks at reachability from the entry
    // points rather than at the use list.
    if (!func_iter->IsDeclaration() || entry_points.count(func_id) != 0) {
      ++func_iter;
      continue;
    }

    // A prototype may only be removed when every remaining reference to it is
    // an annotation that dies together with it (KillInst removes OpName and
    // every decoration of the function id) or is itself decoration-only.
    bool has_live_user = false;
    context()->get_def_use_mgr()->WhileEachUser(
        func_id, [&has_live_user](Instruction* user) {
          if (user == nullptr) { return true; }
          if (user->IsDecoration() ||
              user->opcode() == spv::Op::OpName ||
              user->opcode() == spv::Op::OpMemberName) {
            return true;
          }
          // OpFunctionCall, OpEntryPoint, OpExecutionMode(Id), OpExtInst,
          // OpDecorateId, linkage attributes, ... all keep the declaration.
          has_live_user = true;
          return false;
        });
    if (has_live_user) {
      ++func_iter;
      continue;
    }

    modified = true;
    func_iter = eliminatedeadfunctionsutil::EliminateFunction(context(),
                                                              &func_iter);
    if (context()->id_overflow()) {
      return Status::Failure;
    }
  }

  return modified ? Status::SuccessWithChange
                  : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
