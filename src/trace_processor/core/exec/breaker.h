/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SRC_TRACE_PROCESSOR_CORE_EXEC_BREAKER_H_
#define SRC_TRACE_PROCESSOR_CORE_EXEC_BREAKER_H_

#include "src/trace_processor/core/exec/operator.h"
#include "src/trace_processor/core/exec/row_batch.h"

namespace perfetto::trace_processor::core::exec {

// An operator which buffers input before producing output. Pipeline drives it
// exactly like any other operator: Execute() consumes batches, then Finish()
// prepares the buffered data once and serves it over successive calls.
class Breaker : public Operator {
 public:
  struct State : OperatorState {
    // Whether Finalize() has run.
    bool filled = false;
  };

  OpResult Execute(const RowBatch& in,
                   RowBatch& out,
                   OperatorState& state) const final;
  OpResult Finish(RowBatch& out, OperatorState& state) const final;

 protected:
  Breaker() = default;
  ~Breaker() = default;

  // The state for the buffered data, made with Context::Make().
  OperatorState* NewState(Context& context) const override = 0;
  // The sink half. Each batch of the input goes into Consume(), then Finalize()
  // runs once. Both return false on failure, after reporting why (see
  // Context::Fail()).
  virtual bool Consume(const RowBatch& in, State& state) const = 0;
  virtual bool Finalize(State& state) const = 0;
  // The source half: fills `out` from what was consumed, or returns false
  // when nothing is left or on failure.
  virtual bool Serve(RowBatch& out, State& state) const = 0;
};

}  // namespace perfetto::trace_processor::core::exec

#endif  // SRC_TRACE_PROCESSOR_CORE_EXEC_BREAKER_H_
