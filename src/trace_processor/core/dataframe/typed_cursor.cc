/*
 * Copyright (C) 2025 The Android Open Source Project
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

#include "src/trace_processor/core/dataframe/typed_cursor.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "perfetto/base/logging.h"
#include "perfetto/ext/base/span.h"
#include "perfetto/public/compiler.h"
#include "src/trace_processor/containers/string_pool.h"
#include "src/trace_processor/core/common/null_types.h"
#include "src/trace_processor/core/common/op_types.h"
#include "src/trace_processor/core/common/sort_types.h"
#include "src/trace_processor/core/common/storage_types.h"
#include "src/trace_processor/core/dataframe/logical_plan.h"
#include "src/trace_processor/core/dataframe/specs.h"
#include "src/trace_processor/core/dataframe/types.h"
#include "src/trace_processor/core/exec/column_view.h"
#include "src/trace_processor/core/exec/dataframe_scan.h"
#include "src/trace_processor/core/exec/dataframe_windows.h"
#include "src/trace_processor/core/exec/empty_source.h"
#include "src/trace_processor/core/exec/filter.h"
#include "src/trace_processor/core/exec/index_scan.h"
#include "src/trace_processor/core/exec/operator.h"
#include "src/trace_processor/core/exec/param_value.h"
#include "src/trace_processor/core/exec/pipeline.h"
#include "src/trace_processor/core/exec/row_batch.h"
#include "src/trace_processor/core/exec/row_cursor.h"
#include "src/trace_processor/core/exec/sort.h"
#include "src/trace_processor/core/exec/sorted_scan.h"

namespace perfetto::trace_processor::core::dataframe {

struct TypedCursor::ExecState {
  struct Binding {
    exec::ParamCaster<Fetcher> cast;
    uint32_t value;
    uint32_t param;
  };

  std::unique_ptr<exec::Source> source;
  std::unique_ptr<exec::Pipeline> pipeline;
  std::unique_ptr<exec::RowCursor> cursor;
  std::vector<exec::ParamValue> params;
  std::vector<Binding> bindings;
  const StringPool* pool = nullptr;

  base::Span<const exec::ParamValue> Bind(Fetcher& fetcher) {
    for (const Binding& b : bindings) {
      b.cast(fetcher, b.value, *pool, &params[b.param]);
    }
    return params;
  }
};

TypedCursor::TypedCursor(const Dataframe* dataframe,
                         std::vector<FilterSpec> filter_specs,
                         std::vector<SortSpec> sort_specs,
                         bool mut)
    : dataframe_(dataframe),
      filter_specs_(std::move(filter_specs)),
      sort_specs_(std::move(sort_specs)),
      mutable_(mut),
      mutation_columns_(core::Slab<uint32_t>::Alloc(filter_specs_.size() +
                                                    sort_specs_.size())) {
  filter_values_.resize(filter_specs_.size());
  filter_value_list_states_.resize(filter_specs_.size());
  filter_value_mapping_.resize(filter_specs_.size(),
                               std::numeric_limits<uint32_t>::max());
  uint32_t i = 0;
  for (const auto& spec : filter_specs_) {
    mutation_columns_[i++] = spec.col;
  }
  for (const auto& spec : sort_specs_) {
    mutation_columns_[i++] = spec.col;
  }
}

TypedCursor::~TypedCursor() = default;

void TypedCursor::SyncCurrentBatch() {
  const exec::RowBatch& batch = exec_->cursor->batch();
  const exec::ColumnView& id_view = batch.column(0);
  if (PERFETTO_LIKELY(!exec_->cursor->may_be_in_place() &&
                      batch.selection().prefix() &&
                      id_view.kind() == exec::ColumnView::Kind::kSequence)) {
    row_ = id_view.start();
    range_end_ = row_ + batch.size();
  } else {
    row_ = exec_->cursor->Value<uint32_t>(0);
    range_end_ = 0;
  }
}

void TypedCursor::ExecuteUnchecked() {
  if (PERFETTO_UNLIKELY(NeedsPrepareCursor())) {
    PrepareCursorInternal();
  }
  Fetcher fetcher{{}, filter_values_.data(), filter_value_list_states_.data()};
  if (exec_->cursor->Open(exec_->Bind(fetcher))) {
    eof_ = false;
    SyncCurrentBatch();
  } else {
    eof_ = true;
    row_ = 0;
    range_end_ = 0;
  }
}

void TypedCursor::NextSlow() {
  if (range_end_ > 0) {
    range_end_ = 0;
    if (exec_->cursor->NextBatch()) {
      SyncCurrentBatch();
    } else {
      eof_ = true;
    }
    return;
  }
  if (exec_->cursor->Next()) {
    if (PERFETTO_UNLIKELY(exec_->cursor->first_in_batch())) {
      SyncCurrentBatch();
    } else {
      row_ = exec_->cursor->Value<uint32_t>(0);
    }
  } else {
    eof_ = true;
  }
}

void TypedCursor::PrepareCursorInternal() {
  // Reset value_index before planning (re-planning on mutation/replacement).
  for (auto& spec : filter_specs_) {
    spec.value_index = std::nullopt;
  }
  auto plan_or = dataframe_->PlanQueryLogical(filter_specs_, {}, sort_specs_,
                                              {}, /*cols_used=*/0);
  PERFETTO_CHECK(plan_or.ok());
  const LogicalPlan& logical = *plan_or;

  last_execution_generation_ = dataframe_->replacement_generation_;
  last_execution_mutation_count_ = GetMutations();
  for (const auto& spec : filter_specs_) {
    filter_value_mapping_[spec.source_index] =
        spec.value_index.value_or(std::numeric_limits<uint32_t>::max());
  }
  std::fill(filter_values_.begin(), filter_values_.end(), nullptr);
  std::fill(filter_value_list_states_.begin(), filter_value_list_states_.end(),
            FilterValueListState{});

  auto state = std::make_unique<ExecState>();
  state->pool = dataframe_->string_pool_;

  // Column 0 of every batch is always the row index (synthetic Id column).
  std::vector<std::shared_ptr<const Column>> batch_cols;
  batch_cols.push_back(std::make_shared<const Column>(
      Column{Storage{Storage::Id{dataframe_->row_count_}},
             NullStorage{NullStorage::NonNull{}}, IdSorted{}, NoDuplicates{}}));
  std::vector<uint32_t> batch_col_of(dataframe_->columns_.size(),
                                     std::numeric_limits<uint32_t>::max());
  auto ensure_batch_col = [&](uint32_t df_col) -> uint32_t {
    if (batch_col_of[df_col] == std::numeric_limits<uint32_t>::max()) {
      batch_col_of[df_col] = static_cast<uint32_t>(batch_cols.size());
      batch_cols.push_back(dataframe_->columns_[df_col]);
    }
    return batch_col_of[df_col];
  };

  auto add_param = [&](StorageType storage, Op op,
                       uint32_t value_index) -> uint32_t {
    StorageType cast_type = storage.Is<Id>() ? StorageType{Uint32{}} : storage;
    auto param = static_cast<uint32_t>(state->params.size());
    state->params.emplace_back();
    state->bindings.push_back(
        {op.Is<In>() ? exec::GetParamListCaster<Fetcher>(cast_type)
                     : exec::GetParamCaster<Fetcher>(cast_type, op),
         value_index, param});
    return param;
  };

  bool is_empty = false;
  std::optional<uint32_t> index_idx;
  std::vector<exec::IndexScan::Equality> index_eqs;
  std::vector<exec::SortedSearches::Search> sorted_searches;
  std::vector<exec::Filter::Condition> filter_conds;
  exec::ReadDirection direction = exec::ReadDirection::kForwards;
  std::vector<SortSpec> sort_keys;

  for (const logical::Operation& op : logical.ops) {
    if (std::holds_alternative<logical::Empty>(op)) {
      is_empty = true;
      break;
    }
    if (const auto* idx = std::get_if<logical::IndexFilter>(&op)) {
      // IndexScan handles leading Eq predicates; any trailing In predicate
      // falls through to a Filter condition.
      for (const auto& p : idx->predicates) {
        PERFETTO_CHECK(p.value_index.has_value());
        uint32_t param = add_param(p.storage, p.op, *p.value_index);
        if (p.op.Is<Eq>() && !p.storage.Is<Id>() &&
            (!index_idx || *index_idx == idx->index)) {
          index_idx = idx->index;
          index_eqs.push_back({dataframe_->columns_[p.col], param});
        } else {
          filter_conds.push_back({ensure_batch_col(p.col), p.op, param});
        }
      }
    } else if (const auto* f = std::get_if<logical::Filter>(&op)) {
      uint32_t param = 0;
      if (f->value_index && !f->op.IsAnyOf<NullOp>()) {
        param = add_param(f->storage, f->op, *f->value_index);
      }
      if (std::holds_alternative<logical::BinarySearch>(f->strategy)) {
        sorted_searches.push_back(
            {dataframe_->columns_[f->col],
             exec::SortedSearches::Search::Kind::kBinarySearch, f->op, param});
      } else if (std::holds_alternative<logical::SetIdSortedSearch>(
                     f->strategy)) {
        sorted_searches.push_back({dataframe_->columns_[f->col],
                                   exec::SortedSearches::Search::Kind::kSetIdEq,
                                   f->op, param});
      } else if (std::holds_alternative<logical::SmallValueLookup>(
                     f->strategy)) {
        sorted_searches.push_back(
            {dataframe_->columns_[f->col],
             exec::SortedSearches::Search::Kind::kSmallValueEq, f->op, param});
      } else {
        filter_conds.push_back({ensure_batch_col(f->col), f->op, param});
      }
    } else if (std::holds_alternative<logical::Reverse>(op)) {
      direction = exec::ReadDirection::kBackwards;
    } else if (const auto* s = std::get_if<logical::Sort>(&op)) {
      sort_keys = s->keys;
    }
  }

  std::vector<exec::Pipeline::Step> steps;
  if (is_empty) {
    state->bindings.clear();
    state->params.clear();
    state->source = std::make_unique<exec::EmptySource>();
  } else {
    bool use_index = index_idx.has_value() && !index_eqs.empty();
    if (use_index && !sort_specs_.empty() && sort_keys.empty() &&
        (direction == exec::ReadDirection::kBackwards ||
         index_eqs.size() <
             dataframe_->indexes_[*index_idx].columns().size())) {
      sort_keys = sort_specs_;
    }
    if (!filter_conds.empty()) {
      steps.emplace_back(
          std::make_unique<exec::Filter>(std::move(filter_conds), state->pool));
    }
    if (!sort_keys.empty()) {
      exec::SortSpec spec;
      spec.pool = state->pool;
      for (const SortSpec& k : sort_keys) {
        spec.keys.push_back({ensure_batch_col(k.col),
                             k.direction == SortDirection::kDescending});
      }
      auto sort = std::make_unique<exec::Sort>(std::move(spec));
      std::vector<bool> unread(batch_cols.size(), true);
      unread[0] = false;
      sort->SetUnreadColumns(std::move(unread));
      sort->ServeInPlace();
      steps.emplace_back(std::move(sort));
    }

    if (use_index) {
      // IndexScan reads in index order (forwards only).
      state->source = std::make_unique<exec::IndexScan>(
          std::move(batch_cols), dataframe_->indexes_[*index_idx],
          std::move(index_eqs), std::move(sorted_searches), state->pool);
    } else if (!sorted_searches.empty()) {
      state->source = std::make_unique<exec::SortedScan>(
          std::move(batch_cols), dataframe_->row_count_,
          std::move(sorted_searches), state->pool, direction);
    } else {
      state->source = std::make_unique<exec::DataframeScan>(
          std::move(batch_cols), dataframe_->row_count_, direction);
    }
  }

  const exec::Source* root = state->source.get();
  if (!steps.empty()) {
    state->pipeline =
        std::make_unique<exec::Pipeline>(*state->source, std::move(steps));
    root = state->pipeline.get();
  }
  state->cursor = std::make_unique<exec::RowCursor>(*root);
  exec_ = std::move(state);
  eof_ = true;
  row_ = 0;
  range_end_ = 0;
}

}  // namespace perfetto::trace_processor::core::dataframe
