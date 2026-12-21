package nexssflow

import (
	"context"
	"fmt"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/evaluation"
)

type evaluationHistorySaveRequest struct {
	Record evaluation.RunRecord `json:"record"`
}

type evaluationHistoryGetRequest struct {
	ID string `json:"id"`
}

type evaluationHistoryListRequest struct {
	Limit int `json:"limit"`
}

type evaluationHistoryCompareRequest struct {
	BaselineID  string `json:"baseline_id"`
	CandidateID string `json:"candidate_id"`
}

// newEvaluationHistoryActions exposes only the store supplied by the host.
// NFlow callers never choose a filesystem path or storage backend.
func newEvaluationHistoryActions(store evaluation.Store) []action.AnyAction {
	if store == nil {
		return nil
	}

	return []action.AnyAction{
		action.New[evaluationHistorySaveRequest, evaluation.RunRecord](
			"ai.eval.history.save",
			func(ctx context.Context, request evaluationHistorySaveRequest) (evaluation.RunRecord, error) {
				if err := store.Save(ctx, request.Record); err != nil {
					return evaluation.RunRecord{}, xerr.From(fmt.Errorf("ai.eval.history.save: %w", err))
				}
				return request.Record, nil
			},
		).Description("Persist an evaluation run using the host-configured evaluation store").Tag("ai", "evaluation", "history", "save").Build(),

		action.New[evaluationHistoryGetRequest, evaluation.RunRecord](
			"ai.eval.history.get",
			func(ctx context.Context, request evaluationHistoryGetRequest) (evaluation.RunRecord, error) {
				record, err := store.Get(ctx, request.ID)
				if err != nil {
					return evaluation.RunRecord{}, xerr.From(fmt.Errorf("ai.eval.history.get: %w", err))
				}
				return record, nil
			},
		).Description("Load one evaluation run by its ID from the host-configured store").Tag("ai", "evaluation", "history", "get").Build(),

		action.New[evaluationHistoryListRequest, []evaluation.RunRecord](
			"ai.eval.history.list",
			func(ctx context.Context, request evaluationHistoryListRequest) ([]evaluation.RunRecord, error) {
				if request.Limit <= 0 || request.Limit > evaluation.MaxHistoryListLimit {
					return nil, xerr.Validation(fmt.Sprintf("ai.eval.history.list: limit must be between 1 and %d", evaluation.MaxHistoryListLimit))
				}
				records, err := store.List(ctx, request.Limit)
				if err != nil {
					return nil, xerr.From(fmt.Errorf("ai.eval.history.list: %w", err))
				}
				return records, nil
			},
		).Description("List recent evaluation runs from the host-configured store").Tag("ai", "evaluation", "history", "list").Build(),

		action.New[evaluationHistoryCompareRequest, evaluation.Comparison](
			"ai.eval.history.compare",
			func(ctx context.Context, request evaluationHistoryCompareRequest) (evaluation.Comparison, error) {
				baseline, err := store.Get(ctx, request.BaselineID)
				if err != nil {
					return evaluation.Comparison{}, xerr.From(fmt.Errorf("ai.eval.history.compare: load baseline: %w", err))
				}
				candidate, err := store.Get(ctx, request.CandidateID)
				if err != nil {
					return evaluation.Comparison{}, xerr.From(fmt.Errorf("ai.eval.history.compare: load candidate: %w", err))
				}
				comparison, err := evaluation.Compare(baseline.Report, candidate.Report)
				if err != nil {
					return evaluation.Comparison{}, xerr.From(fmt.Errorf("ai.eval.history.compare: %w", err))
				}
				return comparison, nil
			},
		).Description("Compare two saved evaluation runs by their deterministic reports").Tag("ai", "evaluation", "history", "compare").Build(),
	}
}
