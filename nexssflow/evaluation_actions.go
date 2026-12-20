package nexssflow

import (
	"context"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/evaluation"
)

// evaluationRequest is the Flow input for deterministic suite scoring.
type evaluationRequest struct {
	Tests   []evaluation.TestCase   `json:"tests"`
	Results []evaluation.CaseResult `json:"results"`
}

// evaluationCompareRequest compares two independently scored reports.
type evaluationCompareRequest struct {
	Baseline  evaluation.Report `json:"baseline"`
	Candidate evaluation.Report `json:"candidate"`
}

func newEvaluationActions() []action.AnyAction {
	return []action.AnyAction{
		action.New[evaluationRequest, evaluation.Report](
			"ai.eval.evaluate",
			func(_ context.Context, request evaluationRequest) (evaluation.Report, error) {
				report, err := evaluation.Evaluate(request.Tests, request.Results)
				if err != nil {
					return evaluation.Report{}, xerr.From(err)
				}
				return report, nil
			},
		).Description("Score externally produced model outputs against deterministic test checks; does not execute models or claim subjective quality").Tag("ai", "evaluation", "score").Build(),

		action.New[evaluationCompareRequest, evaluation.Comparison](
			"ai.eval.compare",
			func(_ context.Context, request evaluationCompareRequest) (evaluation.Comparison, error) {
				comparison, err := evaluation.Compare(request.Baseline, request.Candidate)
				if err != nil {
					return evaluation.Comparison{}, xerr.From(err)
				}
				return comparison, nil
			},
		).Description("Compare deterministic evaluation reports with identical test IDs and report pass-rate delta, improvements, and regressions").Tag("ai", "evaluation", "compare").Build(),
	}
}
