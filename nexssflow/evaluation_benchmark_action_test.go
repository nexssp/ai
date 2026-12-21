package nexssflow

import (
	"context"
	"testing"

	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
)

func TestEvaluationBenchmarkActionRunsTargetsAndCompares(t *testing.T) {
	providers := map[string]*fakeProvider{}
	build := func(_ GlobalOptions, decl LLMDecl) (llm.Provider, error) {
		p := &fakeProvider{providerName: decl.Provider, response: llm.Response{Content: "accepted", Model: decl.Model, PromptTokens: 3, CompTokens: 2}}
		providers[decl.Provider+"/"+decl.Model] = p
		return p, nil
	}
	act := newEvaluationBenchmarkAction(GlobalOptions{}, build)
	request := evaluationBenchmarkRequest{
		Tests: []evaluation.TestCase{
			{ID: "critical", Prompt: "critical prompt", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "accepted"}}},
			{ID: "minor", Prompt: "minor prompt", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "accepted"}}},
		},
		Targets: []evaluationBenchmarkTarget{
			{Name: "baseline", Provider: "fake-a", Model: "model-a"},
			{Name: "candidate", Provider: "fake-b", Model: "model-b"},
		},
		CaseWeights: map[string]float64{"critical": 4, "minor": 1},
		Baseline:    "baseline", Candidate: "candidate", AllowedDrop: 1,
	}
	gotAny, err := act.DoAny(context.Background(), request)
	if err != nil {
		t.Fatal(err)
	}
	got, ok := gotAny.(evaluationBenchmarkResult)
	if !ok {
		t.Fatalf("result type = %T", gotAny)
	}
	if len(got.Benchmark.Targets) != 2 {
		t.Fatalf("target count = %d", len(got.Benchmark.Targets))
	}
	if got.Comparison == nil || got.Comparison.Regressed {
		t.Fatalf("unexpected comparison: %+v", got.Comparison)
	}
	for _, target := range got.Benchmark.Targets {
		if target.PromptTokens != 6 || target.CompletionTokens != 4 || target.TotalTokens != 10 {
			t.Fatalf("target token usage = %+v, want prompt=6 completion=4 total=10", target)
		}
	}
	if providers["fake-a/model-a"].calls != 2 || providers["fake-b/model-b"].calls != 2 {
		t.Fatalf("provider calls = %+v", providers)
	}
}

func TestEvaluationBenchmarkActionValidatesBeforeProviderCalls(t *testing.T) {
	calls := 0
	act := newEvaluationBenchmarkAction(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		calls++
		return &fakeProvider{}, nil
	})
	_, err := act.DoAny(context.Background(), evaluationBenchmarkRequest{
		Tests:   []evaluation.TestCase{{ID: "x", Prompt: "", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "x"}}}},
		Targets: []evaluationBenchmarkTarget{{Name: "one", Provider: "fake", Model: "m"}},
	})
	if err == nil {
		t.Fatal("expected invalid prompt error")
	}
	if calls != 0 {
		t.Fatalf("provider was constructed %d times for invalid input", calls)
	}
}
