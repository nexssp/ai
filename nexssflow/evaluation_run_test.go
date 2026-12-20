package nexssflow

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
)

type evaluationRunFakeProvider struct {
	responses []llm.Response
	requests  []llm.Request
	name      string
	failAt    int
}

func (p *evaluationRunFakeProvider) Name() string { return p.name }
func (p *evaluationRunFakeProvider) Complete(_ context.Context, request llm.Request) (llm.Response, error) {
	p.requests = append(p.requests, request)
	if p.failAt > 0 && len(p.requests) == p.failAt {
		return llm.Response{}, errors.New("synthetic provider failure")
	}
	index := len(p.requests) - 1
	if index >= len(p.responses) {
		return llm.Response{}, errors.New("unexpected extra completion")
	}
	return p.responses[index], nil
}

func (p *evaluationRunFakeProvider) Stream(context.Context, llm.Request) (iter.Seq2[string, error], error) {
	return nil, errors.New("stream is not used by evaluation")
}

func TestEvaluationRunExecutesSuiteAndScoresOutputs(t *testing.T) {
	provider := &evaluationRunFakeProvider{
		name: "fake",
		responses: []llm.Response{
			{Content: "Paris is the capital of France.", Model: "fake-v1", PromptTokens: 4, CompTokens: 7},
			{Content: "4", Model: "fake-v1", PromptTokens: 3, CompTokens: 1},
		},
	}
	buildCalls := 0
	act := newEvaluationRunAction(GlobalOptions{DefaultModel: "configured-model"}, func(_ GlobalOptions, decl LLMDecl) (llm.Provider, error) {
		buildCalls++
		if decl.Model != "candidate-model" || decl.Provider != "fake-provider" {
			t.Fatalf("provider declaration = %+v", decl)
		}
		return provider, nil
	})

	gotAny, err := act.DoAny(context.Background(), evaluationRunRequest{
		Provider: "fake-provider",
		Model:    "candidate-model",
		System:   "Answer briefly.",
		Tests: []evaluation.TestCase{
			{ID: "capital", Prompt: "What is the capital of France?", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "Paris"}}},
			{ID: "math", Prompt: "What is 2 + 2?", Checks: []evaluation.Check{{Type: evaluation.CheckExact, Value: "4"}}},
		},
	})
	if err != nil {
		t.Fatalf("run evaluation: %v", err)
	}
	got, ok := gotAny.(EvaluationRunResult)
	if !ok {
		t.Fatalf("result type = %T, want EvaluationRunResult", gotAny)
	}
	if buildCalls != 1 || len(provider.requests) != 2 {
		t.Fatalf("provider build/call counts = %d/%d, want 1/2", buildCalls, len(provider.requests))
	}
	if got.Report.TotalCases != 2 || got.Report.PassedCases != 2 || got.Report.PassRate != 100 {
		t.Fatalf("unexpected report: %+v", got.Report)
	}
	if got.Provider != "fake" || got.Model != "fake-v1" || got.PromptTokens != 7 || got.CompletionTokens != 8 || got.TotalTokens != 15 {
		t.Fatalf("unexpected run metadata: %+v", got)
	}
	if len(provider.requests[0].Messages) != 2 || provider.requests[0].Messages[0].Role != llm.RoleSystem || provider.requests[0].Messages[1].Content != "What is the capital of France?" {
		t.Fatalf("first request messages = %+v", provider.requests[0].Messages)
	}
}

func TestEvaluationRunValidatesSuiteBeforeProviderBuild(t *testing.T) {
	buildCalls := 0
	act := newEvaluationRunAction(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		buildCalls++
		return nil, nil
	})
	_, err := act.DoAny(context.Background(), evaluationRunRequest{Tests: []evaluation.TestCase{
		{ID: "bad", Prompt: "   ", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "x"}}},
	}})
	if err == nil || !strings.Contains(err.Error(), "empty prompt") {
		t.Fatalf("empty-prompt error = %v", err)
	}
	if buildCalls != 0 {
		t.Fatalf("provider was built %d times for invalid suite", buildCalls)
	}
}

func TestEvaluationRunReportsFailingCaseID(t *testing.T) {
	provider := &evaluationRunFakeProvider{name: "fake", failAt: 2, responses: []llm.Response{{Content: "first"}}}
	act := newEvaluationRunAction(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) { return provider, nil })
	_, err := act.DoAny(context.Background(), evaluationRunRequest{Tests: []evaluation.TestCase{
		{ID: "one", Prompt: "first", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "first"}}},
		{ID: "two", Prompt: "second", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "second"}}},
	}})
	if err == nil || !strings.Contains(err.Error(), `test "two" failed`) {
		t.Fatalf("second-case error = %v", err)
	}
}
