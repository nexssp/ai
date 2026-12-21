package nexssflow

import (
	"context"
	"errors"
	"sort"
	"testing"
	"time"

	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
)

type testEvaluationStore struct {
	records map[string]evaluation.RunRecord
}

func newTestEvaluationStore() *testEvaluationStore {
	return &testEvaluationStore{records: make(map[string]evaluation.RunRecord)}
}

func (s *testEvaluationStore) Save(_ context.Context, record evaluation.RunRecord) error {
	if _, exists := s.records[record.ID]; exists {
		return errors.New("duplicate run")
	}
	s.records[record.ID] = record
	return nil
}

func (s *testEvaluationStore) Get(_ context.Context, id string) (evaluation.RunRecord, error) {
	record, ok := s.records[id]
	if !ok {
		return evaluation.RunRecord{}, evaluation.ErrRunNotFound
	}
	return record, nil
}

func (s *testEvaluationStore) List(_ context.Context, limit int) ([]evaluation.RunRecord, error) {
	if limit <= 0 {
		return nil, errors.New("limit must be positive")
	}
	ids := make([]string, 0, len(s.records))
	for id := range s.records {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		return s.records[ids[i]].CreatedAt.After(s.records[ids[j]].CreatedAt)
	})
	out := make([]evaluation.RunRecord, 0, len(ids))
	for _, id := range ids {
		out = append(out, s.records[id])
	}
	if len(out) > limit {
		out = out[:limit]
	}
	return out, nil
}

func validHistoryTestRecord(id string, passed bool, created time.Time) evaluation.RunRecord {
	output := "no"
	if passed {
		output = "yes"
	}
	return evaluation.RunRecord{
		ID: id, CreatedAt: created, Provider: "fake", Model: "fake-model",
		PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2,
		Results: []evaluation.CaseResult{{ID: "case-1", Output: output}},
		Report: evaluation.Report{
			TotalCases: 1, PassedCases: 0, PassRate: 0,
			Cases: []evaluation.CaseScore{{ID: "case-1", Passed: false, PassedChecks: 0, TotalChecks: 1}},
		},
	}
}

func TestEvaluationHistoryActionsSaveGetListAndCompare(t *testing.T) {
	store := newTestEvaluationStore()
	actions := newEvaluationHistoryActions(store)
	if len(actions) != 4 {
		t.Fatalf("history action count = %d, want 4", len(actions))
	}
	ctx := context.Background()
	baseline := validHistoryTestRecord("baseline", false, time.Now().UTC().Add(-time.Hour))
	candidate := validHistoryTestRecord("candidate", true, time.Now().UTC())
	candidate.Report.PassedCases = 1
	candidate.Report.PassRate = 100
	candidate.Report.Cases[0].Passed = true
	candidate.Report.Cases[0].PassedChecks = 1

	if _, err := actions[0].DoAny(ctx, evaluationHistorySaveRequest{Record: baseline}); err != nil {
		t.Fatal(err)
	}
	if _, err := actions[0].DoAny(ctx, evaluationHistorySaveRequest{Record: candidate}); err != nil {
		t.Fatal(err)
	}
	gotAny, err := actions[1].DoAny(ctx, evaluationHistoryGetRequest{ID: "candidate"})
	if err != nil {
		t.Fatal(err)
	}
	got, ok := gotAny.(evaluation.RunRecord)
	if !ok {
		t.Fatalf("retrieved result type = %T, want evaluation.RunRecord", gotAny)
	}
	if got.ID != "candidate" || got.Report.PassRate != 100 {
		t.Fatalf("unexpected retrieved record: %+v", got)
	}
	listAny, err := actions[2].DoAny(ctx, evaluationHistoryListRequest{Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	list, ok := listAny.([]evaluation.RunRecord)
	if !ok {
		t.Fatalf("history list type = %T, want []evaluation.RunRecord", listAny)
	}
	if len(list) != 2 {
		t.Fatalf("history list length = %d, want 2", len(list))
	}
	compareAny, err := actions[3].DoAny(ctx, evaluationHistoryCompareRequest{BaselineID: "baseline", CandidateID: "candidate"})
	if err != nil {
		t.Fatal(err)
	}
	comparison, ok := compareAny.(evaluation.Comparison)
	if !ok {
		t.Fatalf("comparison result type = %T, want evaluation.Comparison", compareAny)
	}
	if comparison.Delta != 100 || len(comparison.Improved) != 1 || comparison.Improved[0] != "case-1" {
		t.Fatalf("unexpected saved-run comparison: %+v", comparison)
	}
}

func TestEvaluationHistoryActionsAreAbsentWithoutHostStore(t *testing.T) {
	if got := newEvaluationHistoryActions(nil); len(got) != 0 {
		t.Fatalf("history actions without store = %d, want 0", len(got))
	}
}

func TestHostServicesRegistersHistoryActions(t *testing.T) {
	bundle, err := NewBundleWithHostServices(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return &fakeProvider{}, nil
	}, HostServices{EvaluationStore: newTestEvaluationStore()})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	for _, name := range []string{
		"ai.eval.history.save", "ai.eval.history.get", "ai.eval.history.list", "ai.eval.history.compare",
	} {
		if _, ok := cfg.Resolver.Action(name); !ok {
			t.Errorf("%s was not mounted in the Flow resolver", name)
		}
	}
}

func TestEvaluationRunCanPersistHistory(t *testing.T) {
	store := newTestEvaluationStore()
	provider := &evaluationRunFakeProvider{name: "fake", responses: []llm.Response{{
		Content: "expected", Model: "fake-v1", PromptTokens: 2, CompTokens: 3,
	}}}
	act := newEvaluationRunActionWithStore(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return provider, nil
	}, store)
	gotAny, err := act.DoAny(context.Background(), evaluationRunRequest{
		Suite: "smoke", SaveHistory: true,
		Tests: []evaluation.TestCase{{ID: "case-1", Prompt: "Say expected", Checks: []evaluation.Check{{Type: evaluation.CheckExact, Value: "expected"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	got, ok := gotAny.(EvaluationRunResult)
	if !ok {
		t.Fatalf("run result type = %T, want EvaluationRunResult", gotAny)
	}
	if !got.Saved || got.RunID == "" || got.Report.PassRate != 100 {
		t.Fatalf("unexpected run result: %+v", got)
	}
	record, err := store.Get(context.Background(), got.RunID)
	if err != nil {
		t.Fatal(err)
	}
	if record.Suite != "smoke" || record.TotalTokens != 5 || len(record.Results) != 1 {
		t.Fatalf("unexpected persisted record: %+v", record)
	}
}

func TestEvaluationRunRejectsSaveWithoutHostStoreBeforeProviderCall(t *testing.T) {
	providerCalls := 0
	act := newEvaluationRunActionWithStore(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		providerCalls++
		return &evaluationRunFakeProvider{name: "fake"}, nil
	}, nil)
	_, err := act.DoAny(context.Background(), evaluationRunRequest{
		SaveHistory: true,
		Tests:       []evaluation.TestCase{{ID: "case-1", Prompt: "Say expected", Checks: []evaluation.Check{{Type: evaluation.CheckExact, Value: "expected"}}}},
	})
	if err == nil || providerCalls != 0 {
		t.Fatalf("save without store: err=%v providerCalls=%d", err, providerCalls)
	}
}
