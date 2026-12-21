package benchmark

import (
	"context"
	"errors"
	"testing"

	"github.com/nexssp/ai/evaluation"
)

type fakeRunner map[string][]evaluation.CaseResult

func (f fakeRunner) Run(_ context.Context, target string, _ []evaluation.TestCase) ([]evaluation.CaseResult, error) {
	return f[target], nil
}

func cases() []evaluation.TestCase {
	return []evaluation.TestCase{
		{ID: "critical", Prompt: "p1", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "ok"}}},
		{ID: "minor", Prompt: "p2", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "ok"}}},
	}
}

func TestRunWeightedAndCompare(t *testing.T) {
	tests := cases()
	runner := fakeRunner{
		"base": {{ID: "critical", Output: "ok"}, {ID: "minor", Output: "no"}},
		"new":  {{ID: "critical", Output: "no"}, {ID: "minor", Output: "ok"}},
	}
	got, err := Run(context.Background(), runner, tests, Config{
		Targets:     []Target{{Name: "base"}, {Name: "new"}},
		CaseWeights: map[string]float64{"critical": 4, "minor": 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.Targets[0].WeightedScore != 80 || got.Targets[1].WeightedScore != 20 {
		t.Fatalf("unexpected scores: %#v", got.Targets)
	}
	reg, err := Compare(got, "base", "new", 10)
	if err != nil {
		t.Fatal(err)
	}
	if !reg.Regressed || reg.Delta != -60 {
		t.Fatalf("unexpected regression: %#v", reg)
	}
}

func TestRejectsMissingResults(t *testing.T) {
	_, err := Run(context.Background(), fakeRunner{"m": {{ID: "critical", Output: "ok"}}}, cases(), Config{Targets: []Target{{Name: "m"}}})
	if err == nil {
		t.Fatal("expected invalid result error")
	}
}

func TestRejectsInvalidWeights(t *testing.T) {
	_, err := Run(context.Background(), fakeRunner{}, cases(), Config{
		Targets: []Target{{Name: "m"}}, CaseWeights: map[string]float64{"critical": -1},
	})
	if err == nil {
		t.Fatal("expected weight validation error")
	}
}

func TestPropagatesRunnerError(t *testing.T) {
	r := runnerFunc(func(context.Context, string, []evaluation.TestCase) ([]evaluation.CaseResult, error) {
		return nil, errors.New("provider down")
	})
	_, err := Run(context.Background(), r, cases(), Config{Targets: []Target{{Name: "m"}}})
	if err == nil {
		t.Fatal("expected runner error")
	}
}

type runnerFunc func(context.Context, string, []evaluation.TestCase) ([]evaluation.CaseResult, error)

func (f runnerFunc) Run(c context.Context, n string, t []evaluation.TestCase) ([]evaluation.CaseResult, error) {
	return f(c, n, t)
}
