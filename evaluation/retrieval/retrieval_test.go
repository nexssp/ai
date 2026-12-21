package retrieval

import (
	"math"
	"testing"
)

func closeTo(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestEvaluateMetrics(t *testing.T) {
	got, err := Evaluate([]Case{{
		ID: "q1", Query: "where is the setting?",
		Relevant:  map[string]int{"doc-a": 3, "doc-b": 1, "doc-c": 0},
		Retrieved: []string{"doc-x", "doc-b", "doc-a"},
	}}, 3)
	if err != nil {
		t.Fatal(err)
	}
	m := got.Metrics
	if !closeTo(m.HitRate, 1) || !closeTo(m.Recall, 1) || !closeTo(m.Precision, 2.0/3) || !closeTo(m.MRR, .5) {
		t.Fatalf("unexpected metrics: %+v", m)
	}
	if m.NDCG <= 0 || m.NDCG >= 1 {
		t.Fatalf("expected non-perfect graded nDCG, got %v", m.NDCG)
	}
}

func TestEvaluateEmptyRetrieval(t *testing.T) {
	got, err := Evaluate([]Case{{ID: "q", Query: "question", Relevant: map[string]int{"d": 1}}}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if got.Metrics.HitRate != 0 || got.Metrics.Recall != 0 || got.Metrics.Precision != 0 || got.Metrics.MRR != 0 || got.Metrics.NDCG != 0 {
		t.Fatalf("expected zero metrics: %+v", got.Metrics)
	}
}

func TestRejectsDuplicateRetrievedIDs(t *testing.T) {
	_, err := Evaluate([]Case{{ID: "q", Query: "question", Relevant: map[string]int{"d": 1}, Retrieved: []string{"d", "d"}}}, 2)
	if err == nil {
		t.Fatal("expected duplicate result error")
	}
}

func TestRejectsInvalidLabelsAndK(t *testing.T) {
	c := []Case{{ID: "q", Query: "question", Relevant: map[string]int{"d": -1}}}
	if _, err := Evaluate(c, 1); err == nil {
		t.Fatal("expected negative grade error")
	}
	c[0].Relevant["d"] = 1
	if _, err := Evaluate(c, 0); err == nil {
		t.Fatal("expected invalid k error")
	}
}

func TestRecallAndPrecisionDefinitions(t *testing.T) {
	got, err := Evaluate([]Case{{
		ID: "q", Query: "q", Relevant: map[string]int{"a": 1, "b": 1, "c": 1},
		Retrieved: []string{"a"},
	}}, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !closeTo(got.Metrics.Recall, 1.0/3) || !closeTo(got.Metrics.Precision, 1.0/4) {
		t.Fatalf("unexpected recall/precision: %+v", got.Metrics)
	}
}
