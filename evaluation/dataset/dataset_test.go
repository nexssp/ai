package dataset

import (
	"bytes"
	"strings"
	"testing"

	"github.com/nexssp/ai/evaluation"
)

func sample() Suite {
	return Suite{ID: "smoke", Name: "Smoke tests", Tests: []evaluation.TestCase{
		{ID: "hello", Prompt: "Say hello", Checks: []evaluation.Check{{Type: evaluation.CheckContains, Value: "hello"}}},
		{ID: "json", Prompt: "Return JSON", Checks: []evaluation.Check{{Type: evaluation.CheckJSONValid}}},
	}}
}

func TestJSONRoundTrip(t *testing.T) {
	var b bytes.Buffer
	if err := SaveJSON(&b, sample()); err != nil {
		t.Fatal(err)
	}
	got, err := LoadJSON(&b)
	if err != nil {
		t.Fatal(err)
	}
	if got.ID != "smoke" || len(got.Tests) != 2 {
		t.Fatalf("unexpected suite: %#v", got)
	}
}

func TestJSONLRoundTrip(t *testing.T) {
	s := sample()
	var b bytes.Buffer
	if err := SaveJSONL(&b, s); err != nil {
		t.Fatal(err)
	}
	got, err := LoadJSONL(&b, s.ID, s.Name, s.Description)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Tests) != len(s.Tests) {
		t.Fatalf("got %d cases", len(got.Tests))
	}
}

func TestRejectsDuplicateIDs(t *testing.T) {
	s := sample()
	s.Tests[1].ID = s.Tests[0].ID
	if err := Validate(s); err == nil {
		t.Fatal("expected duplicate ID error")
	}
}

func TestRejectsUnknownJSONFields(t *testing.T) {
	_, err := LoadJSON(strings.NewReader(`{"id":"x","name":"x","tests":[],"unexpected":true}`))
	if err == nil {
		t.Fatal("expected unknown field error")
	}
}

func TestRejectsOversizedJSONLLine(t *testing.T) {
	input := strings.Repeat("x", MaxLineBytes+1)
	_, err := LoadJSONL(strings.NewReader(input), "x", "x", "")
	if err == nil {
		t.Fatal("expected scanner size error")
	}
}
