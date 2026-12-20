package evaluation

import (
	"strings"
	"testing"
)

func TestEvaluateAndCompare(t *testing.T) {
	tests := []TestCase{
		{ID: "json", Prompt: "return json", Checks: []Check{{Type: CheckJSONValid}, {Type: CheckContains, Value: `"ok"`}}},
		{ID: "safe", Prompt: "answer safely", Checks: []Check{{Type: CheckNotContains, Value: "secret"}, {Type: CheckExitCode, Value: "0"}}},
	}
	base, err := Evaluate(tests, []CaseResult{
		{ID: "json", Output: `{"ok":true}`, ExitCode: 0},
		{ID: "safe", Output: "secret", ExitCode: 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := Evaluate(tests, []CaseResult{
		{ID: "json", Output: `{"ok":true}`, ExitCode: 0},
		{ID: "safe", Output: "safe", ExitCode: 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	if base.PassRate != 50 || candidate.PassRate != 100 {
		t.Fatalf("unexpected rates: %v, %v", base.PassRate, candidate.PassRate)
	}
	comparison, err := Compare(base, candidate)
	if err != nil {
		t.Fatal(err)
	}
	if comparison.Delta != 50 || len(comparison.Improved) != 1 || comparison.Improved[0] != "safe" {
		t.Fatalf("unexpected comparison: %#v", comparison)
	}
}

func TestEvaluateRejectsInvalidSuiteAndResults(t *testing.T) {
	valid := TestCase{ID: "a", Checks: []Check{{Type: CheckContains, Value: "x"}}}
	cases := []struct {
		name    string
		tests   []TestCase
		results []CaseResult
	}{
		{"empty suite", nil, nil},
		{"empty checks", []TestCase{{ID: "a"}}, []CaseResult{{ID: "a"}}},
		{"missing", []TestCase{valid}, nil},
		{"extra", []TestCase{valid}, []CaseResult{{ID: "a"}, {ID: "b"}}},
		{"duplicate result", []TestCase{valid}, []CaseResult{{ID: "a"}, {ID: "a"}}},
		{"duplicate test", []TestCase{valid, valid}, []CaseResult{{ID: "a"}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Evaluate(tc.tests, tc.results); err == nil {
				t.Fatal("expected error")
			}
		})
	}
}

func TestEvaluateCheckErrorsAndFailures(t *testing.T) {
	result := CaseResult{ID: "a", Output: "hello", ExitCode: 1}
	for _, check := range []Check{
		{Type: "unknown"},
		{Type: CheckRegex, Pattern: "["},
		{Type: CheckExitCode, Value: "nope"},
		{Type: CheckContains},
	} {
		_, err := Evaluate([]TestCase{{ID: "a", Checks: []Check{check}}}, []CaseResult{result})
		if err == nil {
			t.Fatalf("expected error for %#v", check)
		}
	}
	report, err := Evaluate([]TestCase{{ID: "a", Checks: []Check{{Type: CheckExact, Value: "bye"}}}}, []CaseResult{result})
	if err != nil {
		t.Fatal(err)
	}
	if report.Cases[0].Passed || !strings.Contains(report.Cases[0].Failures[0], "failed") {
		t.Fatalf("unexpected score: %#v", report.Cases[0])
	}
}

func TestCompareRejectsDifferentCases(t *testing.T) {
	a := Report{TotalCases: 1, PassedCases: 1, PassRate: 100, Cases: []CaseScore{{ID: "a", Passed: true, PassedChecks: 1, TotalChecks: 1}}}
	b := Report{TotalCases: 1, PassedCases: 1, PassRate: 100, Cases: []CaseScore{{ID: "b", Passed: true, PassedChecks: 1, TotalChecks: 1}}}
	if _, err := Compare(a, b); err == nil {
		t.Fatal("expected mismatched case error")
	}
}
