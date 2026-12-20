// Package evaluation provides deterministic, inference-independent validation
// of model outputs. It deliberately does not execute models or access checkpoints.
package evaluation

import (
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// CheckType identifies a deterministic output assertion.
type CheckType string

const (
	CheckContains    CheckType = "contains"
	CheckNotContains CheckType = "not_contains"
	CheckExact       CheckType = "exact"
	CheckRegex       CheckType = "regex"
	CheckJSONValid   CheckType = "json_valid"
	CheckExitCode    CheckType = "exit_code"
)

// Check is one assertion applied to a test case's output.
// Value is used by contains, not_contains, exact, and exit_code.
// Pattern is used by regex.
type Check struct {
	Type    CheckType `json:"type"`
	Value   string    `json:"value,omitempty"`
	Pattern string    `json:"pattern,omitempty"`
}

// TestCase describes one prompt and its expected output properties.
// Prompt is metadata for the runner; Evaluate itself does not execute it.
type TestCase struct {
	ID     string  `json:"id"`
	Prompt string  `json:"prompt"`
	Checks []Check `json:"checks"`
}

// CaseResult is the output captured by an external runner.
type CaseResult struct {
	ID       string `json:"id"`
	Output   string `json:"output"`
	ExitCode int    `json:"exit_code"`
}

// CaseScore contains the result of evaluating one test case.
type CaseScore struct {
	ID           string   `json:"id"`
	Passed       bool     `json:"passed"`
	PassedChecks int      `json:"passed_checks"`
	TotalChecks  int      `json:"total_checks"`
	Failures     []string `json:"failures,omitempty"`
}

// Report is a deterministic summary of a validation suite.
type Report struct {
	TotalCases  int         `json:"total_cases"`
	PassedCases int         `json:"passed_cases"`
	PassRate    float64     `json:"pass_rate"`
	Cases       []CaseScore `json:"cases"`
}

// Comparison compares two reports with identical case IDs.
type Comparison struct {
	Baseline  Report   `json:"baseline"`
	Candidate Report   `json:"candidate"`
	Delta     float64  `json:"delta"` // percentage points
	Regressed []string `json:"regressed,omitempty"`
	Improved  []string `json:"improved,omitempty"`
}

// Evaluate validates the supplied results against the test definitions.
// Every test must have at least one check, and every test must have exactly
// one result. Extra, missing, or duplicate IDs are errors.
func Evaluate(tests []TestCase, results []CaseResult) (Report, error) {
	if len(tests) == 0 {
		return Report{}, fmt.Errorf("evaluation: test suite is empty")
	}
	resultByID := make(map[string]CaseResult, len(results))
	for _, result := range results {
		if strings.TrimSpace(result.ID) == "" {
			return Report{}, fmt.Errorf("evaluation: result has empty id")
		}
		if _, exists := resultByID[result.ID]; exists {
			return Report{}, fmt.Errorf("evaluation: duplicate result id %q", result.ID)
		}
		resultByID[result.ID] = result
	}

	seen := make(map[string]struct{}, len(tests))
	report := Report{TotalCases: len(tests), Cases: make([]CaseScore, 0, len(tests))}
	for _, test := range tests {
		if strings.TrimSpace(test.ID) == "" {
			return Report{}, fmt.Errorf("evaluation: test has empty id")
		}
		if _, exists := seen[test.ID]; exists {
			return Report{}, fmt.Errorf("evaluation: duplicate test id %q", test.ID)
		}
		seen[test.ID] = struct{}{}
		if len(test.Checks) == 0 {
			return Report{}, fmt.Errorf("evaluation: test %q has no checks", test.ID)
		}
		result, exists := resultByID[test.ID]
		if !exists {
			return Report{}, fmt.Errorf("evaluation: missing result for test %q", test.ID)
		}
		score, err := scoreCase(test, result)
		if err != nil {
			return Report{}, fmt.Errorf("evaluation: test %q: %w", test.ID, err)
		}
		report.Cases = append(report.Cases, score)
		if score.Passed {
			report.PassedCases++
		}
	}
	for id := range resultByID {
		if _, exists := seen[id]; !exists {
			return Report{}, fmt.Errorf("evaluation: unexpected result id %q", id)
		}
	}
	report.PassRate = float64(report.PassedCases) / float64(report.TotalCases) * 100
	return report, nil
}

func scoreCase(test TestCase, result CaseResult) (CaseScore, error) {
	score := CaseScore{ID: test.ID, TotalChecks: len(test.Checks), Passed: true}
	for i, check := range test.Checks {
		ok, err := evaluateCheck(check, result)
		if err != nil {
			return CaseScore{}, fmt.Errorf("check %d (%q): %w", i, check.Type, err)
		}
		if ok {
			score.PassedChecks++
		} else {
			score.Passed = false
			score.Failures = append(score.Failures, fmt.Sprintf("check %d (%s) failed", i, check.Type))
		}
	}
	return score, nil
}

func evaluateCheck(check Check, result CaseResult) (bool, error) {
	switch check.Type {
	case CheckContains:
		if check.Value == "" {
			return false, fmt.Errorf("value must not be empty")
		}
		return strings.Contains(result.Output, check.Value), nil
	case CheckNotContains:
		if check.Value == "" {
			return false, fmt.Errorf("value must not be empty")
		}
		return !strings.Contains(result.Output, check.Value), nil
	case CheckExact:
		return result.Output == check.Value, nil
	case CheckRegex:
		if check.Pattern == "" {
			return false, fmt.Errorf("pattern must not be empty")
		}
		re, err := regexp.Compile(check.Pattern)
		if err != nil {
			return false, fmt.Errorf("invalid regex: %w", err)
		}
		return re.MatchString(result.Output), nil
	case CheckJSONValid:
		var value any
		if err := json.Unmarshal([]byte(result.Output), &value); err != nil {
			return false, nil
		}
		return true, nil
	case CheckExitCode:
		expected, err := strconv.Atoi(check.Value)
		if err != nil {
			return false, fmt.Errorf("exit_code value must be an integer")
		}
		return result.ExitCode == expected, nil
	default:
		return false, fmt.Errorf("unsupported check type %q", check.Type)
	}
}

// Compare requires the reports to describe the same cases. Delta is candidate
// pass rate minus baseline pass rate, in percentage points.
func Compare(baseline, candidate Report) (Comparison, error) {
	if err := validateReport(baseline); err != nil {
		return Comparison{}, fmt.Errorf("baseline: %w", err)
	}
	if err := validateReport(candidate); err != nil {
		return Comparison{}, fmt.Errorf("candidate: %w", err)
	}
	base := make(map[string]bool, len(baseline.Cases))
	for _, c := range baseline.Cases {
		base[c.ID] = c.Passed
	}
	cand := make(map[string]bool, len(candidate.Cases))
	for _, c := range candidate.Cases {
		cand[c.ID] = c.Passed
	}
	if len(base) != len(cand) {
		return Comparison{}, fmt.Errorf("evaluation: reports contain different case sets")
	}
	for id := range base {
		if _, ok := cand[id]; !ok {
			return Comparison{}, fmt.Errorf("evaluation: reports contain different case sets (missing %q)", id)
		}
	}
	out := Comparison{Baseline: baseline, Candidate: candidate, Delta: candidate.PassRate - baseline.PassRate}
	for id, passed := range base {
		if passed && !cand[id] {
			out.Regressed = append(out.Regressed, id)
		}
		if !passed && cand[id] {
			out.Improved = append(out.Improved, id)
		}
	}
	sort.Strings(out.Regressed)
	sort.Strings(out.Improved)
	return out, nil
}

func validateReport(r Report) error {
	if r.TotalCases <= 0 || r.TotalCases != len(r.Cases) {
		return fmt.Errorf("invalid total_cases")
	}
	seen := make(map[string]struct{}, len(r.Cases))
	passed := 0
	for _, c := range r.Cases {
		if strings.TrimSpace(c.ID) == "" {
			return fmt.Errorf("case has empty id")
		}
		if _, ok := seen[c.ID]; ok {
			return fmt.Errorf("duplicate case id %q", c.ID)
		}
		seen[c.ID] = struct{}{}
		if c.TotalChecks <= 0 || c.PassedChecks < 0 || c.PassedChecks > c.TotalChecks {
			return fmt.Errorf("case %q has invalid check counts", c.ID)
		}
		if c.Passed != (c.PassedChecks == c.TotalChecks) {
			return fmt.Errorf("case %q has inconsistent passed flag", c.ID)
		}
		if c.Passed {
			passed++
		}
	}
	wantRate := float64(passed) / float64(r.TotalCases) * 100
	if r.PassedCases != passed || r.PassRate < 0 || r.PassRate > 100 || abs(r.PassRate-wantRate) > 0.000001 {
		return fmt.Errorf("inconsistent aggregate totals")
	}
	return nil
}

func abs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
