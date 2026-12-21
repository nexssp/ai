// Package benchmark provides provider-agnostic multi-target evaluation.
// Provider integration remains the responsibility of the host application.
package benchmark

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/nexssp/ai/evaluation"
)

var (
	ErrNoTargets = errors.New("benchmark: at least one target is required")
	ErrNoRunner  = errors.New("benchmark: runner is required")
)

// Runner executes the supplied cases against one named model/provider target.
// It must return exactly one CaseResult for every supplied test case.
type Runner interface {
	Run(ctx context.Context, target string, tests []evaluation.TestCase) ([]evaluation.CaseResult, error)
}

// Target identifies one provider/model configuration.
type Target struct {
	Name string `json:"name"`
}

// Config defines a reproducible benchmark run.
type Config struct {
	Targets []Target `json:"targets"`
	// CaseWeights optionally overrides the default weight of 1 per case.
	// Values must be finite and greater than zero.
	CaseWeights map[string]float64 `json:"case_weights,omitempty"`
}

// Usage reports provider identity and token accounting for one target run.
type Usage struct {
	Provider         string `json:"provider,omitempty"`
	Model            string `json:"model,omitempty"`
	PromptTokens     int    `json:"prompt_tokens,omitempty"`
	CompletionTokens int    `json:"completion_tokens,omitempty"`
}

// UsageRunner is an optional extension for runners that can report model usage.
type UsageRunner interface {
	RunWithUsage(ctx context.Context, target string, tests []evaluation.TestCase) ([]evaluation.CaseResult, Usage, error)
}

// TargetResult contains raw evaluation output, weighted aggregate score, and
// usage reported by the runner.
type TargetResult struct {
	Target           string                  `json:"target"`
	Provider         string                  `json:"provider,omitempty"`
	Model            string                  `json:"model,omitempty"`
	Results          []evaluation.CaseResult `json:"results"`
	Report           evaluation.Report       `json:"report"`
	WeightedScore    float64                 `json:"weighted_score"`
	WeightTotal      float64                 `json:"weight_total"`
	PromptTokens     int                     `json:"prompt_tokens,omitempty"`
	CompletionTokens int                     `json:"completion_tokens,omitempty"`
	TotalTokens      int                     `json:"total_tokens,omitempty"`
}

// Report is a complete multi-target benchmark result.
type Report struct {
	Targets []TargetResult `json:"targets"`
}

// Regression describes a candidate's weighted score change against a baseline.
type Regression struct {
	Baseline       string  `json:"baseline"`
	Candidate      string  `json:"candidate"`
	BaselineScore  float64 `json:"baseline_score"`
	CandidateScore float64 `json:"candidate_score"`
	Delta          float64 `json:"delta"`
	Regressed      bool    `json:"regressed"`
}

// Run executes each target in input order. It intentionally runs sequentially
// to keep provider load bounded and output ordering deterministic.
func Run(ctx context.Context, runner Runner, tests []evaluation.TestCase, cfg Config) (Report, error) {
	if runner == nil {
		return Report{}, ErrNoRunner
	}
	if len(cfg.Targets) == 0 {
		return Report{}, ErrNoTargets
	}
	if len(tests) == 0 {
		return Report{}, errors.New("benchmark: test suite is empty")
	}
	if err := validateConfig(tests, cfg); err != nil {
		return Report{}, err
	}

	out := Report{Targets: make([]TargetResult, 0, len(cfg.Targets))}
	seen := map[string]bool{}
	for _, target := range cfg.Targets {
		name := strings.TrimSpace(target.Name)
		if name == "" {
			return Report{}, errors.New("benchmark: target name is required")
		}
		if seen[name] {
			return Report{}, fmt.Errorf("benchmark: duplicate target %q", name)
		}
		seen[name] = true
		if err := ctx.Err(); err != nil {
			return Report{}, err
		}

		var results []evaluation.CaseResult
		var usage Usage
		var err error
		if usageRunner, ok := runner.(UsageRunner); ok {
			results, usage, err = usageRunner.RunWithUsage(ctx, name, tests)
		} else {
			results, err = runner.Run(ctx, name, tests)
		}
		if err != nil {
			return Report{}, fmt.Errorf("benchmark: target %q: %w", name, err)
		}
		if usage.PromptTokens < 0 || usage.CompletionTokens < 0 {
			return Report{}, fmt.Errorf("benchmark: target %q returned negative token usage", name)
		}
		report, err := evaluation.Evaluate(tests, results)
		if err != nil {
			return Report{}, fmt.Errorf("benchmark: target %q returned invalid results: %w", name, err)
		}
		score, total, err := weightedScore(tests, report, cfg.CaseWeights)
		if err != nil {
			return Report{}, err
		}
		out.Targets = append(out.Targets, TargetResult{
			Target: name, Provider: usage.Provider, Model: usage.Model,
			Results: results, Report: report,
			WeightedScore: score, WeightTotal: total,
			PromptTokens: usage.PromptTokens, CompletionTokens: usage.CompletionTokens,
			TotalTokens: usage.PromptTokens + usage.CompletionTokens,
		})
	}
	return out, nil
}

// Compare returns a weighted comparison and marks a regression when the
// candidate falls by more than allowedDrop percentage points.
func Compare(report Report, baseline, candidate string, allowedDrop float64) (Regression, error) {
	if math.IsNaN(allowedDrop) || math.IsInf(allowedDrop, 0) || allowedDrop < 0 {
		return Regression{}, errors.New("benchmark: allowed drop must be finite and non-negative")
	}
	b, ok := findTarget(report, baseline)
	if !ok {
		return Regression{}, fmt.Errorf("benchmark: baseline %q not found", baseline)
	}
	c, ok := findTarget(report, candidate)
	if !ok {
		return Regression{}, fmt.Errorf("benchmark: candidate %q not found", candidate)
	}
	delta := c.WeightedScore - b.WeightedScore
	return Regression{
		Baseline: baseline, Candidate: candidate,
		BaselineScore: b.WeightedScore, CandidateScore: c.WeightedScore,
		Delta: delta, Regressed: delta < -allowedDrop,
	}, nil
}

// SortedTargets returns a copy sorted by score descending, then target name.
func SortedTargets(report Report) []TargetResult {
	out := append([]TargetResult(nil), report.Targets...)
	sort.Slice(out, func(i, j int) bool {
		if out[i].WeightedScore == out[j].WeightedScore {
			return out[i].Target < out[j].Target
		}
		return out[i].WeightedScore > out[j].WeightedScore
	})
	return out
}

func weightedScore(tests []evaluation.TestCase, report evaluation.Report, weights map[string]float64) (score, total float64, err error) {
	passed := make(map[string]bool, len(report.Cases))
	for _, c := range report.Cases {
		passed[c.ID] = c.Passed
	}
	var earned float64
	for _, test := range tests {
		w := weights[test.ID]
		if w == 0 {
			w = 1
		}
		total += w
		if passed[test.ID] {
			earned += w
		}
	}
	if total <= 0 {
		return 0, 0, errors.New("benchmark: total case weight must be positive")
	}
	return earned / total * 100, total, nil
}

func validateConfig(tests []evaluation.TestCase, cfg Config) error {
	known := make(map[string]bool, len(tests))
	for _, test := range tests {
		known[test.ID] = true
	}
	for id, weight := range cfg.CaseWeights {
		if !known[id] {
			return fmt.Errorf("benchmark: weight references unknown case %q", id)
		}
		if math.IsNaN(weight) || math.IsInf(weight, 0) || weight <= 0 {
			return fmt.Errorf("benchmark: weight for case %q must be finite and greater than zero", id)
		}
	}
	return nil
}

func findTarget(report Report, name string) (TargetResult, bool) {
	for i := range report.Targets {
		if report.Targets[i].Target == name {
			return report.Targets[i], true
		}
	}
	return TargetResult{}, false
}
