package nexssflow

import (
	"context"
	"fmt"
	"strings"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
	"github.com/nexssp/ai/evaluation/benchmark"
)

const (
	maxEvaluationBenchmarkCases   = 100
	maxEvaluationBenchmarkTargets = 20
)

type evaluationBenchmarkTarget struct {
	Name     string `json:"name"`
	Provider string `json:"provider,omitempty"`
	Model    string `json:"model,omitempty"`
	BaseURL  string `json:"base_url,omitempty"`
}

type evaluationBenchmarkRequest struct {
	Tests           []evaluation.TestCase       `json:"tests"`
	Targets         []evaluationBenchmarkTarget `json:"targets"`
	CaseWeights     map[string]float64          `json:"case_weights,omitempty"`
	System          string                      `json:"system,omitempty"`
	MaxTokens       int                         `json:"max_tokens,omitempty"`
	Temperature     float64                     `json:"temperature,omitempty"`
	ReasoningEffort llm.ReasoningEffort         `json:"reasoning_effort,omitempty"`
	Baseline        string                      `json:"baseline,omitempty"`
	Candidate       string                      `json:"candidate,omitempty"`
	AllowedDrop     float64                     `json:"allowed_drop,omitempty"`
}

type evaluationBenchmarkResult struct {
	Benchmark  benchmark.Report      `json:"benchmark"`
	Comparison *benchmark.Regression `json:"comparison,omitempty"`
}

// newEvaluationBenchmarkAction runs one suite against multiple provider/model
// targets using the same host-owned provider builder as ai.prompt and ai.eval.run.
func newEvaluationBenchmarkAction(global GlobalOptions, build providerBuilder) action.AnyAction {
	return action.New[evaluationBenchmarkRequest, evaluationBenchmarkResult](
		"ai.eval.benchmark",
		func(ctx context.Context, request evaluationBenchmarkRequest) (evaluationBenchmarkResult, error) {
			if build == nil {
				return evaluationBenchmarkResult{}, xerr.Internal("ai.eval.benchmark: provider builder is unavailable")
			}
			if len(request.Tests) == 0 || len(request.Tests) > maxEvaluationBenchmarkCases {
				return evaluationBenchmarkResult{}, xerr.Validation(fmt.Sprintf(
					"ai.eval.benchmark: tests must contain between 1 and %d cases", maxEvaluationBenchmarkCases))
			}
			if len(request.Targets) == 0 || len(request.Targets) > maxEvaluationBenchmarkTargets {
				return evaluationBenchmarkResult{}, xerr.Validation(fmt.Sprintf(
					"ai.eval.benchmark: targets must contain between 1 and %d entries", maxEvaluationBenchmarkTargets))
			}
			if request.MaxTokens < 0 {
				return evaluationBenchmarkResult{}, xerr.Validation("ai.eval.benchmark: max_tokens cannot be negative")
			}
			if (strings.TrimSpace(request.Baseline) == "") != (strings.TrimSpace(request.Candidate) == "") {
				return evaluationBenchmarkResult{}, xerr.Validation("ai.eval.benchmark: baseline and candidate must be supplied together")
			}
			placeholders := make([]evaluation.CaseResult, len(request.Tests))
			for i, test := range request.Tests {
				if strings.TrimSpace(test.Prompt) == "" {
					return evaluationBenchmarkResult{}, xerr.Validation(fmt.Sprintf(
						"ai.eval.benchmark: test %q has an empty prompt", test.ID))
				}
				placeholders[i] = evaluation.CaseResult{ID: test.ID}
			}
			if _, err := evaluation.Evaluate(request.Tests, placeholders); err != nil {
				return evaluationBenchmarkResult{}, xerr.Validation("ai.eval.benchmark: invalid test suite", err)
			}

			targetByName := make(map[string]evaluationBenchmarkTarget, len(request.Targets))
			targets := make([]benchmark.Target, 0, len(request.Targets))
			for _, target := range request.Targets {
				name := strings.TrimSpace(target.Name)
				if name == "" {
					return evaluationBenchmarkResult{}, xerr.Validation("ai.eval.benchmark: every target requires a name")
				}
				if _, exists := targetByName[name]; exists {
					return evaluationBenchmarkResult{}, xerr.Validation(fmt.Sprintf("ai.eval.benchmark: duplicate target %q", name))
				}
				target.Name = name
				targetByName[name] = target
				targets = append(targets, benchmark.Target{Name: name})
			}

			runner := evaluationBenchmarkRunner{
				global: global, build: build, targets: targetByName,
				system: request.System, maxTokens: request.MaxTokens,
				temperature: request.Temperature, reasoning: request.ReasoningEffort,
			}
			report, err := benchmark.Run(ctx, runner, request.Tests, benchmark.Config{
				Targets: targets, CaseWeights: request.CaseWeights,
			})
			if err != nil {
				return evaluationBenchmarkResult{}, xerr.From(err)
			}
			out := evaluationBenchmarkResult{Benchmark: report}
			if request.Baseline != "" {
				comparison, cmpErr := benchmark.Compare(report, request.Baseline, request.Candidate, request.AllowedDrop)
				if cmpErr != nil {
					return evaluationBenchmarkResult{}, xerr.Validation("ai.eval.benchmark: compare baseline and candidate", cmpErr)
				}
				out.Comparison = &comparison
			}
			return out, nil
		},
	).Description("Run the same deterministic evaluation suite against multiple configured provider/model targets, calculate weighted scores, and optionally detect baseline regressions").Tag("ai", "evaluation", "benchmark").Build()
}

type evaluationBenchmarkRunner struct {
	global      GlobalOptions
	build       providerBuilder
	targets     map[string]evaluationBenchmarkTarget
	system      string
	maxTokens   int
	temperature float64
	reasoning   llm.ReasoningEffort
}

func (r evaluationBenchmarkRunner) Run(ctx context.Context, targetName string, tests []evaluation.TestCase) ([]evaluation.CaseResult, error) {
	results, _, err := r.RunWithUsage(ctx, targetName, tests)
	return results, err
}

func (r evaluationBenchmarkRunner) RunWithUsage(ctx context.Context, targetName string, tests []evaluation.TestCase) ([]evaluation.CaseResult, benchmark.Usage, error) {
	target, ok := r.targets[targetName]
	if !ok {
		return nil, benchmark.Usage{}, fmt.Errorf("unknown benchmark target %q", targetName)
	}
	provider, err := r.build(r.global, LLMDecl{
		Provider: target.Provider, Model: target.Model, BaseURL: target.BaseURL,
	})
	if err != nil {
		return nil, benchmark.Usage{}, fmt.Errorf("configure target %q: %w", targetName, err)
	}
	if err := requireProvider(provider); err != nil {
		return nil, benchmark.Usage{}, fmt.Errorf("configure target %q: %w", targetName, err)
	}
	usage := benchmark.Usage{Provider: provider.Name(), Model: target.Model}
	results := make([]evaluation.CaseResult, 0, len(tests))
	for _, test := range tests {
		if err := ctx.Err(); err != nil {
			return nil, benchmark.Usage{}, err
		}
		messages := make([]llm.Message, 0, 2)
		if strings.TrimSpace(r.system) != "" {
			messages = append(messages, llm.Message{Role: llm.RoleSystem, Content: r.system})
		}
		messages = append(messages, llm.Message{Role: llm.RoleUser, Content: test.Prompt})
		response, completeErr := provider.Complete(ctx, llm.Request{
			Model: target.Model, Messages: messages, MaxTokens: r.maxTokens,
			Temperature: r.temperature, ReasoningEffort: r.reasoning,
		})
		if completeErr != nil {
			return nil, benchmark.Usage{}, fmt.Errorf("target %q test %q: %w", targetName, test.ID, completionError(completeErr))
		}
		if response.Model != "" {
			usage.Model = response.Model
		}
		usage.PromptTokens += response.PromptTokens
		usage.CompletionTokens += response.CompTokens
		results = append(results, evaluation.CaseResult{ID: test.ID, Output: response.Content, ExitCode: 0})
	}
	return results, usage, nil
}
