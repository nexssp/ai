package nexssflow

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"strings"
	"time"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
	"github.com/nexssp/ai/evaluation"
)

// evaluationRunRequest asks one configured provider/model to answer every
// prompt in a fixed evaluation suite. Scoring remains in package evaluation.
type evaluationRunRequest struct {
	Tests           []evaluation.TestCase `json:"tests"`
	Provider        string                `json:"provider,omitempty"`
	Model           string                `json:"model,omitempty"`
	BaseURL         string                `json:"base_url,omitempty"`
	System          string                `json:"system,omitempty"`
	MaxTokens       int                   `json:"max_tokens,omitempty"`
	Temperature     float64               `json:"temperature,omitempty"`
	ReasoningEffort llm.ReasoningEffort   `json:"reasoning_effort,omitempty"`
	Suite           string                `json:"suite,omitempty"`
	SaveHistory     bool                  `json:"save_history,omitempty"`
	RunID           string                `json:"run_id,omitempty"`
}

// EvaluationRunResult preserves raw outputs alongside the deterministic
// report. RunID and Saved are populated when save_history is requested.
type EvaluationRunResult struct {
	Provider         string                  `json:"provider"`
	Model            string                  `json:"model,omitempty"`
	Results          []evaluation.CaseResult `json:"results"`
	Report           evaluation.Report       `json:"report"`
	PromptTokens     int                     `json:"prompt_tokens"`
	CompletionTokens int                     `json:"completion_tokens"`
	TotalTokens      int                     `json:"total_tokens"`
	RunID            string                  `json:"run_id,omitempty"`
	Saved            bool                    `json:"saved,omitempty"`
}

const maxEvaluationRunCases = 100

// newEvaluationRunAction is kept as a compatibility wrapper for callers that
// construct the action directly without host-owned persistence.
func newEvaluationRunAction(global GlobalOptions, build providerBuilder) action.AnyAction {
	return newEvaluationRunActionWithStore(global, build, nil)
}

// newEvaluationRunActionWithStore optionally persists completed runs through
// the store selected by the host. NFlow inputs never select a path or backend.
func newEvaluationRunActionWithStore(global GlobalOptions, build providerBuilder, store evaluation.Store) action.AnyAction {
	return action.New[evaluationRunRequest, EvaluationRunResult]("ai.eval.run", func(ctx context.Context, request evaluationRunRequest) (EvaluationRunResult, error) {
		if err := validateEvaluationRunRequest(request, store); err != nil {
			return EvaluationRunResult{}, err
		}
		out, err := executeEvaluationSuite(ctx, global, build, request)
		if err != nil {
			return EvaluationRunResult{}, err
		}
		if request.SaveHistory {
			out, err = persistEvaluationRun(ctx, store, request, out)
			if err != nil {
				return EvaluationRunResult{}, err
			}
		}
		return out, nil
	}).Description("Run a fixed prompt suite against one configured model, preserve raw outputs and usage, apply deterministic checks, and optionally save the run to host-configured history").Tag("ai", "evaluation", "run").Build()
}

// validateEvaluationRunRequest checks the suite and persistence knobs before any
// provider is built. Validation is fail-closed: no billable call is made for an
// invalid request.
func validateEvaluationRunRequest(request evaluationRunRequest, store evaluation.Store) error {
	if len(request.Tests) == 0 {
		return xerr.Validation("ai.eval.run: test suite is empty")
	}
	if len(request.Tests) > maxEvaluationRunCases {
		return xerr.Validation(fmt.Sprintf("ai.eval.run: test suite exceeds the %d-case limit", maxEvaluationRunCases))
	}
	if request.MaxTokens < 0 {
		return xerr.Validation("ai.eval.run: max_tokens cannot be negative")
	}
	if request.SaveHistory && store == nil {
		return xerr.Validation("ai.eval.run: save_history requires a host-configured evaluation store")
	}

	placeholders := make([]evaluation.CaseResult, len(request.Tests))
	for i, test := range request.Tests {
		if strings.TrimSpace(test.Prompt) == "" {
			return xerr.Validation(fmt.Sprintf("ai.eval.run: test %q has an empty prompt", test.ID))
		}
		placeholders[i] = evaluation.CaseResult{ID: test.ID}
	}
	if _, err := evaluation.Evaluate(request.Tests, placeholders); err != nil {
		return xerr.Validation("ai.eval.run: invalid test suite", err)
	}
	return nil
}

// executeEvaluationSuite runs every prompt against the configured provider and
// scores the captured outputs deterministically.
func executeEvaluationSuite(ctx context.Context, global GlobalOptions, build providerBuilder, request evaluationRunRequest) (EvaluationRunResult, error) {
	if build == nil {
		return EvaluationRunResult{}, xerr.Internal("ai.eval.run: provider builder is unavailable")
	}
	provider, err := build(global, LLMDecl{
		Provider: request.Provider,
		Model:    request.Model,
		BaseURL:  request.BaseURL,
	})
	if err != nil {
		return EvaluationRunResult{}, errorContext("ai.eval.run: configure provider", completionError(err))
	}
	if err = requireProvider(provider); err != nil {
		return EvaluationRunResult{}, errorContext("ai.eval.run: configure provider", err)
	}

	out := EvaluationRunResult{
		Provider: provider.Name(),
		Model:    firstNonEmpty(request.Model, global.DefaultModel),
		Results:  make([]evaluation.CaseResult, 0, len(request.Tests)),
	}
	for _, test := range request.Tests {
		messages := make([]llm.Message, 0, 2)
		if strings.TrimSpace(request.System) != "" {
			messages = append(messages, llm.Message{Role: llm.RoleSystem, Content: request.System})
		}
		messages = append(messages, llm.Message{Role: llm.RoleUser, Content: test.Prompt})
		response, completeErr := provider.Complete(ctx, llm.Request{
			Model:           request.Model,
			Messages:        messages,
			MaxTokens:       request.MaxTokens,
			Temperature:     request.Temperature,
			ReasoningEffort: request.ReasoningEffort,
		})
		if completeErr != nil {
			return EvaluationRunResult{}, errorContext(fmt.Sprintf("ai.eval.run: test %q failed", test.ID), completionError(completeErr))
		}
		out.Results = append(out.Results, evaluation.CaseResult{ID: test.ID, Output: response.Content, ExitCode: 0})
		out.PromptTokens += response.PromptTokens
		out.CompletionTokens += response.CompTokens
		if response.Model != "" {
			out.Model = response.Model
		}
	}

	out.TotalTokens = out.PromptTokens + out.CompletionTokens
	out.Report, err = evaluation.Evaluate(request.Tests, out.Results)
	if err != nil {
		return EvaluationRunResult{}, xerr.From(fmt.Errorf("ai.eval.run: score generated outputs: %w", err))
	}
	return out, nil
}

// persistEvaluationRun stores a completed run in the host-configured history
// store. Saving is explicit and fail-closed: a requested save failure is
// returned to the caller.
func persistEvaluationRun(ctx context.Context, store evaluation.Store, request evaluationRunRequest, out EvaluationRunResult) (EvaluationRunResult, error) {
	runID := strings.TrimSpace(request.RunID)
	if runID == "" {
		var err error
		runID, err = newEvaluationRunID()
		if err != nil {
			return EvaluationRunResult{}, xerr.Internal("ai.eval.run: generate history ID", err)
		}
	}
	record := evaluation.RunRecord{
		ID: runID, CreatedAt: time.Now().UTC(), Suite: strings.TrimSpace(request.Suite),
		Provider: out.Provider, Model: out.Model,
		PromptTokens: out.PromptTokens, CompletionTokens: out.CompletionTokens,
		TotalTokens: out.TotalTokens, Results: out.Results, Report: out.Report,
	}
	if err := store.Save(ctx, record); err != nil {
		return EvaluationRunResult{}, xerr.From(fmt.Errorf("ai.eval.run: save evaluation history: %w", err))
	}
	out.RunID = runID
	out.Saved = true
	return out, nil
}

func newEvaluationRunID() (string, error) {
	var raw [16]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	return "run-" + hex.EncodeToString(raw[:]), nil
}
