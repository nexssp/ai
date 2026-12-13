package nexssflow

import (
	"context"
	"os"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
)

// ProviderBuilder lets a host supply a Provider implementation, such as a
// gateway, to ai.prompt, ai.prompt.schema, ai.team, and ai.rag.answer.
type ProviderBuilder func(GlobalOptions, LLMDecl) (llm.Provider, error)

type providerBuilder = ProviderBuilder

// newPromptAction builds the reusable ai.prompt action.
func newPromptAction(global GlobalOptions) action.AnyAction {
	return newPromptActionWith(global, buildProvider)
}

// newPromptActionWith keeps provider construction injectable for deterministic tests.
func newPromptActionWith(global GlobalOptions, build providerBuilder) *action.BuiltAction[flowPromptRequest, PromptResult] {
	return action.New[flowPromptRequest, PromptResult]("ai.prompt", func(ctx context.Context, flowRequest flowPromptRequest) (PromptResult, error) {
		req, conversionErr := flowRequest.toDomain()
		if conversionErr != nil {
			return PromptResult{}, xerr.Validation("ai.prompt: invalid currency metadata: " + conversionErr.Error())
		}
		return runPrompt(ctx, req, global, build, "ai.prompt")
	}).Description("Run one LLM attempt and return typed content and usage").Tag("ai", "prompt").Build()
}

func runPrompt(ctx context.Context, req PromptRequest, global GlobalOptions, build providerBuilder, actionName string) (PromptResult, error) {
	if err := validatePromptMessages(req); err != nil {
		return PromptResult{}, err
	}
	if req.Stream && req.Model == "" {
		req.Model = firstNonEmpty(global.DefaultModel, os.Getenv("LLM_MODEL"))
	}
	if build == nil {
		return PromptResult{}, xerr.Internal(actionName + ": provider builder is unavailable")
	}
	provider, err := build(global, LLMDecl{
		Provider: req.Provider,
		Model:    req.Model,
		BaseURL:  req.BaseURL,
	})
	if err != nil {
		return PromptResult{}, completionError(err)
	}
	return complete(ctx, provider, req)
}
