package nexssflow

import (
	"context"
	"fmt"
	"reflect"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/llm"
)

const schemaPromptActionName = "ai.prompt.schema"

type flowSchemaPromptRequest struct {
	Schema             string                    `json:"schema"`
	CandidateID        string                    `json:"candidate_id,omitempty"`
	AttemptID          string                    `json:"attempt_id,omitempty"`
	RateCardID         string                    `json:"rate_card_id,omitempty"`
	ExpectedCurrency   *string                   `json:"expected_currency,omitempty"`
	PromptTokens       int                       `json:"prompt_tokens,omitempty"`
	CachedPromptTokens int                       `json:"cached_prompt_tokens,omitempty"`
	CompletionTokens   int                       `json:"completion_tokens,omitempty"`
	Context            flowJSONObject            `json:"context,omitempty"`
	Messages           []llm.Message             `json:"messages,omitempty"`
	User               string                    `json:"user,omitempty"`
	System             string                    `json:"system,omitempty"`
	Tools              []llm.ToolSpec            `json:"tools,omitempty"`
	ToolChoice         llm.ToolChoice            `json:"tool_choice,omitempty"`
	Provider           string                    `json:"provider,omitempty"`
	Model              string                    `json:"model,omitempty"`
	BaseURL            string                    `json:"base_url,omitempty"`
	MaxTokens          int                       `json:"max_tokens,omitempty"`
	Temperature        *float64                  `json:"temperature,omitempty"`
	JSONMode           bool                      `json:"json_mode,omitempty"`
	Stream             bool                      `json:"stream,omitempty"`
	OutputSchema       flowJSONObject            `json:"output_schema,omitempty"`
	OutputSchemaMode   llm.SchemaMode            `json:"output_schema_mode,omitempty"`
	ReasoningEffort    llm.ReasoningEffort       `json:"reasoning_effort,omitempty"`
	Fallback           *flowCandidateAttemptPlan `json:"fallback,omitempty"`
}

func (request flowSchemaPromptRequest) promptRequest() flowPromptRequest {
	return flowPromptRequest{
		CandidateID:        request.CandidateID,
		AttemptID:          request.AttemptID,
		RateCardID:         request.RateCardID,
		ExpectedCurrency:   request.ExpectedCurrency,
		PromptTokens:       request.PromptTokens,
		CachedPromptTokens: request.CachedPromptTokens,
		CompletionTokens:   request.CompletionTokens,
		Context:            request.Context,
		Messages:           request.Messages,
		User:               request.User,
		System:             request.System,
		Tools:              request.Tools,
		ToolChoice:         request.ToolChoice,
		Provider:           request.Provider,
		Model:              request.Model,
		BaseURL:            request.BaseURL,
		MaxTokens:          request.MaxTokens,
		Temperature:        request.Temperature,
		JSONMode:           request.JSONMode,
		Stream:             request.Stream,
		OutputSchema:       request.OutputSchema,
		OutputSchemaMode:   request.OutputSchemaMode,
		ReasoningEffort:    request.ReasoningEffort,
		Fallback:           request.Fallback,
	}
}

func newSchemaPromptAction(global GlobalOptions, build providerBuilder, contracts map[string]llm.JSONSchema) action.AnyAction {
	typed := action.New[flowSchemaPromptRequest, PromptResult](schemaPromptActionName, func(ctx context.Context, input flowSchemaPromptRequest) (PromptResult, error) {
		if input.Schema == "" {
			return PromptResult{}, xerr.Validation("ai.prompt.schema: schema name is required")
		}
		if input.OutputSchema != nil {
			return PromptResult{}, xerr.Validation("ai.prompt.schema: use either schema or output_schema, not both")
		}
		contract, ok := contracts[input.Schema]
		if !ok {
			return PromptResult{}, xerr.Validation(fmt.Sprintf("ai.prompt.schema: unknown schema %q", input.Schema))
		}
		request, err := input.promptRequest().toDomain()
		if err != nil {
			return PromptResult{}, xerr.Validation("ai.prompt.schema: invalid prompt request: " + err.Error())
		}
		request.OutputSchema = &contract
		return runPrompt(ctx, request, global, build, schemaPromptActionName)
	}).Description("Run an LLM prompt with a visible @schema declaration as its output contract").Tag("ai", "prompt", "schema").Build()
	return &strictSchemaPromptAction{AnyAction: typed}
}

type strictSchemaPromptAction struct {
	action.AnyAction
}

func (*strictSchemaPromptAction) IsolateActionInput() bool { return true }

func (wrapped *strictSchemaPromptAction) DoAny(ctx context.Context, input any) (any, error) {
	if err := validateRuntimeSchemaPromptFields(input); err != nil {
		return nil, err
	}
	return wrapped.AnyAction.DoAny(ctx, input)
}

func (wrapped *strictSchemaPromptAction) CloneWithHooks(hooks ...action.AnyHook) action.AnyAction {
	return &strictSchemaPromptAction{AnyAction: wrapped.AnyAction.CloneWithHooks(hooks...)}
}

func validateRuntimeSchemaPromptFields(input any) error {
	value := reflect.ValueOf(input)
	for value.IsValid() && (value.Kind() == reflect.Interface || value.Kind() == reflect.Pointer) {
		if value.IsNil() {
			return nil
		}
		value = value.Elem()
	}
	if !value.IsValid() || value.Kind() != reflect.Map || value.Type().Key().Kind() != reflect.String {
		return nil
	}
	fields := jsonRequestFieldTypes(reflect.TypeFor[flowSchemaPromptRequest]())
	iterator := value.MapRange()
	for iterator.Next() {
		name := iterator.Key().String()
		if _, exists := fields[name]; !exists {
			return xerr.Validation(fmt.Sprintf("ai.prompt.schema: unknown prompt field %q", name))
		}
	}
	return nil
}
