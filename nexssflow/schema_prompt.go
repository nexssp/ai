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
	return newSchemaBoundPromptAction(
		schemaPromptActionName,
		global,
		build,
		contracts,
		true,
		0,
		nil,
		"Run an LLM prompt with a visible @schema declaration as its output contract",
		"ai", "prompt", "schema",
	)
}

func newNamedLLMPromptAction(
	name string,
	global GlobalOptions,
	build providerBuilder,
	contracts map[string]llm.JSONSchema,
	defaultMaxTokens int,
	defaultTemperature *float64,
) action.AnyAction {
	actionName := "llm." + name
	return newSchemaBoundPromptAction(
		actionName,
		global,
		build,
		contracts,
		false,
		defaultMaxTokens,
		defaultTemperature,
		"Run a prompt with the named LLM configuration "+name+" and optionally bind a visible @schema output contract",
		"ai", "llm", name,
	)
}

func newSchemaBoundPromptAction(
	actionName string,
	global GlobalOptions,
	build providerBuilder,
	contracts map[string]llm.JSONSchema,
	requireSchema bool,
	defaultMaxTokens int,
	defaultTemperature *float64,
	description string,
	tags ...string,
) action.AnyAction {
	typed := action.New[flowSchemaPromptRequest, PromptResult](actionName, func(ctx context.Context, input flowSchemaPromptRequest) (PromptResult, error) {
		if requireSchema && input.Schema == "" {
			return PromptResult{}, xerr.Validation(actionName + ": schema name is required")
		}
		if input.Schema != "" && input.OutputSchema != nil {
			return PromptResult{}, xerr.Validation(actionName + ": use either schema or output_schema, not both")
		}
		if input.MaxTokens == 0 && defaultMaxTokens > 0 {
			input.MaxTokens = defaultMaxTokens
		}
		if input.Temperature == nil && defaultTemperature != nil {
			value := *defaultTemperature
			input.Temperature = &value
		}

		request, err := input.promptRequest().toDomain()
		if err != nil {
			return PromptResult{}, xerr.Validation(actionName + ": invalid prompt request: " + err.Error())
		}
		if input.Schema != "" {
			contract, ok := contracts[input.Schema]
			if !ok {
				return PromptResult{}, xerr.Validation(fmt.Sprintf("%s: unknown schema %q", actionName, input.Schema))
			}
			request.OutputSchema = &contract
		}
		return runPrompt(ctx, request, global, build, actionName)
	}).Description(description).Tag(tags...).Build()
	return &strictPromptAction{AnyAction: typed, name: actionName}
}

type strictPromptAction struct {
	action.AnyAction
	name string
}

func (*strictPromptAction) IsolateActionInput() bool { return true }

func (wrapped *strictPromptAction) DoAny(ctx context.Context, input any) (any, error) {
	if err := validateRuntimePromptFields(input, wrapped.name); err != nil {
		return nil, err
	}
	return wrapped.AnyAction.DoAny(ctx, input)
}

func (wrapped *strictPromptAction) CloneWithHooks(hooks ...action.AnyHook) action.AnyAction {
	return &strictPromptAction{AnyAction: wrapped.AnyAction.CloneWithHooks(hooks...), name: wrapped.name}
}

func validateRuntimePromptFields(input any, actionName string) error {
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
			return xerr.Validation(fmt.Sprintf("%s: unknown prompt field %q", actionName, name))
		}
	}
	return nil
}
