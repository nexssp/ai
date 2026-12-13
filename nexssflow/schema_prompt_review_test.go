package nexssflow

import (
	"strings"
	"testing"

	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/llm"
)

func TestPromptSchemaCompileValidatesTypedNamedArguments(t *testing.T) {
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return &fakeProvider{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	declarations := `@schema Output {
  value! string
}
`
	cases := []struct {
		name    string
		args    string
		wantErr string
	}{
		{name: "valid typed fields", args: `schema: "Output", user: "Return an object.", max_tokens: 32, temperature: 0.3, json_mode: true`},
		{name: "schema supplied by argument spread", args: `... .prompt_args`},
		{name: "unknown field", args: `schema: "Output", user: "Return an object.", prompt_typo: "x"`, wantErr: `unknown prompt field "prompt_typo"`},
		{name: "wrong field type", args: `schema: "Output", user: "Return an object.", max_tokens: "many"`, wantErr: `field "max_tokens" must be int, got string`},
		{name: "missing schema", args: `user: "Return an object."`, wantErr: "schema name is required"},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			source := declarations + `@pipeline generate
  ai.prompt.schema(` + test.args + `)
@end
pipeline.generate`
			_, err := runner.Compile(t.Context(), cfg, source, "typed-schema-prompt.nflow")
			if test.wantErr == "" {
				if err != nil {
					t.Fatalf("compile valid typed arguments: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.wantErr) {
				t.Fatalf("compile error = %v, want %q", err, test.wantErr)
			}
		})
	}
}

func TestPromptSchemaRuntimeTypeValidationAndRequireAlias(t *testing.T) {
	provider := &schemaCapableFakeProvider{fakeProvider: &fakeProvider{response: llm.Response{Content: `{"value":"ok"}`}}}
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return provider, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	plainConfig, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	unknownFieldSource := `@schema Output {
  value! string
}
@pipeline generate
  { user: "Do not dispatch.", schema: "Output", max_toknes: 10 } -> ai.prompt.schema
@end
pipeline.generate`
	if _, err := runner.Execute(t.Context(), plainConfig, unknownFieldSource, "dynamic-schema-prompt-unknown-field.nflow", map[string]any{}); err == nil || !strings.Contains(err.Error(), `unknown prompt field "max_toknes"`) {
		t.Fatalf("dynamic unknown field error = %v, want a validation error naming max_toknes", err)
	}
	if provider.calls != 0 {
		t.Fatalf("dynamic unknown field reached provider: calls=%d, want 0", provider.calls)
	}
	invalidTypeSource := `@schema Output {
  value! string
}
@pipeline generate
  { user: "Do not dispatch.", schema: "Output", max_tokens: "many" } -> ai.prompt.schema
@end
pipeline.generate`
	if _, err := runner.Execute(t.Context(), plainConfig, invalidTypeSource, "dynamic-schema-prompt-type.nflow", map[string]any{}); err == nil {
		t.Fatal("dynamic schema prompt accepted a string for max_tokens")
	}
	if provider.calls != 0 {
		t.Fatalf("invalid dynamic field reached provider: calls=%d, want 0", provider.calls)
	}

	bundle.Alias = "custom_ai"
	aliasedConfig, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig with custom alias: %v", err)
	}
	aliasedSource := `@schema Output {
  value! string
}
@pipeline generate
  custom_ai.prompt.schema(schema: "Output", user: input.prompt)
@end
pipeline.generate`
	result, err := runner.Execute(t.Context(), aliasedConfig, aliasedSource, "aliased-schema-prompt.nflow", map[string]any{
		"prompt": "Return an object.",
	})
	if err != nil {
		t.Fatalf("execute schema prompt through custom @require alias: %v", err)
	}
	if got, ok := result.Output.(PromptResult); !ok || got.Content != `{"value":"ok"}` {
		t.Fatalf("aliased schema prompt output = %#v, want validated PromptResult", result.Output)
	}
}

func TestPromptSchemaNamedArgumentsDoNotLeakOuterPipelineInput(t *testing.T) {
	provider := &schemaCapableFakeProvider{fakeProvider: &fakeProvider{
		response: llm.Response{Content: `{"value":"ok"}`},
	}}
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return provider, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	source := `@schema Output {
  value! string
}
@pipeline generate
  ai.prompt.schema(schema: "Output", user: input.prompt)
@end
pipeline.generate`
	result, err := runner.Execute(t.Context(), cfg, source, "schema-prompt-upstream-input.nflow", map[string]any{
		"prompt": "outer pipeline context used as the explicit user prompt",
	})
	if err != nil {
		t.Fatalf("execute schema-bound prompt with non-empty upstream input: %v", err)
	}
	if got, ok := result.Output.(PromptResult); !ok || got.Content != `{"value":"ok"}` {
		t.Fatalf("schema-bound prompt output = %#v, want validated PromptResult", result.Output)
	}
	if provider.calls != 1 {
		t.Fatalf("provider calls = %d, want 1", provider.calls)
	}
	if len(provider.request.Messages) != 1 || provider.request.Messages[0].Role != llm.RoleUser || provider.request.Messages[0].Content != "outer pipeline context used as the explicit user prompt" {
		t.Fatalf("provider messages = %#v, want the outer prompt evaluated as the explicit user field", provider.request.Messages)
	}
}

func TestPromptSchemaArgumentSpreadProvidesSchemaWithoutLeakingOuterInput(t *testing.T) {
	provider := &schemaCapableFakeProvider{fakeProvider: &fakeProvider{
		response: llm.Response{Content: `{"value":"ok"}`},
	}}
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return provider, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	source := `@schema Output {
  value! string
}
@pipeline generate
  ai.prompt.schema(... .prompt_args)
@end
pipeline.generate`
	result, err := runner.Execute(t.Context(), cfg, source, "schema-prompt-argument-spread.nflow", map[string]any{
		"prompt_args": map[string]any{
			"schema": "Output",
			"user":   "Use the spread-provided request arguments.",
		},
		"prompt": "this unrelated outer key must not leak into the strict request",
	})
	if err != nil {
		t.Fatalf("execute schema prompt with a spread-provided schema: %v", err)
	}
	if got, ok := result.Output.(PromptResult); !ok || got.Content != `{"value":"ok"}` {
		t.Fatalf("schema-bound prompt output = %#v, want validated PromptResult", result.Output)
	}
	if provider.calls != 1 {
		t.Fatalf("provider calls = %d, want 1", provider.calls)
	}
	if len(provider.request.Messages) != 1 || provider.request.Messages[0].Role != llm.RoleUser || provider.request.Messages[0].Content != "Use the spread-provided request arguments." {
		t.Fatalf("provider messages = %#v, want only the spread-provided user prompt", provider.request.Messages)
	}
}
