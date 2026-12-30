package nexssflow

import (
	"strings"
	"testing"
	"time"

	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/llm"
)

func TestNamedLLMRoutesBindVisibleSchemas(t *testing.T) {
	t.Setenv("SCENE_ROUTE_KEY", "scene-test-key")
	t.Setenv("REVIEW_ROUTE_KEY", "review-test-key")

	sceneProvider := &schemaCapableFakeProvider{fakeProvider: &fakeProvider{
		response: llm.Response{Content: `{"name":"scene"}`},
	}}
	reviewProvider := &schemaCapableFakeProvider{fakeProvider: &fakeProvider{
		response: llm.Response{Content: `{"summary":"reviewed"}`},
	}}
	providers := map[string]*schemaCapableFakeProvider{
		"openai":   sceneProvider,
		"deepseek": reviewProvider,
	}
	routeOptions := make(map[string]GlobalOptions, len(providers))
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{
		Provider:     "fallback-provider",
		DefaultModel: "fallback-model",
	}, func(global GlobalOptions, _ LLMDecl) (llm.Provider, error) {
		routeOptions[global.Provider] = global
		return providers[global.Provider], nil
	})
	if err != nil {
		t.Fatalf("create AI bundle: %v", err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}

	source := `@llm scene {
  provider: "openai"
  model: "scene-model"
  api_key_env: "SCENE_ROUTE_KEY"
  base_url: "https://scene.example/v1"
  timeout: "23s"
}
@llm reviewer {
  provider: "deepseek"
  model: "review-model"
  api_key_env: "REVIEW_ROUTE_KEY"
  timeout: "29s"
}
@schema SceneResult {
  Name! string
}
@schema ReviewResult {
  Summary! string
}
@pipeline generate
  llm.scene(user: "Describe a compact scene.", schema: "SceneResult", max_tokens: 32)
  -> llm.reviewer(user: "Review a compact scene.", schema: "ReviewResult", max_tokens: 32)
@end
pipeline.generate`
	result, err := runner.Execute(t.Context(), cfg, source, "named-schema-prompts.nflow", map[string]any{})
	if err != nil {
		t.Fatalf("execute schema-bound named routes: %v", err)
	}
	output, ok := result.Output.(PromptResult)
	if !ok || output.Content != `{"summary":"reviewed"}` {
		t.Fatalf("workflow output = %#v, want the reviewer response", result.Output)
	}
	parsed, ok := output.Parsed.(map[string]any)
	if !ok || parsed["summary"] != "reviewed" {
		t.Fatalf("workflow parsed output = %#v, want the validated reviewer object", output.Parsed)
	}

	if sceneProvider.calls != 1 || reviewProvider.calls != 1 {
		t.Fatalf("route calls = scene:%d reviewer:%d, want one each", sceneProvider.calls, reviewProvider.calls)
	}
	if schema := sceneProvider.request.OutputSchema; schema == nil || schema.Properties["name"].Type != "string" {
		t.Fatalf("scene route schema = %+v, want SceneResult", schema)
	}
	if schema := reviewProvider.request.OutputSchema; schema == nil || schema.Properties["summary"].Type != "string" {
		t.Fatalf("review route schema = %+v, want ReviewResult", schema)
	}

	sceneOptions := routeOptions["openai"]
	if sceneOptions.DefaultModel != "scene-model" || sceneOptions.APIKeyEnv != "SCENE_ROUTE_KEY" || sceneOptions.BaseURL != "https://scene.example/v1" || sceneOptions.Timeout != 23*time.Second {
		t.Errorf("scene route options = %+v, want its declared model, key name, endpoint, and timeout", sceneOptions)
	}
	reviewOptions := routeOptions["deepseek"]
	if reviewOptions.DefaultModel != "review-model" || reviewOptions.APIKeyEnv != "REVIEW_ROUTE_KEY" || reviewOptions.Timeout != 29*time.Second {
		t.Errorf("review route options = %+v, want its declared model, key name, and timeout", reviewOptions)
	}
}

func TestNamedLLMPromptValidatesSchemaReferencesAndArgumentsAtCompileTime(t *testing.T) {
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		return &fakeProvider{}, nil
	})
	if err != nil {
		t.Fatalf("create AI bundle: %v", err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}

	base := `@llm structured {
  provider: "openai"
  model: "test-model"
}
@schema Output {
  Value! string
}
@pipeline generate
  %s
@end
pipeline.generate`
	for _, test := range []struct {
		name    string
		call    string
		wantErr string
	}{
		{name: "valid named schema", call: `llm.structured(user: "Return JSON.", schema: "Output")`},
		{name: "unknown schema", call: `llm.structured(user: "Do not dispatch.", schema: "Missing")`, wantErr: `unknown schema "Missing"`},
		{name: "unknown prompt field", call: `llm.structured(user: "Do not dispatch.", schema: "Output", max_toknes: 12)`, wantErr: `unknown prompt field "max_toknes"`},
		{name: "wrong prompt field type", call: `llm.structured(user: "Do not dispatch.", schema: "Output", max_tokens: "many")`, wantErr: `field "max_tokens" must be int, got string`},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := strings.Replace(base, "%s", test.call, 1)
			_, err := runner.Compile(t.Context(), cfg, source, "named-schema-compile.nflow")
			if test.wantErr == "" {
				if err != nil {
					t.Fatalf("compile valid named schema call: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.wantErr) {
				t.Fatalf("compile error = %v, want %q", err, test.wantErr)
			}
		})
	}
}

func TestNamedLLMPromptRejectsUnknownDynamicSchemaBeforeProviderConstruction(t *testing.T) {
	builderCalled := false
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) {
		builderCalled = true
		return &fakeProvider{}, nil
	})
	if err != nil {
		t.Fatalf("create AI bundle: %v", err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	source := `@llm structured {
  provider: "openai"
  model: "test-model"
}
@schema PromptRequest {
  Schema! string
}
@schema Output {
  Value! string
}
@pipeline generate(request: !PromptRequest)
  llm.structured(user: "Do not dispatch.", schema: request.schema)
@end
pipeline.generate`
	_, err = runner.Execute(t.Context(), cfg, source, "named-schema-dynamic.nflow", map[string]any{"schema": "Missing"})
	if err == nil || !strings.Contains(err.Error(), `unknown schema "Missing"`) {
		t.Fatalf("dynamic schema error = %v, want a validation error naming Missing", err)
	}
	if builderCalled {
		t.Fatal("provider builder ran for an unknown dynamic schema")
	}
}
