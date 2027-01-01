package nexssflow

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/nexssp/flow/compiler"
	"github.com/nexssp/flow/extensions/config"
	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"
	"github.com/nexssp/kernel/xtest/ktest"

	"github.com/nexssp/ai/engine/llm"
)

func TestNamedLLMLoadsOptionsFromConfig(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	configPath := filepath.Join(dir, "occ.json")
	ktest.RequireNoError(t, os.WriteFile(configPath, []byte(`{
		"models": {
			"generator": {
				"provider": "openai-compatible",
				"model": "from-config",
				"base_url": "http://127.0.0.1:8002/v1",
				"api_key_env": "OCC_API_KEY",
				"timeout": "45s",
				"max_tokens": 128,
				"temperature": 0.25
			}
		}
	}`), 0o600))

	source := "@config.load:path=\"" + configPath + "\"\n" +
		"@llm generator from_config \"models.generator\"\n" +
		"@llm reviewer from_config \"models.generator\" {\n" +
		"  model: \"inline-override\"\n" +
		"  timeout: \"10s\"\n" +
		"}\n"

	_, meta, err := compiler.Preprocess(
		context.Background(),
		compiler.NewDirectiveTable(config.ConfigLoadDirective, namedLLMDirective),
		source,
		filepath.Join(dir, "flow.nflow"),
	)
	ktest.RequireNoError(t, err)
	raw, exists := meta[namedLLMMetadataKey]
	ktest.RequireCondition(t, exists, "named LLM metadata missing")
	declarations, ok := raw.([]namedLLMDeclaration)
	ktest.RequireCondition(t, ok, "named LLM metadata has type %T", raw)
	ktest.RequireEqual(t, len(declarations), 2)

	generator := declarations[0]
	ktest.RequireEqual(t, generator.Name, "generator")
	ktest.RequireEqual(t, generator.Provider, "openai-compatible")
	ktest.RequireEqual(t, generator.Model, "from-config")
	ktest.RequireEqual(t, generator.BaseURL, "http://127.0.0.1:8002/v1")
	ktest.RequireEqual(t, generator.APIKeyEnv, "OCC_API_KEY")
	ktest.RequireEqual(t, generator.Timeout.String(), "45s")
	ktest.RequireEqual(t, generator.MaxTokens, 128)
	ktest.RequireCondition(t, generator.Temperature != nil, "temperature default missing")
	ktest.RequireEqual(t, *generator.Temperature, 0.25)

	reviewer := declarations[1]
	ktest.RequireEqual(t, reviewer.Model, "inline-override")
	ktest.RequireEqual(t, reviewer.Timeout.String(), "10s")
	ktest.RequireEqual(t, reviewer.Provider, "openai-compatible")
}

func TestNamedLLMFromConfigRequiresLoadedSection(t *testing.T) {
	t.Parallel()
	tests := []string{
		`@llm generator from_config "models.generator"`,
		"@config.load:path=\"" + filepath.ToSlash(filepath.Join(t.TempDir(), "missing.json")) + "\"\n@llm generator from_config \"models.generator\"",
	}
	for _, source := range tests {
		_, _, err := compiler.Preprocess(
			context.Background(),
			compiler.NewDirectiveTable(config.ConfigLoadDirective, namedLLMDirective),
			source,
			"flow.nflow",
		)
		ktest.RequireNotNil(t, err)
	}
}

func TestNamedLLMFromConfigRoutesThroughMaterializer(t *testing.T) {
	t.Setenv("FROM_CONFIG_KEY", "test-key")
	dir := t.TempDir()
	flowPath := filepath.Join(dir, "flow.nflow")
	source := "@llm generator from_config \"models.generator\"\n" +
		"{ user: \"hello\" } -> llm.generator\n"

	provider := &fakeProvider{}
	providerCalled := false
	var builderGlobal GlobalOptions
	bundle, err := NewBundleWithProviderBuilder(GlobalOptions{}, func(global GlobalOptions, decl LLMDecl) (llm.Provider, error) {
		providerCalled = true
		builderGlobal = global
		return provider, nil
	})
	ktest.RequireNoError(t, err)
	bundle.Alias = "ai"
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	ktest.RequireNoError(t, err)
	cfg.CompileOpts = append(cfg.CompileOpts, compiler.WithConfigMap(map[string]string{
		"models.generator.provider":    "openai-compatible",
		"models.generator.model":       "from-config-model",
		"models.generator.base_url":    "http://127.0.0.1:9999/v1",
		"models.generator.api_key_env": "FROM_CONFIG_KEY",
		"models.generator.timeout":     "45s",
		"models.generator.max_tokens":  "128",
		"models.generator.temperature": "0.25",
	}))
	execution, err := runner.Execute(context.Background(), cfg, source, flowPath, map[string]any{})
	ktest.RequireNoError(t, err)
	result, ok := execution.Output.(PromptResult)
	ktest.RequireCondition(t, ok, "workflow output has type %T, want PromptResult", execution.Output)
	ktest.RequireEqual(t, result.Content, "fake answer")
	ktest.RequireCondition(t, providerCalled, "provider builder was not called")
	ktest.RequireEqual(t, builderGlobal.Provider, "openai-compatible")
	ktest.RequireEqual(t, builderGlobal.DefaultModel, "from-config-model")
	ktest.RequireEqual(t, builderGlobal.BaseURL, "http://127.0.0.1:9999/v1")
	ktest.RequireEqual(t, builderGlobal.APIKeyEnv, "FROM_CONFIG_KEY")
	ktest.RequireEqual(t, builderGlobal.Timeout, 45*time.Second)
	ktest.RequireEqual(t, provider.calls, 1)
	ktest.RequireEqual(t, provider.request.MaxTokens, 128)
	ktest.RequireEqual(t, provider.request.Temperature, 0.25)
}
