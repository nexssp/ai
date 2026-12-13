package nexssflow

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/llm"
)

func TestPublicCommandCatalogCompilesWithoutExecutingActions(t *testing.T) {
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

	path := filepath.Join("..", "nflows", "ai_public_command_catalog.nflow")
	source, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read public command catalog: %v", err)
	}
	if _, err := runner.Compile(t.Context(), cfg, string(source), path); err != nil {
		t.Fatalf("compile public command catalog: %v", err)
	}
	if builderCalled {
		t.Fatal("provider builder ran while compiling the inert command catalog")
	}
}
