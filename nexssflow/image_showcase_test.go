package nexssflow

import (
	"context"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/nexssp/flow/compiler"
	"github.com/nexssp/flow/extensions/require"
	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/image"
	"github.com/nexssp/ai/engine/llm"
)

type imageShowcaseTextProvider struct {
	requests chan<- llm.Request
}

func (p *imageShowcaseTextProvider) Name() string { return "showcase-text" }

func (p *imageShowcaseTextProvider) Complete(_ context.Context, request llm.Request) (llm.Response, error) {
	p.requests <- request
	var system string
	for _, message := range request.Messages {
		if string(message.Role) == "system" {
			system = strings.ToLower(message.Content)
			break
		}
	}

	content := "final prompt: a cinematic red bicycle in a rain-lit workshop"
	switch {
	case strings.Contains(system, "composition director"):
		content = "composition: a red bicycle centered in a small workshop"
	case strings.Contains(system, "color designer"):
		content = "palette: warm copper against deep teal"
	case strings.Contains(system, "lighting director"):
		content = "lighting: soft window light with reflected rain"
	}
	return llm.Response{Content: content, Model: "showcase-text-model"}, nil
}

func (p *imageShowcaseTextProvider) Stream(context.Context, llm.Request) (iter.Seq2[string, error], error) {
	return func(func(string, error) bool) {}, nil
}

func TestCreativeImageBoardNFlowExample(t *testing.T) {
	workflowPath := filepath.Join("..", "nflows", "examples", "creative_image_board.nflow")
	source, err := os.ReadFile(workflowPath)
	if err != nil {
		t.Fatalf("read showcase workflow: %v", err)
	}

	_, meta, err := compiler.Preprocess(
		t.Context(),
		compiler.NewDirectiveTable(require.Directive),
		string(source),
		workflowPath,
	)
	if err != nil {
		t.Fatalf("preprocess showcase workflow: %v", err)
	}
	requirements, err := require.SourceRequirements(meta)
	if err != nil {
		t.Fatalf("parse showcase requirements: %v", err)
	}
	if len(requirements) != 1 || requirements[0].Import != "github.com/nexssp/ai" || requirements[0].Alias != "ai" {
		t.Fatalf("showcase requirements = %+v, want local ai bundle aliased as ai", requirements)
	}

	textRequests := make(chan llm.Request, 4)
	imageDeclarations := make(chan ImageDecl, 1)
	imageProvider := &fakeImageProvider{
		name:     "showcase-image",
		response: image.Response{Images: []image.Image{{URL: "https://images.example/creative-board.png"}}},
	}
	bundle, err := NewBundleWithHostServices(
		GlobalOptions{},
		func(GlobalOptions, LLMDecl) (llm.Provider, error) {
			return &imageShowcaseTextProvider{requests: textRequests}, nil
		},
		HostServices{ImageBuilder: func(_ GlobalOptions, declaration ImageDecl) (image.Provider, error) {
			imageDeclarations <- declaration
			return imageProvider, nil
		}},
	)
	if err != nil {
		t.Fatalf("create host-injected bundle: %v", err)
	}
	bundle.Alias = requirements[0].Alias
	config, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("build Flow config: %v", err)
	}

	brief := "A red bicycle being repaired in a tiny workshop during a rainy evening"
	execution, err := runner.Execute(t.Context(), config, string(source), workflowPath, map[string]any{"brief": brief})
	if err != nil {
		t.Fatalf("execute creative image board: %v", err)
	}
	result, ok := execution.Output.(ImageGenerationResult)
	if !ok {
		t.Fatalf("workflow output = %T, want ImageGenerationResult", execution.Output)
	}
	if result.Provider != "showcase-image" || result.Model != "your-image-model" || len(result.Images) != 1 || result.Images[0].URL != "https://images.example/creative-board.png" {
		t.Fatalf("workflow output = %+v, want the host image provider's URL-backed result", result)
	}

	var synthesisUser string
	var composition, palette, lighting bool
	for range 4 {
		request := <-textRequests
		var system, user string
		for _, message := range request.Messages {
			switch string(message.Role) {
			case "system":
				system = strings.ToLower(message.Content)
			case "user":
				user = message.Content
			}
		}
		switch {
		case strings.Contains(system, "composition director"):
			composition = strings.Contains(user, brief)
		case strings.Contains(system, "color designer"):
			palette = strings.Contains(user, brief)
		case strings.Contains(system, "lighting director"):
			lighting = strings.Contains(user, brief)
		case strings.Contains(system, "lead art director"):
			synthesisUser = user
		}
	}
	if !composition || !palette || !lighting {
		t.Fatalf("parallel specialists did not all receive the brief: composition=%t palette=%t lighting=%t", composition, palette, lighting)
	}
	for _, note := range []string{"composition: a red bicycle", "palette: warm copper", "lighting: soft window light"} {
		if !strings.Contains(strings.ToLower(synthesisUser), note) {
			t.Errorf("synthesis input %q does not contain specialist note %q", synthesisUser, note)
		}
	}

	select {
	case declaration := <-imageDeclarations:
		if declaration != (ImageDecl{Provider: "your-image-provider", Model: "your-image-model"}) {
			t.Fatalf("image provider declaration = %+v, want the workflow's route selections", declaration)
		}
	default:
		t.Fatal("workflow did not configure the host image provider")
	}
	if len(imageProvider.requests) != 1 || imageProvider.requests[0] != (image.Request{
		Model:  "your-image-model",
		Prompt: "final prompt: a cinematic red bicycle in a rain-lit workshop",
	}) {
		t.Fatalf("image requests = %+v, want the synthesized prompt and selected model", imageProvider.requests)
	}
}
