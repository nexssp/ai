package nexssflow

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/image"
	"github.com/nexssp/ai/engine/llm"
)

type fakeImageProvider struct {
	name     string
	response image.Response
	requests []image.Request
	err      error
}

func (p *fakeImageProvider) Name() string { return p.name }

func (p *fakeImageProvider) Generate(_ context.Context, request image.Request) (image.Response, error) {
	p.requests = append(p.requests, request)
	if p.err != nil {
		return image.Response{}, p.err
	}
	response := p.response
	if response.Model == "" {
		response.Model = request.Model
	}
	return response, nil
}

type nilFakeImageProvider struct{ *fakeImageProvider }

func TestImageProviderBuilderSwitchesProvidersThroughFlow(t *testing.T) {
	providers := map[string]*fakeImageProvider{
		"fake-one": {name: "fake-one", response: image.Response{Images: []image.Image{{URL: "fake://one/image"}}}},
		"fake-two": {name: "fake-two", response: image.Response{Images: []image.Image{{Base64: "ZmFrZQ==", MIMEType: "image/png"}}}},
	}
	declarations := make(map[string]ImageDecl, len(providers))
	const defaultModel = "configured-image-model"
	bundle, err := NewBundleWithProviderBuilders(
		GlobalOptions{DefaultModel: defaultModel},
		func(GlobalOptions, LLMDecl) (llm.Provider, error) { return &fakeProvider{}, nil },
		func(_ GlobalOptions, declaration ImageDecl) (image.Provider, error) {
			provider := providers[declaration.Provider]
			if provider == nil {
				t.Fatalf("unexpected image provider %q", declaration.Provider)
			}
			declarations[declaration.Provider] = declaration
			return provider, nil
		},
	)
	if err != nil {
		t.Fatalf("create bundle: %v", err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}

	for _, test := range []struct {
		provider  string
		model     string
		wantModel string
		baseURL   string
		prompt    string
	}{
		{provider: "fake-one", model: "image-model-one", wantModel: "image-model-one", baseURL: "https://one.example", prompt: "First image"},
		{provider: "fake-two", model: "", wantModel: defaultModel, baseURL: "https://two.example", prompt: "Second image"},
	} {
		source := fmt.Sprintf(`{provider: %q, model: %q, base_url: %q, prompt: %q} -> ai.image.generate`, test.provider, test.model, test.baseURL, test.prompt)
		execution, err := runner.Execute(t.Context(), cfg, source, "image-provider-switch.nflow", nil)
		if err != nil {
			t.Fatalf("execute %s: %v", test.provider, err)
		}
		result, ok := execution.Output.(ImageGenerationResult)
		if !ok {
			t.Fatalf("output type = %T, want ImageGenerationResult", execution.Output)
		}
		if result.Provider != test.provider || result.Model != test.wantModel || len(result.Images) != 1 {
			t.Fatalf("output = %+v, want provider %q, model %q, and one image", result, test.provider, test.wantModel)
		}
		if declarations[test.provider] != (ImageDecl{Provider: test.provider, Model: test.wantModel, BaseURL: test.baseURL}) {
			t.Fatalf("provider declaration = %+v, want provider/model/base URL from Flow", declarations[test.provider])
		}
		provider := providers[test.provider]
		if len(provider.requests) != 1 || provider.requests[0] != (image.Request{Model: test.wantModel, Prompt: test.prompt}) {
			t.Fatalf("%s requests = %+v, want one request for model %q and prompt %q", test.provider, provider.requests, test.wantModel, test.prompt)
		}
		wantImage := provider.response.Images[0]
		if result.Images[0] != wantImage {
			t.Fatalf("returned image = %+v, want provider payload %+v", result.Images[0], wantImage)
		}
	}

	if providers["fake-one"].requests[0].Model == providers["fake-two"].requests[0].Model {
		t.Fatal("provider switch reused the same model selection")
	}
	if providers["fake-one"].response.Images[0].URL != "fake://one/image" || providers["fake-two"].response.Images[0].Base64 != "ZmFrZQ==" {
		t.Fatal("Flow result did not preserve each provider's distinct image representation")
	}
}

func TestHostServicesCanInjectImageBuilder(t *testing.T) {
	var got ImageDecl
	bundle, err := NewBundleWithHostServices(
		GlobalOptions{},
		func(GlobalOptions, LLMDecl) (llm.Provider, error) { return &fakeProvider{}, nil },
		HostServices{ImageBuilder: func(_ GlobalOptions, declaration ImageDecl) (image.Provider, error) {
			got = declaration
			return &fakeImageProvider{name: "host-image", response: image.Response{Images: []image.Image{{URL: "fake://host/image"}}}}, nil
		}},
	)
	if err != nil {
		t.Fatalf("create bundle: %v", err)
	}
	cfg, err := runner.BuildConfig(append(native.Bundles(), bundle))
	if err != nil {
		t.Fatalf("BuildConfig: %v", err)
	}
	source := `{provider: "host-image", model: "host-model", prompt: "Host builder"} -> ai.image.generate`
	if _, err := runner.Execute(t.Context(), cfg, source, "image-host-services.nflow", nil); err != nil {
		t.Fatalf("execute image action: %v", err)
	}
	if got != (ImageDecl{Provider: "host-image", Model: "host-model"}) {
		t.Fatalf("image declaration = %+v, want provider/model from Flow", got)
	}
}

func TestNewBundleWithProviderBuildersRequiresBothBuilders(t *testing.T) {
	textBuilder := func(GlobalOptions, LLMDecl) (llm.Provider, error) { return &fakeProvider{}, nil }
	imageBuilder := func(GlobalOptions, ImageDecl) (image.Provider, error) {
		return &fakeImageProvider{name: "fake"}, nil
	}
	for _, test := range []struct {
		name         string
		textBuilder  providerBuilder
		imageBuilder ImageProviderBuilder
	}{
		{name: "nil text builder", imageBuilder: imageBuilder},
		{name: "nil image builder", textBuilder: textBuilder},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := NewBundleWithProviderBuilders(GlobalOptions{}, test.textBuilder, test.imageBuilder); err == nil {
				t.Fatal("constructor succeeded without a required provider builder")
			}
		})
	}
}

func TestImageGenerationRejectsBlankPromptBeforeBuildingProvider(t *testing.T) {
	builds := 0
	action := newImageGenerationAction(GlobalOptions{}, func(GlobalOptions, ImageDecl) (image.Provider, error) {
		builds++
		return &fakeImageProvider{name: "unused"}, nil
	})
	_, err := action.DoAny(t.Context(), ImageGenerationRequest{Prompt: " \t\n"})
	requireKind(t, err, xerr.KindValidation)
	if builds != 0 {
		t.Fatalf("provider builder called %d times for a blank prompt, want zero", builds)
	}
}

func TestImageGenerationValidatesEffectiveBaseURLBeforeBuildingProvider(t *testing.T) {
	for _, baseURL := range []string{"not-a-url", "ftp://images.example", "https:///missing-host"} {
		t.Run(baseURL, func(t *testing.T) {
			builds := 0
			action := newImageGenerationAction(GlobalOptions{}, func(GlobalOptions, ImageDecl) (image.Provider, error) {
				builds++
				return &fakeImageProvider{name: "unused"}, nil
			})
			_, err := action.DoAny(t.Context(), ImageGenerationRequest{Prompt: "A test image", BaseURL: baseURL})
			requireKind(t, err, xerr.KindValidation)
			if builds != 0 {
				t.Fatalf("provider builder called %d times for invalid base URL, want zero", builds)
			}
		})
	}
}

func TestImageGenerationBuilderAndProviderFailurePaths(t *testing.T) {
	request := ImageGenerationRequest{Prompt: "A test image"}
	builderFailure := xerr.Validation("bad image provider configuration")
	var typedNil *nilFakeImageProvider
	cases := []struct {
		name    string
		builder ImageProviderBuilder
		want    xerr.Kind
	}{
		{name: "nil builder", want: xerr.KindInternal},
		{name: "builder error", builder: func(GlobalOptions, ImageDecl) (image.Provider, error) { return nil, builderFailure }, want: xerr.KindValidation},
		{name: "nil provider", builder: func(GlobalOptions, ImageDecl) (image.Provider, error) { return nil, nil }, want: xerr.KindInternal},
		{name: "typed nil provider", builder: func(GlobalOptions, ImageDecl) (image.Provider, error) { return typedNil, nil }, want: xerr.KindInternal},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			_, err := newImageGenerationAction(GlobalOptions{}, test.builder).DoAny(t.Context(), request)
			requireKind(t, err, test.want)
			if test.name == "builder error" && !errors.Is(err, builderFailure) {
				t.Fatalf("builder error cause was lost: %v", err)
			}
		})
	}

	providerFailure := errors.New("image API failed")
	provider := &fakeImageProvider{name: "fake", err: providerFailure}
	_, err := newImageGenerationAction(GlobalOptions{}, func(GlobalOptions, ImageDecl) (image.Provider, error) { return provider, nil }).DoAny(t.Context(), request)
	requireKind(t, err, xerr.KindInternal)
	if !errors.Is(err, providerFailure) {
		t.Fatalf("provider error cause was lost: %v", err)
	}
}

func TestImageGenerationRejectsEmptyOrIncompleteProviderResponses(t *testing.T) {
	for _, test := range []struct {
		name     string
		response image.Response
	}{
		{name: "no images", response: image.Response{}},
		{name: "image without payload", response: image.Response{Images: []image.Image{{MIMEType: "image/png"}}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			provider := &fakeImageProvider{name: "fake", response: test.response}
			_, err := newImageGenerationAction(GlobalOptions{}, func(GlobalOptions, ImageDecl) (image.Provider, error) { return provider, nil }).DoAny(t.Context(), ImageGenerationRequest{Prompt: "A test image"})
			requireKind(t, err, xerr.KindInternal)
		})
	}
}

func TestImageGenerationWithoutBuilderFailsClearly(t *testing.T) {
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
	_, err = runner.Execute(t.Context(), cfg, "ai.image.generate", "image-unconfigured.nflow", map[string]any{"prompt": "A test image"})
	appErr, ok := errors.AsType[*xerr.AppError](err)
	if !ok || appErr.Kind != xerr.KindValidation || appErr.Message != "ai.image.generate: configure provider: no image provider builder is configured" {
		t.Fatalf("unconfigured image action error = %v, want a clear configuration validation error", err)
	}
}
