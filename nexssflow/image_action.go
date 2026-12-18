package nexssflow

import (
	"context"
	"strings"

	"github.com/nexssp/kernel/action"
	"github.com/nexssp/kernel/xerr"

	"github.com/nexssp/ai/engine/image"
)

// ImageProviderBuilder lets a host select or construct an image provider for
// one Flow request.
type ImageProviderBuilder func(GlobalOptions, ImageDecl) (image.Provider, error)

// ImageDecl contains per-call image provider selection values.
type ImageDecl struct {
	Provider string
	Model    string
	BaseURL  string
}

// ImageGenerationRequest is the typed input to ai.image.generate.
type ImageGenerationRequest struct {
	Provider       string                `json:"provider,omitempty"`
	Model          string                `json:"model,omitempty"`
	BaseURL        string                `json:"base_url,omitempty"`
	Prompt         string                `json:"prompt"`
	ModelSelection *image.ModelSelection `json:"model_selection,omitempty"`
}

// ImageGenerationResult identifies the selected provider and returns its images.
type ImageGenerationResult struct {
	Provider string        `json:"provider"`
	Model    string        `json:"model,omitempty"`
	Images   []image.Image `json:"images"`
}

func newImageGenerationAction(global GlobalOptions, build ImageProviderBuilder) action.AnyAction {
	return action.New[ImageGenerationRequest, ImageGenerationResult]("ai.image.generate", func(ctx context.Context, request ImageGenerationRequest) (ImageGenerationResult, error) {
		if strings.TrimSpace(request.Prompt) == "" {
			return ImageGenerationResult{}, xerr.Validation("ai.image.generate: prompt is required")
		}
		if request.ModelSelection != nil && strings.TrimSpace(request.ModelSelection.Recipe) == "" {
			return ImageGenerationResult{}, xerr.Validation("ai.image.generate: model_selection.recipe is required")
		}
		if build == nil {
			return ImageGenerationResult{}, xerr.Internal("ai.image.generate: image provider builder is unavailable")
		}
		model := firstNonEmpty(request.Model, global.DefaultModel)
		baseURL := firstNonEmpty(request.BaseURL, global.BaseURL)
		if !isValidBaseURL(baseURL) {
			return ImageGenerationResult{}, xerr.Validation("ai.image.generate: base_url must be an absolute HTTP(S) URL")
		}

		provider, err := build(global, ImageDecl{
			Provider: request.Provider,
			Model:    model,
			BaseURL:  baseURL,
		})
		if err != nil {
			return ImageGenerationResult{}, errorContext("ai.image.generate: configure provider", completionError(err))
		}
		if providerErr := requireImageProvider(provider); providerErr != nil {
			return ImageGenerationResult{}, providerErr
		}

		response, err := provider.Generate(ctx, image.Request{
			Model:          model,
			Prompt:         request.Prompt,
			ModelSelection: request.ModelSelection,
		})
		if err != nil {
			return ImageGenerationResult{}, errorContext("ai.image.generate: provider "+provider.Name()+" failed", completionError(err))
		}
		if validationErr := validateImageResponse(response); validationErr != nil {
			return ImageGenerationResult{}, validationErr
		}
		return ImageGenerationResult{
			Provider: provider.Name(),
			Model:    firstNonEmpty(response.Model, model),
			Images:   response.Images,
		}, nil
	}).Description("Generate images through a host-injected provider").Tag("ai", "image", "generate").Build()
}

func validateImageResponse(response image.Response) error {
	if len(response.Images) == 0 {
		return xerr.Internal("ai.image.generate: provider returned no images")
	}
	for _, img := range response.Images {
		if strings.TrimSpace(img.URL) == "" && strings.TrimSpace(img.Base64) == "" {
			return xerr.Internal("ai.image.generate: provider returned an image without URL or base64 data")
		}
	}
	return nil
}

func unavailableImageProviderBuilder(GlobalOptions, ImageDecl) (image.Provider, error) {
	return nil, xerr.Validation("no image provider builder is configured")
}

func failedImageProviderBuilder(err error) ImageProviderBuilder {
	return func(GlobalOptions, ImageDecl) (image.Provider, error) { return nil, err }
}
