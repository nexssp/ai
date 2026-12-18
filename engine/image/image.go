package image

import "context"

// Request describes one image generation call. Provider selection belongs to
// the host or adapter that constructs the Provider.
type Request struct {
	Model  string `json:"model,omitempty"`
	Prompt string `json:"prompt"`
}

// Image is one provider-generated image, represented as either a URL or
// base64-encoded data. MIMEType is useful when Base64 is populated.
type Image struct {
	URL      string `json:"url,omitempty"`
	Base64   string `json:"base64,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
}

// Response is the provider result for one image generation request.
type Response struct {
	Model  string  `json:"model,omitempty"`
	Images []Image `json:"images"`
}

// Provider is the host-injectable boundary for image generation.
type Provider interface {
	Name() string
	Generate(ctx context.Context, req Request) (Response, error)
}
