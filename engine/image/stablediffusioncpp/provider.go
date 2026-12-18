// Package stablediffusioncpp adapts stable-diffusion.cpp's native asynchronous
// image-generation API to the provider-neutral image contract.
package stablediffusioncpp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/nexssp/ai/engine/image"
)

const (
	providerName         = "stable-diffusion.cpp"
	generationPath       = "/sdcpp/v1/img_gen"
	jobsPath             = "/sdcpp/v1/jobs/"
	defaultSize          = "512x512"
	defaultOutput        = "png"
	defaultTimeout       = 15 * time.Minute
	defaultPollInterval  = 250 * time.Millisecond
	defaultCancelTimeout = 5 * time.Second
	maxResponseBody      = 64 << 20
	maxDimension         = 8192
	maxSampleSteps       = 1000
	maxTextCFG           = 100
)

// Config controls the stable-diffusion.cpp native server connection. A zero
// Size and OutputFormat use 512x512 PNG. A zero SampleSteps and nil TextCFG
// leave sampling values to the selected recipe or server configuration.
type Config struct {
	BaseURL      string
	APIKey       string
	HTTPClient   *http.Client
	Timeout      time.Duration
	PollInterval time.Duration
	Size         string
	OutputFormat string
	SampleSteps  int
	TextCFG      *float64
}

// Provider implements image.Provider over stable-diffusion.cpp's native async
// job API, including recipe and model-file selection.
type Provider struct {
	baseURL      *url.URL
	apiKey       string
	client       *http.Client
	pollInterval time.Duration
	size         string
	outputFormat string
	sampleSteps  int
	textCFG      *float64
}

// New creates an image provider for a stable-diffusion.cpp server root URL.
// The default client has a 15-minute timeout and does not follow redirects.
func New(config Config) (*Provider, error) {
	baseURL, err := parseBaseURL(config.BaseURL)
	if err != nil {
		return nil, err
	}

	apiKey := strings.TrimSpace(config.APIKey)
	if strings.ContainsAny(apiKey, "\r\n") {
		return nil, errors.New("stable-diffusion.cpp API key contains an invalid line break")
	}

	size := strings.TrimSpace(config.Size)
	if size == "" {
		size = defaultSize
	}
	width, height, err := parseSize(size)
	if err != nil {
		return nil, err
	}
	_ = width
	_ = height

	outputFormat := strings.ToLower(strings.TrimSpace(config.OutputFormat))
	if outputFormat == "" {
		outputFormat = defaultOutput
	}
	if _, ok := mimeType(outputFormat); !ok {
		return nil, errors.New("stable-diffusion.cpp output format must be png, jpeg, or webp")
	}
	if config.SampleSteps < 0 || config.SampleSteps > maxSampleSteps {
		return nil, fmt.Errorf("stable-diffusion.cpp sample steps must be between 0 and %d", maxSampleSteps)
	}

	var textCFG *float64
	if config.TextCFG != nil {
		value := *config.TextCFG
		if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > maxTextCFG {
			return nil, fmt.Errorf("stable-diffusion.cpp text CFG must be between 0 and %d", maxTextCFG)
		}
		textCFG = &value
	}

	pollInterval := config.PollInterval
	if pollInterval < 0 {
		return nil, errors.New("stable-diffusion.cpp poll interval must not be negative")
	}
	if pollInterval == 0 {
		pollInterval = defaultPollInterval
	}

	client := config.HTTPClient
	if client == nil {
		timeout := config.Timeout
		if timeout <= 0 {
			timeout = defaultTimeout
		}
		client = &http.Client{
			Timeout: timeout,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		}
	}

	return &Provider{
		baseURL:      baseURL,
		apiKey:       apiKey,
		client:       client,
		pollInterval: pollInterval,
		size:         size,
		outputFormat: outputFormat,
		sampleSteps:  config.SampleSteps,
		textCFG:      textCFG,
	}, nil
}

// SDTurboConfig follows stable-diffusion.cpp's current SD-Turbo recipe: one
// step, 512x512, and CFG disabled (text CFG 1 in stable-diffusion.cpp).
func SDTurboConfig(baseURL string) Config {
	cfgScale := float64(1)
	return Config{
		BaseURL:      baseURL,
		Size:         defaultSize,
		OutputFormat: defaultOutput,
		SampleSteps:  1,
		TextCFG:      &cfgScale,
	}
}

// Name returns the provider's stable routing name.
func (p *Provider) Name() string { return providerName }

// Generate submits one native image job and waits for its terminal result.
func (p *Provider) Generate(ctx context.Context, req image.Request) (image.Response, error) {
	if ctx == nil {
		return image.Response{}, errors.New("stable-diffusion.cpp request context is required")
	}
	if strings.TrimSpace(req.Prompt) == "" {
		return image.Response{}, errors.New("stable-diffusion.cpp prompt is required")
	}

	width, height, err := parseSize(p.size)
	if err != nil {
		return image.Response{}, err
	}
	payload := generationRequest{
		Prompt:       req.Prompt,
		Width:        width,
		Height:       height,
		OutputFormat: p.outputFormat,
	}
	if p.sampleSteps > 0 || p.textCFG != nil {
		payload.SampleParams = &sampleParameters{}
		if p.sampleSteps > 0 {
			steps := p.sampleSteps
			payload.SampleParams.SampleSteps = &steps
		}
		if p.textCFG != nil {
			guidance := sampleGuidance{TextCFG: p.textCFG}
			payload.SampleParams.Guidance = &guidance
		}
	}
	if req.ModelSelection != nil {
		selection := *req.ModelSelection
		selection.Recipe = strings.TrimSpace(selection.Recipe)
		if selection.Recipe == "" {
			return image.Response{}, errors.New("stable-diffusion.cpp model-selection recipe is required")
		}
		payload.Model = &selection
	}

	encoded, err := json.Marshal(payload)
	if err != nil {
		return image.Response{}, fmt.Errorf("encode stable-diffusion.cpp request: %w", err)
	}
	submittedBody, status, err := p.request(ctx, http.MethodPost, p.endpoint(generationPath), encoded)
	if err != nil {
		return image.Response{}, fmt.Errorf("submit stable-diffusion.cpp image job: %w", err)
	}
	if status < http.StatusOK || status >= http.StatusMultipleChoices {
		return image.Response{}, fmt.Errorf("stable-diffusion.cpp image API returned HTTP %d", status)
	}
	var submitted jobSubmission
	if err := json.Unmarshal(submittedBody, &submitted); err != nil {
		return image.Response{}, fmt.Errorf("decode stable-diffusion.cpp job submission: %w", err)
	}
	if !validJobID(submitted.ID) {
		return image.Response{}, errors.New("stable-diffusion.cpp returned an invalid image job ID")
	}

	return p.awaitJob(ctx, submitted.ID, req.Model)
}

func (p *Provider) awaitJob(ctx context.Context, jobID, model string) (response image.Response, err error) {
	terminal := false
	defer func(ctx context.Context) {
		if terminal {
			return
		}
		if cancelErr := p.cancelJob(ctx, jobID); cancelErr != nil {
			err = errors.Join(err, fmt.Errorf("cancel stable-diffusion.cpp image job: %w", cancelErr))
		}
	}(ctx)

	endpoint := p.endpoint(jobsPath + jobID)
	for {
		body, status, err := p.request(ctx, http.MethodGet, endpoint, nil)
		if err != nil {
			return image.Response{}, fmt.Errorf("poll stable-diffusion.cpp image job: %w", err)
		}
		if status < http.StatusOK || status >= http.StatusMultipleChoices {
			return image.Response{}, fmt.Errorf("stable-diffusion.cpp image-job API returned HTTP %d", status)
		}
		var job jobStatus
		if err := json.Unmarshal(body, &job); err != nil {
			return image.Response{}, fmt.Errorf("decode stable-diffusion.cpp image-job status: %w", err)
		}
		switch job.Status {
		case "completed":
			terminal = true
			return p.responseFromJob(job, model)
		case "failed", "cancelled": //nolint:misspell // Matches the stable-diffusion.cpp wire status.
			terminal = true
			if job.Error != nil && strings.TrimSpace(job.Error.Message) != "" {
				return image.Response{}, fmt.Errorf("stable-diffusion.cpp image job %s (%s): %s", job.Status, job.Error.Code, job.Error.Message)
			}
			return image.Response{}, fmt.Errorf("stable-diffusion.cpp image job %s", job.Status)
		case "queued", "generating":
			if err := wait(ctx, p.pollInterval); err != nil {
				return image.Response{}, err
			}
		default:
			return image.Response{}, fmt.Errorf("stable-diffusion.cpp returned unknown image-job status %q", job.Status)
		}
	}
}

func (p *Provider) cancelJob(ctx context.Context, jobID string) error {
	cancelCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), defaultCancelTimeout)
	defer cancel()

	_, status, err := p.request(cancelCtx, http.MethodPost, p.endpoint(jobsPath+jobID+"/cancel"), nil)
	if err != nil {
		return err
	}
	if status >= http.StatusOK && status < http.StatusMultipleChoices || status == http.StatusNotFound || status == http.StatusGone {
		return nil
	}
	return fmt.Errorf("stable-diffusion.cpp image-job cancellation returned HTTP %d", status)
}

func (p *Provider) responseFromJob(job jobStatus, model string) (image.Response, error) {
	if job.Result == nil || len(job.Result.Images) == 0 {
		return image.Response{}, errors.New("stable-diffusion.cpp completed the image job without images")
	}
	format := strings.ToLower(strings.TrimSpace(job.Result.OutputFormat))
	if format == "" {
		format = p.outputFormat
	}
	contentType, ok := mimeType(format)
	if !ok {
		return image.Response{}, fmt.Errorf("stable-diffusion.cpp returned unsupported output format %q", format)
	}
	images := make([]image.Image, 0, len(job.Result.Images))
	for index, result := range job.Result.Images {
		base64Data := strings.TrimSpace(result.Base64JSON)
		if base64Data == "" {
			return image.Response{}, fmt.Errorf("stable-diffusion.cpp image %d has no base64 data", index+1)
		}
		images = append(images, image.Image{Base64: base64Data, MIMEType: contentType})
	}
	return image.Response{Model: model, Images: images}, nil
}

func (p *Provider) request(ctx context.Context, method, endpoint string, body []byte) (responseBody []byte, statusCode int, err error) {
	var requestBody io.Reader
	if body != nil {
		requestBody = bytes.NewReader(body)
	}
	request, err := http.NewRequestWithContext(ctx, method, endpoint, requestBody)
	if err != nil {
		return nil, 0, fmt.Errorf("build request: %w", err)
	}
	request.Header.Set("Accept", "application/json")
	if body != nil {
		request.Header.Set("Content-Type", "application/json")
	}
	if p.apiKey != "" {
		request.Header.Set("Authorization", "Bearer "+p.apiKey)
	}

	response, err := p.client.Do(request)
	if err != nil {
		return nil, 0, err
	}
	defer response.Body.Close()
	statusCode = response.StatusCode
	responseBody, err = io.ReadAll(io.LimitReader(response.Body, maxResponseBody+1))
	if err != nil {
		return nil, statusCode, fmt.Errorf("read response: %w", err)
	}
	if len(responseBody) > maxResponseBody {
		return nil, statusCode, fmt.Errorf("response exceeded %d bytes", maxResponseBody)
	}
	return responseBody, statusCode, nil
}

func (p *Provider) endpoint(path string) string {
	endpoint := *p.baseURL
	endpoint.Path = strings.TrimRight(endpoint.Path, "/") + path
	endpoint.RawPath = ""
	return endpoint.String()
}

func parseBaseURL(raw string) (*url.URL, error) {
	baseURL, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || !baseURL.IsAbs() || baseURL.Host == "" || baseURL.User != nil || baseURL.RawQuery != "" || baseURL.ForceQuery || baseURL.Fragment != "" || baseURL.Opaque != "" || (baseURL.Scheme != "http" && baseURL.Scheme != "https") {
		return nil, errors.New("stable-diffusion.cpp base URL must be an absolute HTTP(S) server URL without credentials, query, or fragment")
	}
	return baseURL, nil
}

func parseSize(size string) (width, height int, err error) {
	parts := strings.Split(size, "x")
	if len(parts) != 2 {
		return 0, 0, errors.New("stable-diffusion.cpp size must use WIDTHxHEIGHT")
	}
	values := [2]int{}
	for index, part := range parts {
		if part == "" || strings.Trim(part, "0123456789") != "" {
			return 0, 0, errors.New("stable-diffusion.cpp size dimensions must be positive integers")
		}
		dimension, err := strconv.Atoi(part)
		if err != nil || dimension < 1 || dimension > maxDimension {
			return 0, 0, fmt.Errorf("stable-diffusion.cpp size dimensions must be between 1 and %d", maxDimension)
		}
		values[index] = dimension
	}
	return values[0], values[1], nil
}

func validJobID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for _, character := range id {
		switch {
		case character >= 'a' && character <= 'z',
			character >= 'A' && character <= 'Z',
			character >= '0' && character <= '9',
			character == '_', character == '-':
		default:
			return false
		}
	}
	return true
}

func wait(ctx context.Context, duration time.Duration) error {
	timer := time.NewTimer(duration)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func mimeType(format string) (string, bool) {
	switch format {
	case "png":
		return "image/png", true
	case "jpeg":
		return "image/jpeg", true
	case "webp":
		return "image/webp", true
	default:
		return "", false
	}
}

type generationRequest struct {
	Prompt       string                `json:"prompt"`
	Model        *image.ModelSelection `json:"model,omitempty"`
	Width        int                   `json:"width,omitempty"`
	Height       int                   `json:"height,omitempty"`
	OutputFormat string                `json:"output_format,omitempty"`
	SampleParams *sampleParameters     `json:"sample_params,omitempty"`
}

type sampleParameters struct {
	SampleSteps *int            `json:"sample_steps,omitempty"`
	Guidance    *sampleGuidance `json:"guidance,omitempty"`
}

type sampleGuidance struct {
	TextCFG *float64 `json:"txt_cfg,omitempty"`
}

type jobSubmission struct {
	ID string `json:"id"`
}

type jobStatus struct {
	Status string     `json:"status"`
	Result *jobResult `json:"result"`
	Error  *jobError  `json:"error"`
}

type jobResult struct {
	OutputFormat string `json:"output_format"`
	Images       []struct {
		Base64JSON string `json:"b64_json"`
	} `json:"images"`
}

type jobError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}
