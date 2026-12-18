package stablediffusioncpp

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/nexssp/ai/engine/image"
)

func TestGenerateSelectsRecipeAndPollsNativeImageJob(t *testing.T) {
	var got generationRequest
	var gotFields map[string]json.RawMessage
	var pollCount atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == generationPath {
			if r.Method != http.MethodPost {
				t.Errorf("generation method = %s, want POST", r.Method)
			}
			if got := r.Header.Get("Content-Type"); got != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", got)
			}
			if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
				t.Errorf("Authorization = %q, want configured bearer key", got)
			}
			if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
				t.Errorf("decode request: %v", err)
			}
			body, err := json.Marshal(got)
			if err != nil {
				t.Errorf("encode captured request: %v", err)
			}
			if err := json.Unmarshal(body, &gotFields); err != nil {
				t.Errorf("decode request fields: %v", err)
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_, _ = io.WriteString(w, `{"id":"job_123","kind":"img_gen","status":"queued","poll_url":"/sdcpp/v1/jobs/job_123"}`)
			return
		}
		if r.Method != http.MethodGet || r.URL.Path != jobsPath+"job_123" {
			t.Errorf("poll request = %s %s, want GET %sjob_123", r.Method, r.URL.Path, jobsPath)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("poll Authorization = %q, want configured bearer key", got)
		}
		if pollCount.Add(1) == 1 {
			_, _ = io.WriteString(w, `{"status":"queued","result":null,"error":null}`)
			return
		}
		_, _ = io.WriteString(w, `{"status":"completed","result":{"output_format":"png","images":[{"index":0,"b64_json":"AQID"}]},"error":null}`)
	}))
	defer server.Close()

	config := SDTurboConfig(server.URL)
	config.APIKey = "test-key"
	config.PollInterval = time.Millisecond
	provider, err := New(config)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	response, err := provider.Generate(t.Context(), image.Request{
		Model:  "stabilityai/sd-turbo",
		Prompt: "A tiny red bicycle",
		ModelSelection: &image.ModelSelection{
			Recipe: "sd-turbo",
			Models: map[string]string{"model": "checkpoints/sd_turbo.safetensors"},
		},
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if provider.Name() != providerName {
		t.Fatalf("Name() = %q, want %q", provider.Name(), providerName)
	}
	if got.Prompt != "A tiny red bicycle" || got.Width != 512 || got.Height != 512 || got.OutputFormat != "png" {
		t.Fatalf("generation options = %+v, want prompt and 512x512 PNG", got)
	}
	if got.SampleParams == nil || got.SampleParams.SampleSteps == nil || *got.SampleParams.SampleSteps != 1 {
		t.Fatalf("sample params = %+v, want one step", got.SampleParams)
	}
	if got.SampleParams.Guidance == nil || got.SampleParams.Guidance.TextCFG == nil || *got.SampleParams.Guidance.TextCFG != 1 {
		t.Fatalf("guidance = %+v, want text CFG 1 (sd.cpp's CFG-disabled setting)", got.SampleParams.Guidance)
	}
	var selection image.ModelSelection
	if err := json.Unmarshal(gotFields["model"], &selection); err != nil {
		t.Fatalf("decode native model selection: %v", err)
	}
	if selection.Recipe != "sd-turbo" || selection.Models["model"] != "checkpoints/sd_turbo.safetensors" {
		t.Fatalf("model selection = %+v, want SD-Turbo recipe and selected model-file ID", selection)
	}
	if pollCount.Load() != 2 {
		t.Fatalf("poll count = %d, want queued then completed", pollCount.Load())
	}
	if response.Model != "stabilityai/sd-turbo" || len(response.Images) != 1 || response.Images[0] != (image.Image{Base64: "AQID", MIMEType: "image/png"}) {
		t.Fatalf("response = %+v, want model label and one PNG image", response)
	}
}

func TestGenerateUsesCurrentRuntimeModelWithoutSelection(t *testing.T) {
	var requestFields map[string]json.RawMessage
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == generationPath {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read request: %v", err)
			}
			if err := json.Unmarshal(body, &requestFields); err != nil {
				t.Errorf("decode request: %v", err)
			}
			w.WriteHeader(http.StatusAccepted)
			_, _ = io.WriteString(w, `{"id":"job_current"}`)
			return
		}
		_, _ = io.WriteString(w, `{"status":"completed","result":{"output_format":"png","images":[{"b64_json":"AQID"}]}}`)
	}))
	defer server.Close()

	provider, err := New(Config{BaseURL: server.URL, PollInterval: time.Millisecond})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := provider.Generate(t.Context(), image.Request{Model: "current-model", Prompt: "A landscape"}); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if _, exists := requestFields["model"]; exists {
		t.Fatal("request unexpectedly sent a model selection; no selection should use the server's current model")
	}
}

func TestNewRejectsInvalidConfiguration(t *testing.T) {
	zero, negative, infinity := 0.0, -1.0, math.Inf(1)
	for _, test := range []struct {
		name   string
		config Config
	}{
		{name: "relative base URL", config: Config{BaseURL: "/images"}},
		{name: "unsupported scheme", config: Config{BaseURL: "ftp://images.example"}},
		{name: "URL credentials", config: Config{BaseURL: (&url.URL{Scheme: "http", User: url.UserPassword("user", "pass"), Host: "localhost:1234"}).String()}},
		{name: "URL query", config: Config{BaseURL: "http://localhost:1234?token=x"}},
		{name: "invalid size", config: Config{BaseURL: "http://localhost:1234", Size: "0x512"}},
		{name: "signed dimension", config: Config{BaseURL: "http://localhost:1234", Size: "+512x512"}},
		{name: "unsupported format", config: Config{BaseURL: "http://localhost:1234", OutputFormat: "gif"}},
		{name: "negative steps", config: Config{BaseURL: "http://localhost:1234", SampleSteps: -1}},
		{name: "negative CFG", config: Config{BaseURL: "http://localhost:1234", TextCFG: &negative}},
		{name: "non-finite CFG", config: Config{BaseURL: "http://localhost:1234", TextCFG: &infinity}},
		{name: "negative poll interval", config: Config{BaseURL: "http://localhost:1234", PollInterval: -time.Millisecond}},
		{name: "API key line break", config: Config{BaseURL: "http://localhost:1234", APIKey: "secret\nheader"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := New(test.config); err == nil {
				t.Fatal("New succeeded with invalid configuration")
			}
		})
	}
	if _, err := New(Config{BaseURL: "http://localhost:1234", TextCFG: &zero}); err != nil {
		t.Fatalf("New rejected a valid zero CFG value: %v", err)
	}
}

func TestGenerateRejectsFailedJobsAndMalformedResponses(t *testing.T) {
	for _, test := range []struct {
		name       string
		status     int
		submission string
		job        string
		wantErr    string
	}{
		{name: "submission server error", status: http.StatusBadGateway, submission: "upstream detail", wantErr: "HTTP 502"},
		{name: "invalid submission JSON", status: http.StatusAccepted, submission: "not-json", wantErr: "decode stable-diffusion.cpp job submission"},
		{name: "invalid job ID", status: http.StatusAccepted, submission: `{"id":"../bad"}`, wantErr: "invalid image job ID"},
		{name: "failed job", status: http.StatusAccepted, submission: `{"id":"job_failure"}`, job: `{"status":"failed","error":{"code":"generation_failed","message":"model load failed"}}`, wantErr: "model load failed"},
		{name: "no images", status: http.StatusAccepted, submission: `{"id":"job_empty"}`, job: `{"status":"completed","result":{"images":[]}}`, wantErr: "without images"},
		{name: "missing base64", status: http.StatusAccepted, submission: `{"id":"job_missing"}`, job: `{"status":"completed","result":{"images":[{}]}}`, wantErr: "has no base64 data"},
		{name: "unsupported output format", status: http.StatusAccepted, submission: `{"id":"job_format"}`, job: `{"status":"completed","result":{"output_format":"gif","images":[{"b64_json":"AQID"}]}}`, wantErr: "unsupported output format"},
		{name: "unknown job state", status: http.StatusAccepted, submission: `{"id":"job_unknown"}`, job: `{"status":"new_state"}`, wantErr: "unknown image-job status"},
	} {
		t.Run(test.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == generationPath {
					w.WriteHeader(test.status)
					_, _ = io.WriteString(w, test.submission)
					return
				}
				_, _ = io.WriteString(w, test.job)
			}))
			defer server.Close()
			provider, err := New(Config{BaseURL: server.URL, PollInterval: time.Millisecond})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			_, err = provider.Generate(t.Context(), image.Request{Prompt: "A test image"})
			if err == nil || !strings.Contains(err.Error(), test.wantErr) {
				t.Fatalf("Generate error = %v, want substring %q", err, test.wantErr)
			}
		})
	}
}

func TestGenerateHonorsCanceledContext(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { calls.Add(1) }))
	defer server.Close()
	provider, err := New(Config{BaseURL: server.URL})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = provider.Generate(ctx, image.Request{Prompt: "A canceled request"})
	if err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("Generate error = %v, want context.Canceled", err)
	}
	if calls.Load() != 0 {
		t.Fatalf("server received %d requests after context cancellation", calls.Load())
	}
}

func TestGeneratePollingHonorsCanceledContext(t *testing.T) {
	polling := make(chan struct{})
	var cancelCalls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == generationPath:
			w.WriteHeader(http.StatusAccepted)
			_, _ = io.WriteString(w, `{"id":"job_cancel"}`)
			return
		case r.Method == http.MethodPost && r.URL.Path == jobsPath+"job_cancel/cancel":
			cancelCalls.Add(1)
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodGet && r.URL.Path == jobsPath+"job_cancel":
			close(polling)
			<-r.Context().Done()
		default:
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
	}))
	defer server.Close()
	provider, err := New(Config{BaseURL: server.URL, PollInterval: time.Millisecond})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	result := make(chan error, 1)
	go func() {
		_, err := provider.Generate(ctx, image.Request{Prompt: "Wait for cancellation"})
		result <- err
	}()
	select {
	case <-polling:
		cancel()
	case <-time.After(2 * time.Second):
		t.Fatal("provider did not begin polling")
	}
	select {
	case err := <-result:
		if err == nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("Generate error = %v, want context.Canceled", err)
		}
		if got := cancelCalls.Load(); got != 1 {
			t.Fatalf("server cancel calls = %d, want 1", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("provider did not stop after context cancellation")
	}
}
