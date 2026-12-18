package nexssflow

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/nexssp/flow/compiler"
	"github.com/nexssp/flow/extensions/require"
	"github.com/nexssp/flow/native"
	"github.com/nexssp/flow/runner"

	"github.com/nexssp/ai/engine/image"
	"github.com/nexssp/ai/engine/image/stablediffusioncpp"
	"github.com/nexssp/ai/engine/llm"
)

func TestSDTurboImageNFlowExample(t *testing.T) {
	workflowPath := filepath.Join("..", "nflows", "examples", "sd_turbo_image.nflow")
	source, err := os.ReadFile(workflowPath)
	if err != nil {
		t.Fatalf("read SD-Turbo workflow: %v", err)
	}
	_, meta, err := compiler.Preprocess(t.Context(), compiler.NewDirectiveTable(require.Directive), string(source), workflowPath)
	if err != nil {
		t.Fatalf("preprocess SD-Turbo workflow: %v", err)
	}
	requirements, err := require.SourceRequirements(meta)
	if err != nil {
		t.Fatalf("parse SD-Turbo requirements: %v", err)
	}
	if len(requirements) != 1 || requirements[0].Import != "github.com/nexssp/ai" || requirements[0].Alias != "ai" {
		t.Fatalf("workflow requirements = %+v, want local AI bundle aliased as ai", requirements)
	}

	var gotBody map[string]json.RawMessage
	var gotRequest struct {
		Prompt       string `json:"prompt"`
		Width        int    `json:"width"`
		Height       int    `json:"height"`
		OutputFormat string `json:"output_format"`
		Model        struct {
			Recipe string            `json:"recipe"`
			Models map[string]string `json:"models"`
		} `json:"model"`
		SampleParams struct {
			SampleSteps int `json:"sample_steps"`
			Guidance    struct {
				TextCFG float64 `json:"txt_cfg"`
			} `json:"guidance"`
		} `json:"sample_params"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && r.URL.Path == "/sdcpp/v1/img_gen" {
			body, err := io.ReadAll(r.Body)
			if err != nil {
				t.Errorf("read native generation request: %v", err)
				return
			}
			if err := json.Unmarshal(body, &gotBody); err != nil {
				t.Errorf("decode native generation request: %v", err)
				return
			}
			if err := json.Unmarshal(body, &gotRequest); err != nil {
				t.Errorf("decode native generation fields: %v", err)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusAccepted)
			_, _ = io.WriteString(w, `{"id":"job_flow_123","kind":"img_gen","status":"queued"}`)
			return
		}
		if r.Method != http.MethodGet || r.URL.Path != "/sdcpp/v1/jobs/job_flow_123" {
			t.Errorf("image job request = %s %s, want GET /sdcpp/v1/jobs/job_flow_123", r.Method, r.URL.Path)
		}
		_, _ = io.WriteString(w, `{"status":"completed","result":{"output_format":"png","images":[{"index":0,"b64_json":"AQID"}]},"error":null}`)
	}))
	defer server.Close()

	var gotDeclaration ImageDecl
	bundle, err := NewBundleWithHostServices(
		GlobalOptions{},
		func(GlobalOptions, LLMDecl) (llm.Provider, error) { return &fakeProvider{}, nil },
		HostServices{ImageBuilder: func(_ GlobalOptions, declaration ImageDecl) (image.Provider, error) {
			gotDeclaration = declaration
			if declaration.Provider != "stable-diffusion.cpp" {
				t.Fatalf("image provider = %q, want stable-diffusion.cpp", declaration.Provider)
			}
			config := stablediffusioncpp.SDTurboConfig(declaration.BaseURL)
			config.PollInterval = time.Millisecond
			return stablediffusioncpp.New(config)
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

	const prompt = "A small red bicycle in a rain-lit workshop"
	const modelFileID = "checkpoints/sd_turbo.safetensors"
	result, err := runner.Execute(t.Context(), config, string(source), workflowPath, map[string]any{
		"prompt":        prompt,
		"base_url":      server.URL,
		"model_file_id": modelFileID,
	})
	if err != nil {
		t.Fatalf("execute SD-Turbo workflow: %v", err)
	}
	generated, ok := result.Output.(ImageGenerationResult)
	if !ok {
		t.Fatalf("workflow result = %T, want ImageGenerationResult", result.Output)
	}
	if gotDeclaration != (ImageDecl{
		Provider: "stable-diffusion.cpp",
		Model:    "stabilityai/sd-turbo",
		BaseURL:  server.URL,
	}) {
		t.Fatalf("provider declaration = %+v, want workflow route selection", gotDeclaration)
	}
	if generated.Provider != "stable-diffusion.cpp" || generated.Model != "stabilityai/sd-turbo" || len(generated.Images) != 1 || generated.Images[0] != (image.Image{Base64: "AQID", MIMEType: "image/png"}) {
		t.Fatalf("workflow output = %+v, want selected route and one PNG image", generated)
	}
	if gotRequest.Prompt != prompt || gotRequest.Width != 512 || gotRequest.Height != 512 || gotRequest.OutputFormat != "png" {
		t.Fatalf("native request = %+v, want prompt and 512x512 PNG", gotRequest)
	}
	if gotRequest.Model.Recipe != "sd-turbo" || gotRequest.Model.Models["model"] != modelFileID {
		t.Fatalf("native model selection = %+v, want SD-Turbo recipe and supplied model-file ID", gotRequest.Model)
	}
	if gotRequest.SampleParams.SampleSteps != 1 || gotRequest.SampleParams.Guidance.TextCFG != 1 {
		t.Fatalf("native sample params = %+v, want SD-Turbo one-step CFG-disabled settings", gotRequest.SampleParams)
	}
	if _, exists := gotBody["model_selection"]; exists {
		t.Fatal("wire request used AI's model_selection field; sd.cpp expects its native model field")
	}
}
