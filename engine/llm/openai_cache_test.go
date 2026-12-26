package llm

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestOpenAICompleteParsesPromptCacheUsage(t *testing.T) {
	tests := []struct {
		name       string
		usage      string
		wantPrompt int
		wantCached int
		wantOutput int
	}{
		{
			name:       "deepseek prompt_cache_hit_tokens",
			usage:      `{"prompt_tokens":12,"completion_tokens":4,"prompt_cache_hit_tokens":9,"prompt_cache_miss_tokens":3}`,
			wantPrompt: 12,
			wantCached: 9,
			wantOutput: 4,
		},
		{
			name:       "openai compatible prompt_tokens_details cached_tokens",
			usage:      `{"prompt_tokens":1200,"completion_tokens":150,"prompt_tokens_details":{"cached_tokens":300}}`,
			wantPrompt: 1200,
			wantCached: 300,
			wantOutput: 150,
		},
		{
			name:       "both fields prefer deepseek prompt_cache_hit_tokens",
			usage:      `{"prompt_tokens":12,"completion_tokens":4,"prompt_cache_hit_tokens":8,"prompt_tokens_details":{"cached_tokens":5}}`,
			wantPrompt: 12,
			wantCached: 8,
			wantOutput: 4,
		},
		{
			name:       "no cache details",
			usage:      `{"prompt_tokens":7,"completion_tokens":2}`,
			wantPrompt: 7,
			wantCached: 0,
			wantOutput: 2,
		},
		{
			name:       "null cache details",
			usage:      `{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":null}`,
			wantPrompt: 7,
			wantCached: 0,
			wantOutput: 2,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"model":"cache-test-model","choices":[{"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}],"usage":` + tt.usage + `}`))
			}))
			defer server.Close()

			provider := NewOpenAI(Config{BaseURL: server.URL, APIKey: "test-key"})
			response, err := provider.Complete(context.Background(), Request{
				Model:    "cache-test-model",
				Messages: []Message{{Role: RoleUser, Content: "hello"}},
			})
			if err != nil {
				t.Fatalf("Complete: %v", err)
			}
			if response.PromptTokens != tt.wantPrompt || response.CachedPromptTokens != tt.wantCached || response.CompTokens != tt.wantOutput {
				t.Fatalf("usage = prompt:%d cached:%d output:%d, want prompt:%d cached:%d output:%d",
					response.PromptTokens, response.CachedPromptTokens, response.CompTokens,
					tt.wantPrompt, tt.wantCached, tt.wantOutput)
			}
		})
	}
}
