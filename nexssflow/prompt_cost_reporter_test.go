package nexssflow

import (
	"testing"

	"github.com/nexssp/cost"

	"github.com/nexssp/ai/engine/llm"
)

// costKnownReporter mirrors cost.KnownReporter (added after the cost version
// pinned by go.mod); the method set is what cost checks at settlement.
type costKnownReporter interface {
	cost.Reporter
	CostKnown() bool
}

var (
	_ cost.Reporter     = PromptResult{}
	_ costKnownReporter = PromptResult{}
)

func TestPromptResultReporterSettlesActualUsageCost(t *testing.T) {
	previous := llm.GlobalCatalog
	llm.GlobalCatalog = llm.NewPriceCatalog()
	defer func() { llm.GlobalCatalog = previous }()
	if err := llm.GlobalCatalog.Register("priced-model", llm.PriceCard{
		RateCardID: "client-eur-card",
		Currency:   cost.EUR,
		Peak:       llm.Price{PromptPer1k: 1, CompPer1k: 2},
	}); err != nil {
		t.Fatal(err)
	}

	expected := cost.EUR
	provider := &fakeProvider{}
	act := newPromptActionWith(GlobalOptions{}, func(GlobalOptions, LLMDecl) (llm.Provider, error) { return provider, nil })
	value, err := act.DoAny(t.Context(), PromptRequest{
		Model: "priced-model", RateCardID: "client-eur-card", ExpectedCurrency: &expected,
		PromptTokens: 10, CachedPromptTokens: 3, CompletionTokens: 5,
		User: "route this request",
	})
	if err != nil {
		t.Fatalf("ai.prompt: %v", err)
	}
	result, ok := value.(PromptResult)
	if !ok {
		t.Fatalf("result type = %T, want PromptResult", value)
	}
	if !result.Usage.CostKnown || result.Usage.CostMicro != 7000 {
		t.Fatalf("usage cost = %+v, want known 7000 micros", result.Usage)
	}
	reporter, ok := value.(cost.Reporter)
	if !ok {
		t.Fatalf("PromptResult does not implement cost.Reporter")
	}
	if got := reporter.CostMicros(); got != 7000 {
		t.Fatalf("CostMicros() = %d, want 7000", got)
	}
	if !result.CostKnown() {
		t.Fatal("CostKnown() = false for a priced model, want true")
	}
}

func TestPromptResultReporterReturnsZeroForUnknownCost(t *testing.T) {
	result := PromptResult{Usage: llm.Usage{Model: "", CostKnown: false, CostMicro: 123}}
	if got := result.CostMicros(); got != 0 {
		t.Fatalf("unknown-price CostMicros() = %d, want 0", got)
	}
	if result.CostKnown() {
		t.Fatal("CostKnown() = true for an unpriced model, want false")
	}
}
