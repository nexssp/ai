package llm

import (
	"errors"
	"io"
	"net/url"
	"testing"

	"github.com/nexssp/kernel/xerr"
)

func TestMapProviderTransportErrorEOF(t *testing.T) {
	err := mapProviderTransportError(&url.Error{Op: "Post", URL: "http://localhost:11434/api/chat", Err: io.EOF})
	appErr, ok := errors.AsType[*xerr.AppError](err)
	if !ok || appErr.Kind != xerr.KindUnavailable || !errors.Is(err, io.EOF) {
		t.Fatalf("got %v", err)
	}
}
