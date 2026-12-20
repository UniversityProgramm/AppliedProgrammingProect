package main

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestMetricChoiceAndFallback(t *testing.T) {
	p := Prediction{SVM: "good", Spectral: "good", CNN: "broken", Warnings: []string{"disagreement"}}
	for _, tc := range []struct{ response, source, value string }{
		{`{"fact":"cnn_broken_recall"}`, "ollama", "0,2222"},
		{`{"fact":"unknown"}`, "fallback", "0,1111"},
		{`{"fact":"cnn_broken_recall","value":1}`, "fallback", "0,1111"},
	} {
		api, close := setup(t, 200, func(w http.ResponseWriter, r *http.Request) {
			json.NewEncoder(w).Encode(map[string]string{"response": tc.response})
		})
		text, source := api.Explain(context.Background(), p)
		close()
		if source != tc.source || !strings.Contains(text, tc.value) || !strings.Contains(text, "пилот") {
			t.Fatalf("got %q %q", source, text)
		}
	}
}

func TestMetricChoiceMustBeApplicable(t *testing.T) {
	p := Prediction{SVM: "good", Spectral: "good", CNN: "good", Agreement: true}
	for _, tc := range []struct{ fact, source, value string }{
		{"cnn_broken_recall", "fallback", "0,4444"},
		{"spectral_accuracy", "ollama", "1,0000"},
		{"cnn_accuracy", "ollama", "0,5926"},
	} {
		api, close := setup(t, 200, func(w http.ResponseWriter, r *http.Request) {
			inner, _ := json.Marshal(map[string]string{"fact": tc.fact})
			json.NewEncoder(w).Encode(map[string]string{"response": string(inner)})
		})
		got, source := api.Explain(context.Background(), p)
		close()
		if source != tc.source || !strings.Contains(got, tc.value) {
			t.Fatalf("fact %s: %s %s", tc.fact, source, got)
		}
	}
}
