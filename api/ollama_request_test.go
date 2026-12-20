package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOllamaStructuredRequests(t *testing.T) {
	for _, tc := range []struct {
		field, response string
		compare         bool
	}{{"fact", `{"fact":"cnn_accuracy"}`, false}, {"focus", `{"focus":"agreement"}`, true}} {
		api, close := setup(t, 200, func(w http.ResponseWriter, r *http.Request) {
			var req map[string]any
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			if req["think"] != false {
				t.Errorf("think: %#v", req["think"])
			}
			opts, ok := req["options"].(map[string]any)
			if !ok || opts["temperature"] != float64(0) {
				t.Errorf("options: %#v", req["options"])
			}
			schema, ok := req["format"].(map[string]any)
			if !ok {
				t.Errorf("format: %#v", req["format"])
			} else {
				props, _ := schema["properties"].(map[string]any)
				prop, _ := props[tc.field].(map[string]any)
				values, _ := prop["enum"].([]any)
				if len(values) < 2 {
					t.Errorf("enum: %#v", prop)
				}
			}
			json.NewEncoder(w).Encode(map[string]string{"response": tc.response})
		})
		if tc.compare {
			w := httptest.NewRecorder()
			api.Router().ServeHTTP(w, httptest.NewRequest("POST", "/api/compare", strings.NewReader(`{"previous":{"svm":"good","spectral":"good","cnn":"good"},"current":{"svm":"broken","spectral":"good","cnn":"good"}}`)))
			if !strings.Contains(w.Body.String(), `"ollama"`) {
				t.Fatal(w.Body.String())
			}
		} else {
			_, source := api.Explain(context.Background(), Prediction{SVM: "good", Spectral: "good", CNN: "good", Agreement: true})
			if source != "ollama" {
				t.Fatal(source)
			}
		}
		close()
	}
}
