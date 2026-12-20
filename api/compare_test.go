package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCompare(t *testing.T) {
	for _, tc := range []struct{ response, source string }{{`{"response":"{\"focus\":\"changes\"}"}`, "ollama"}, {`{"response":"{\"focus\":\"diagnosis\"}"}`, "fallback"}} {
		api, close := setup(t, 200, func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			if strings.Contains(string(body), "private.wav") {
				t.Error("private data")
			}
			io.WriteString(w, tc.response)
		})
		body := `{"previous":{"svm":"good","spectral":"good","cnn":"good"},"current":{"svm":"broken","spectral":"good","cnn":"good"}}`
		w := httptest.NewRecorder()
		api.Router().ServeHTTP(w, httptest.NewRequest("POST", "/api/compare", strings.NewReader(body)))
		if w.Code != 200 || !strings.Contains(w.Body.String(), `"comparison_source":"`+tc.source+`"`) || !strings.Contains(w.Body.String(), "SVM") {
			t.Fatalf("%d %s", w.Code, w.Body.String())
		}
		close()
	}
}

func TestComparisonFallbackTransitions(t *testing.T) {
	api, close := setup(t, 200, func(w http.ResponseWriter, r *http.Request) { http.Error(w, "unavailable", 503) })
	defer close()
	for _, tc := range []struct{ body, want string }{
		{`{"previous":{"svm":"good","spectral":"broken","cnn":"broken"},"current":{"svm":"good","spectral":"good","cnn":"good"}}`, "Теперь все модели согласны"},
		{`{"previous":{"svm":"good","spectral":"good","cnn":"good"},"current":{"svm":"good","spectral":"good","cnn":"good"}}`, "Метки моделей не изменились"},
		{`{"previous":{"svm":"good","spectral":"good","cnn":"good"},"current":{"svm":"good","spectral":"broken","cnn":"broken"}}`, "CNN"},
	} {
		w := httptest.NewRecorder()
		api.Router().ServeHTTP(w, httptest.NewRequest("POST", "/api/compare", strings.NewReader(tc.body)))
		if w.Code != 200 || !strings.Contains(w.Body.String(), tc.want) || !strings.Contains(w.Body.String(), `"fallback"`) {
			t.Fatalf("%d %s", w.Code, w.Body.String())
		}
	}
	for _, body := range []string{`{"previous":{"svm":"good","spectral":"good","cnn":"good","filename":"private.wav"},"current":{"svm":"good","spectral":"good","cnn":"good"}}`, `{"previous":{"svm":"good","spectral":"good","cnn":"good"},"current":{"svm":"good","spectral":"good","cnn":"good"}} {}`} {
		w := httptest.NewRecorder()
		api.Router().ServeHTTP(w, httptest.NewRequest("POST", "/api/compare", strings.NewReader(body)))
		if w.Code != 400 {
			t.Fatalf("invalid request accepted: %s", w.Body.String())
		}
	}
}
