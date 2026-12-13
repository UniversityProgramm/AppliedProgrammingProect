package main

import (
	"bytes"
	"database/sql"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	_ "modernc.org/sqlite"
)

func setup(t *testing.T, status int, ollama http.HandlerFunc) (*API, func()) {
	t.Helper()
	py := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if status == 200 {
			io.WriteString(w, `{"svm":"good","spectral":"good","cnn":"broken","agreement":false,"duration_s":3,"warnings":["disagreement"]}`)
		} else {
			io.WriteString(w, `{"error":"invalid_wav"}`)
		}
	}))
	llm := httptest.NewServer(ollama)
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	if err := initDB(db); err != nil {
		t.Fatal(err)
	}
	api := NewAPI(py.URL, llm.URL, "qwen2.5:3b", db)
	return api, func() { py.Close(); llm.Close(); db.Close() }
}

func upload(field string, contents []byte) *http.Request {
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	f, _ := w.CreateFormFile(field, "private.wav")
	f.Write(contents)
	w.Close()
	req := httptest.NewRequest("POST", "/api/analyze", &body)
	req.Header.Set("Content-Type", w.FormDataContentType())
	return req
}

func goodLLM(w http.ResponseWriter, r *http.Request) {
	io.WriteString(w, `{"response":"{\"result\":\"disagreement\",\"limitation\":\"corpus\",\"action\":\"repeat_quiet\"}"}`)
}

func TestAnalyzeAndStoredSummary(t *testing.T) {
	api, close := setup(t, 200, goodLLM)
	defer close()
	w := httptest.NewRecorder()
	api.Router().ServeHTTP(w, upload("file", []byte("wav bytes")))
	if w.Code != 200 {
		t.Fatalf("status=%d body=%s", w.Code, w.Body)
	}
	var result Analysis
	if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.SVM != "good" || result.Spectral != "good" || result.CNN != "broken" || result.ExplanationSource != "ollama" || !strings.Contains(result.Explanation, "тих") {
		t.Fatalf("unexpected: %+v", result)
	}
	var n int
	if err := api.db.QueryRow("SELECT count(*) FROM analyses").Scan(&n); err != nil || n != 1 {
		t.Fatalf("database n=%d err=%v", n, err)
	}
}

func TestErrors(t *testing.T) {
	api, close := setup(t, 422, goodLLM)
	defer close()
	for _, tc := range []struct {
		field string
		data  []byte
		want  int
	}{{"wrong", []byte("x"), 400}, {"file", []byte("x"), 422}, {"file", bytes.Repeat([]byte("x"), 16*1024*1024+1), 413}} {
		w := httptest.NewRecorder()
		api.Router().ServeHTTP(w, upload(tc.field, tc.data))
		if w.Code != tc.want {
			t.Fatalf("got %d want %d", w.Code, tc.want)
		}
	}
	api.pythonURL = "http://127.0.0.1:1"
	w := httptest.NewRecorder()
	api.Router().ServeHTTP(w, upload("file", []byte("x")))
	if w.Code != 503 {
		t.Fatalf("unavailable got %d", w.Code)
	}
}

func TestFallbackHallucinationAndTimeout(t *testing.T) {
	for _, handler := range []http.HandlerFunc{
		func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `{"response":"{\"result\":\"broken_bearing\",\"limitation\":\"corpus\",\"action\":\"repeat_quiet\"}"}`)
		},
		func(w http.ResponseWriter, r *http.Request) { time.Sleep(80 * time.Millisecond) },
	} {
		api, close := setup(t, 200, handler)
		api.ollamaClient.Timeout = 10 * time.Millisecond
		w := httptest.NewRecorder()
		api.Router().ServeHTTP(w, upload("file", []byte("x")))
		if w.Code != 200 {
			t.Fatalf("status=%d body=%s", w.Code, w.Body)
		}
		var result Analysis
		json.Unmarshal(w.Body.Bytes(), &result)
		if result.ExplanationSource != "fallback" || result.CNN != "broken" || !strings.Contains(result.Explanation, "тих") {
			t.Fatalf("bad fallback %+v", result)
		}
		close()
	}
}

func TestOllamaReceivesOnlyLabelsAndDatabaseSchema(t *testing.T) {
	var seen map[string]any
	handler := func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		if strings.Contains(string(raw), "private.wav") || strings.Contains(string(raw), "SECRET_AUDIO_BYTES") {
			t.Error("private upload reached Ollama")
		}
		var request struct {
			Prompt string `json:"prompt"`
		}
		if err := json.Unmarshal(raw, &request); err != nil {
			t.Error(err)
		}
		_, data, ok := strings.Cut(request.Prompt, "Данные: ")
		if !ok {
			t.Error("missing labels")
		} else if err := json.Unmarshal([]byte(data), &seen); err != nil {
			t.Error(err)
		}
		goodLLM(w, r)
	}
	api, close := setup(t, 200, handler)
	defer close()
	w := httptest.NewRecorder()
	api.Router().ServeHTTP(w, upload("file", []byte("SECRET_AUDIO_BYTES")))
	if w.Code != 200 {
		t.Fatalf("status %d", w.Code)
	}
	if len(seen) != 4 || seen["svm"] != "good" || seen["spectral"] != "good" || seen["cnn"] != "broken" {
		t.Fatalf("unexpected payload %#v", seen)
	}
	warnings, ok := seen["warnings"].([]any)
	if !ok || len(warnings) != 1 || warnings[0] != "disagreement" {
		t.Fatalf("bad warnings %#v", seen)
	}
	rows, err := api.db.Query("PRAGMA table_info(analyses)")
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	columns := []string{}
	for rows.Next() {
		var cid, notnull, pk int
		var name, kind string
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &kind, &notnull, &dflt, &pk); err != nil {
			t.Fatal(err)
		}
		columns = append(columns, name)
	}
	want := []string{"created_at", "duration_s", "svm", "spectral", "cnn", "explanation_source", "latency_ms"}
	if !reflect.DeepEqual(columns, want) {
		t.Fatalf("unexpected columns %v", columns)
	}
}
