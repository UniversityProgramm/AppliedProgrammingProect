package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
)

const maxAudio = 16 * 1024 * 1024
const multipartOverhead = 64 * 1024

type Prediction struct {
	SVM       string   `json:"svm"`
	Spectral  string   `json:"spectral"`
	CNN       string   `json:"cnn"`
	Agreement bool     `json:"agreement"`
	Duration  float64  `json:"duration_s"`
	Warnings  []string `json:"warnings"`
}
type Analysis struct {
	Prediction
	Explanation       string `json:"explanation"`
	ExplanationSource string `json:"explanation_source"`
}

func validPrediction(p Prediction) bool {
	valid := func(s string) bool { return s == "good" || s == "broken" || s == "heavyload" }
	if !valid(p.SVM) || !valid(p.Spectral) || !valid(p.CNN) || p.Duration < 1 || p.Duration > 30 {
		return false
	}
	agreement := p.SVM == p.Spectral && p.Spectral == p.CNN
	if p.Agreement != agreement {
		return false
	}
	if agreement {
		return len(p.Warnings) == 0
	}
	return len(p.Warnings) == 1 && p.Warnings[0] == "disagreement"
}

func (a *API) analyze(c *gin.Context) {
	start := time.Now()
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, maxAudio+multipartOverhead)
	reader, err := c.Request.MultipartReader()
	if err != nil {
		c.JSON(400, gin.H{"error": "invalid_upload"})
		return
	}
	part, err := reader.NextPart()
	if err != nil {
		uploadError(c, err)
		return
	}
	if part.FormName() != "file" || part.FileName() == "" {
		c.JSON(400, gin.H{"error": "invalid_upload"})
		return
	}
	payload, err := io.ReadAll(io.LimitReader(part, maxAudio+1))
	if err != nil {
		uploadError(c, err)
		return
	}
	if len(payload) > maxAudio {
		c.JSON(413, gin.H{"error": "file_too_large"})
		return
	}
	if len(payload) == 0 {
		c.JSON(400, gin.H{"error": "invalid_upload"})
		return
	}
	extra, err := reader.NextPart()
	if err != io.EOF || extra != nil {
		if err != nil && !errors.Is(err, io.EOF) {
			uploadError(c, err)
		} else {
			c.JSON(400, gin.H{"error": "invalid_upload"})
		}
		return
	}
	prediction, status := a.predict(c, payload)
	if status != 200 {
		c.JSON(status, gin.H{"error": map[int]string{422: "invalid_wav", 413: "file_too_large", 503: "models_unavailable"}[status]})
		return
	}
	explanation, source := a.Explain(c.Request.Context(), prediction)
	if err := a.save(prediction, source, time.Since(start)); err != nil {
		c.JSON(503, gin.H{"error": "storage_unavailable"})
		return
	}
	c.JSON(200, Analysis{Prediction: prediction, Explanation: explanation, ExplanationSource: source})
}

func uploadError(c *gin.Context, err error) {
	var size *http.MaxBytesError
	if errors.As(err, &size) {
		c.JSON(413, gin.H{"error": "file_too_large"})
		return
	}
	c.JSON(400, gin.H{"error": "invalid_upload"})
}

func (a *API) predict(c *gin.Context, payload []byte) (Prediction, int) {
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	part, err := w.CreateFormFile("file", "input.wav")
	if err != nil {
		return Prediction{}, 503
	}
	if _, err = part.Write(payload); err != nil {
		return Prediction{}, 503
	}
	if err = w.Close(); err != nil {
		return Prediction{}, 503
	}
	req, err := http.NewRequestWithContext(c.Request.Context(), "POST", strings.TrimRight(a.pythonURL, "/")+"/predict", &body)
	if err != nil {
		return Prediction{}, 503
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	res, err := a.pythonClient.Do(req)
	if err != nil {
		return Prediction{}, 503
	}
	defer res.Body.Close()
	if res.StatusCode == 422 || res.StatusCode == 413 {
		return Prediction{}, res.StatusCode
	}
	if res.StatusCode != 200 {
		return Prediction{}, 503
	}
	var result Prediction
	if err = json.NewDecoder(io.LimitReader(res.Body, 65537)).Decode(&result); err != nil || !validPrediction(result) {
		return Prediction{}, 503
	}
	return result, 200
}
