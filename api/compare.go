package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

type labels struct {
	SVM      string `json:"svm"`
	Spectral string `json:"spectral"`
	CNN      string `json:"cnn"`
}

func (l labels) valid() bool {
	valid := func(s string) bool { return s == "good" || s == "broken" || s == "heavyload" }
	return valid(l.SVM) && valid(l.Spectral) && valid(l.CNN)
}
func (l labels) agrees() bool { return l.SVM == l.Spectral && l.Spectral == l.CNN }
func (a *API) compare(c *gin.Context) {
	var input struct {
		Previous labels `json:"previous"`
		Current  labels `json:"current"`
	}
	dec := json.NewDecoder(io.LimitReader(c.Request.Body, 4097))
	dec.DisallowUnknownFields()
	if dec.Decode(&input) != nil || !input.Previous.valid() || !input.Current.valid() {
		c.JSON(400, gin.H{"error": "invalid_comparison"})
		return
	}
	var extra any
	if dec.Decode(&extra) != io.EOF {
		c.JSON(400, gin.H{"error": "invalid_comparison"})
		return
	}
	changed := []string{}
	if input.Previous.SVM != input.Current.SVM {
		changed = append(changed, "SVM · MFCC")
	}
	if input.Previous.Spectral != input.Current.Spectral {
		changed = append(changed, "SVM · спектр")
	}
	if input.Previous.CNN != input.Current.CNN {
		changed = append(changed, "CNN")
	}
	changeText := "Метки моделей не изменились."
	if len(changed) > 0 {
		changeText = "Изменили метку: " + strings.Join(changed, ", ") + "."
	}
	agreementText := "Согласие моделей не изменилось."
	if input.Previous.agrees() != input.Current.agrees() {
		if input.Current.agrees() {
			agreementText = "Теперь все модели согласны."
		} else {
			agreementText = "Теперь ответы моделей различаются."
		}
	}
	facts := struct {
		Previous          labels   `json:"previous"`
		Current           labels   `json:"current"`
		Changed           []string `json:"changed"`
		PreviousAgreement bool     `json:"previous_agreement"`
		CurrentAgreement  bool     `json:"current_agreement"`
	}{input.Previous, input.Current, changed, input.Previous.agrees(), input.Current.agrees()}
	payload, _ := json.Marshal(facts)
	prompt := "Выбери акцент сравнения: JSON с единственным полем focus, значение changes или agreement. Только JSON. Данные: " + string(payload)
	body, _ := json.Marshal(map[string]any{"model": a.model, "prompt": prompt, "format": responseSchema("focus", []string{"changes", "agreement"}), "stream": false, "think": false, "options": map[string]any{"temperature": 0}})
	source := "fallback"
	focus := "changes"
	req, err := http.NewRequestWithContext(c.Request.Context(), "POST", strings.TrimRight(a.ollamaURL, "/")+"/api/generate", bytes.NewReader(body))
	if err == nil {
		req.Header.Set("Content-Type", "application/json")
		res, e := a.ollamaClient.Do(req)
		if e == nil {
			defer res.Body.Close()
			if res.StatusCode == 200 {
				var outer struct {
					Response string `json:"response"`
				}
				if json.NewDecoder(io.LimitReader(res.Body, 65537)).Decode(&outer) == nil {
					var choice struct {
						Focus string `json:"focus"`
					}
					d := json.NewDecoder(strings.NewReader(outer.Response))
					d.DisallowUnknownFields()
					var tail any
					if d.Decode(&choice) == nil && d.Decode(&tail) == io.EOF && (choice.Focus == "changes" || choice.Focus == "agreement") {
						focus = choice.Focus
						source = "ollama"
					}
				}
			}
		}
	}
	text := changeText + " " + agreementText
	if focus == "agreement" {
		text = agreementText + " " + changeText
	}
	c.JSON(200, gin.H{"comparison": text, "comparison_source": source})
}
