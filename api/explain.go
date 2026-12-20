package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

type selection struct {
	Result     string `json:"result"`
	Limitation string `json:"limitation"`
	Action     string `json:"action"`
}

func expectedResult(p Prediction) string {
	if !p.Agreement {
		return "disagreement"
	}
	return "agreement_" + p.SVM
}
func allowed(p Prediction) selection {
	action := "inspect"
	if !p.Agreement {
		action = "repeat_quiet"
	}
	return selection{Result: expectedResult(p), Limitation: "corpus", Action: action}
}
func render(s selection) string {
	results := map[string]string{"agreement_good": "Модели указали сходство с образцами нормы.", "agreement_broken": "Модели указали сходство с образцами неисправности.", "agreement_heavyload": "Модели указали сходство с образцами высокой нагрузки.", "disagreement": "Модели дали разные ответы."}
	actions := map[string]string{"inspect": "Для оценки состояния нужна дополнительная проверка специалистом.", "repeat_quiet": "Повторите запись в более тихих условиях и обратитесь к специалисту для дополнительной проверки."}
	return results[s.Result] + " Результат описывает сходство с обучающим корпусом и не определяет причину неисправности. " + actions[s.Action]
}

// Facts use recording-level metrics from reports/audio.md, not per-file confidence.
var metricFacts = map[string]string{
	"svm_accuracy":           "Доля верных ответов SVM: 0,4444.",
	"spectral_accuracy":      "Доля верных ответов спектрального метода: 1,0000.",
	"cnn_accuracy":           "Доля верных ответов CNN: 0,5926.",
	"svm_broken_recall":      "Полнота SVM для класса broken: 0,1111.",
	"spectral_broken_recall": "Полнота спектрального метода для класса broken: 1,0000.",
	"cnn_broken_recall":      "Полнота CNN для класса broken: 0,2222.",
}

func eligibleFacts(p Prediction) []string {
	ids := []string{"svm_accuracy", "spectral_accuracy", "cnn_accuracy"}
	if p.SVM == "broken" || p.Spectral == "broken" || p.CNN == "broken" {
		ids = append(ids, "svm_broken_recall", "spectral_broken_recall", "cnn_broken_recall")
	}
	return ids
}

func metricText(p Prediction, fact string) string {
	return render(allowed(p)) + " " + metricFacts[fact] + " Метрика рассчитана по 27 исходным записям тестовой выборки корпуса, уже использованной в пилоте; для полноты broken — 9 записей класса. Это не уверенность для текущей записи; качество на новых двигателях неизвестно."
}

func responseSchema(field string, values []string) map[string]any {
	return map[string]any{"type": "object", "properties": map[string]any{field: map[string]any{"type": "string", "enum": values}}, "required": []string{field}, "additionalProperties": false}
}

func (a *API) Explain(ctx context.Context, p Prediction) (string, string) {
	ids := eligibleFacts(p)
	fallback := ids[0]
	if len(ids) > 3 {
		fallback = ids[3]
	}
	data, _ := json.Marshal(struct {
		SVM      string            `json:"svm"`
		Spectral string            `json:"spectral"`
		CNN      string            `json:"cnn"`
		Warnings []string          `json:"warnings"`
		Facts    map[string]string `json:"facts"`
	}{p.SVM, p.Spectral, p.CNN, p.Warnings, func() map[string]string {
		m := map[string]string{}
		for _, id := range ids {
			m[id] = metricFacts[id]
		}
		return m
	}()})
	prompt := "Выбери наиболее уместную метрику для пояснения ответов моделей. При расхождении и наличии broken можно выбрать полноту broken. Верни только JSON с единственным полем fact — идентификатором из facts. Данные: " + string(data)
	request, _ := json.Marshal(map[string]any{"model": a.model, "prompt": prompt, "format": responseSchema("fact", ids), "stream": false, "think": false, "options": map[string]any{"temperature": 0}})
	req, err := http.NewRequestWithContext(ctx, "POST", strings.TrimRight(a.ollamaURL, "/")+"/api/generate", bytes.NewReader(request))
	if err != nil {
		return metricText(p, fallback), "fallback"
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := a.ollamaClient.Do(req)
	if err != nil {
		return metricText(p, fallback), "fallback"
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return metricText(p, fallback), "fallback"
	}
	var outer struct {
		Response string `json:"response"`
	}
	if err = json.NewDecoder(io.LimitReader(res.Body, 65537)).Decode(&outer); err != nil {
		return metricText(p, fallback), "fallback"
	}
	var choice struct {
		Fact string `json:"fact"`
	}
	dec := json.NewDecoder(strings.NewReader(outer.Response))
	dec.DisallowUnknownFields()
	if err = dec.Decode(&choice); err != nil {
		return metricText(p, fallback), "fallback"
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return metricText(p, fallback), "fallback"
	}
	for _, id := range ids {
		if choice.Fact == id {
			return metricText(p, id), "ollama"
		}
	}
	return metricText(p, fallback), "fallback"
}
