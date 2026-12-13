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

func (a *API) Explain(ctx context.Context, p Prediction) (string, string) {
	fallback := allowed(p)
	// Only model labels and warnings are sent; no audio, filename, paths or user details.
	data, _ := json.Marshal(struct {
		SVM      string   `json:"svm"`
		Spectral string   `json:"spectral"`
		CNN      string   `json:"cnn"`
		Warnings []string `json:"warnings"`
	}{p.SVM, p.Spectral, p.CNN, p.Warnings})
	prompt := "Выбери JSON-коды result, limitation, action. Допустимые result: agreement_good, agreement_broken, agreement_heavyload, disagreement; limitation: corpus; action: inspect, repeat_quiet. Если все три метки совпадают, result=agreement_ и общая метка, action=inspect. Если различаются, result=disagreement, action=repeat_quiet. limitation всегда corpus. Только JSON. Данные: " + string(data)
	request, _ := json.Marshal(map[string]any{"model": a.model, "prompt": prompt, "format": "json", "stream": false})
	req, err := http.NewRequestWithContext(ctx, "POST", strings.TrimRight(a.ollamaURL, "/")+"/api/generate", bytes.NewReader(request))
	if err != nil {
		return render(fallback), "fallback"
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := a.ollamaClient.Do(req)
	if err != nil {
		return render(fallback), "fallback"
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return render(fallback), "fallback"
	}
	var outer struct {
		Response string `json:"response"`
	}
	if err = json.NewDecoder(io.LimitReader(res.Body, 65537)).Decode(&outer); err != nil {
		return render(fallback), "fallback"
	}
	var choice selection
	dec := json.NewDecoder(strings.NewReader(outer.Response))
	dec.DisallowUnknownFields()
	if err = dec.Decode(&choice); err != nil || choice != fallback {
		return render(fallback), "fallback"
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return render(fallback), "fallback"
	}
	return render(choice), "ollama"
}
