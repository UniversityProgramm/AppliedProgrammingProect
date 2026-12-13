package main

import (
	"database/sql"
	"time"
)

func initDB(db *sql.DB) error {
	_, err := db.Exec(`CREATE TABLE IF NOT EXISTS analyses (
        created_at TEXT NOT NULL, duration_s REAL NOT NULL, svm TEXT NOT NULL,
        spectral TEXT NOT NULL, cnn TEXT NOT NULL, explanation_source TEXT NOT NULL,
        latency_ms REAL NOT NULL)`)
	return err
}

func (a *API) save(p Prediction, source string, latency time.Duration) error {
	_, err := a.db.Exec(`INSERT INTO analyses(created_at,duration_s,svm,spectral,cnn,explanation_source,latency_ms) VALUES(?,?,?,?,?,?,?)`,
		time.Now().UTC().Format(time.RFC3339Nano), p.Duration, p.SVM, p.Spectral, p.CNN, source, float64(latency)/float64(time.Millisecond))
	return err
}
