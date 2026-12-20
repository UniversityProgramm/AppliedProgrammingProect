package main

import (
	"database/sql"
	"log"
	"net/http"
	"os"
	"time"

	"github.com/gin-gonic/gin"
	_ "modernc.org/sqlite"
)

type API struct {
	pythonURL    string
	ollamaURL    string
	model        string
	db           *sql.DB
	pythonClient *http.Client
	ollamaClient *http.Client
}

func NewAPI(pythonURL, ollamaURL, model string, db *sql.DB) *API {
	return &API{pythonURL: pythonURL, ollamaURL: ollamaURL, model: model, db: db,
		pythonClient: &http.Client{Timeout: 15 * time.Second}, ollamaClient: &http.Client{Timeout: 5 * time.Second}}
}

func (a *API) Router() *gin.Engine {
	r := gin.New()
	r.GET("/health", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"status": "ok"}) })
	r.POST("/api/analyze", a.analyze)
	r.POST("/api/compare", a.compare)
	return r
}

func env(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func main() {
	db, err := sql.Open("sqlite", env("DATABASE_PATH", "data/results.sqlite"))
	if err != nil {
		log.Fatal("database unavailable")
	}
	defer db.Close()
	if err := initDB(db); err != nil {
		log.Fatal("database unavailable")
	}
	api := NewAPI(env("PYTHON_URL", "http://127.0.0.1:8000"), env("OLLAMA_URL", "http://127.0.0.1:11434"), env("OLLAMA_MODEL", "machinesound-qwen:v1"), db)
	srv := &http.Server{Addr: env("API_ADDR", ":8080"), Handler: api.Router(), ReadHeaderTimeout: 5 * time.Second}
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal("HTTP server stopped")
	}
}
