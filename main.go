package main

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

type Config struct {
	APIKey      string
	BaseURL     string
	Port        string
	DefaultMode string
	Timeout     time.Duration
	Debug       bool
}

type Server struct {
	cfg    Config
	client *http.Client
}

type ChatMessage struct {
	Role    string      `json:"role"`
	Content interface{} `json:"content"`
}

type ChatCompletionRequest struct {
	Model       string        `json:"model"`
	Mode        string        `json:"mode,omitempty"`
	Messages    []ChatMessage `json:"messages"`
	Stream      bool          `json:"stream,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	MaxTokens   *int          `json:"max_tokens,omitempty"`
}

type OpenAIChatCompletion struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

type upstreamAnthropicResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Usage struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
}

type upstreamOpenAIResponses struct {
	ID     string `json:"id"`
	Model  string `json:"model"`
	Output []struct {
		Type    string `json:"type"`
		Role    string `json:"role"`
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	} `json:"output"`
	OutputText string `json:"output_text"`
	Usage      struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

func main() {
	loadDotEnv(".env")

	cfg := Config{
		APIKey:      strings.TrimSpace(os.Getenv("AMP_API_KEY")),
		BaseURL:     strings.TrimRight(defaultString(os.Getenv("AMP_URL"), "https://ampcode.com"), "/"),
		Port:        defaultString(os.Getenv("PORT"), "18086"),
		DefaultMode: normalizeMode(defaultString(os.Getenv("AMP_DEFAULT_MODE"), "smart")),
		Timeout:     120 * time.Second,
		Debug:       parseBoolLoose(os.Getenv("DEBUG")),
	}

	if cfg.APIKey == "" {
		log.Fatal("AMP_API_KEY is required (set in .env or environment)")
	}

	s := &Server{
		cfg: cfg,
		client: &http.Client{
			Timeout: cfg.Timeout,
		},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)

	addr := ":" + cfg.Port
	log.Printf("amp2api listening on %s", addr)
	log.Printf("upstream: %s", cfg.BaseURL)
	if cfg.Debug {
		log.Printf("debug logging enabled")
	}
	if err := http.ListenAndServe(addr, withCORS(mux)); err != nil {
		log.Fatal(err)
	}
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method_not_allowed"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"service": "amp2api",
		"time":    time.Now().UTC().Format(time.RFC3339),
	})
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method_not_allowed"})
		return
	}

	created := time.Now().Unix()
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]any{
			{"id": "amp-smart", "object": "model", "created": created, "owned_by": "amp"},
			{"id": "amp-rush", "object": "model", "created": created, "owned_by": "amp"},
		},
	})
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method_not_allowed"})
		return
	}

	var req ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid_json", "message": err.Error()})
		return
	}
	s.debugJSON("client_request", req)
	if len(req.Messages) == 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "messages_required"})
		return
	}

	var mode string
	if strings.TrimSpace(req.Mode) != "" {
		mode = normalizeMode(req.Mode)
		if mode == "" {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid_mode", "message": "mode must be smart or rush"})
			return
		}
	} else if strings.TrimSpace(req.Model) != "" {
		mode = normalizeMode(req.Model)
		if mode == "" {
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid_model", "message": "model must be smart or rush"})
			return
		}
	} else {
		mode = normalizeMode(s.cfg.DefaultMode)
		if mode == "" {
			mode = "smart"
		}
	}

	var (
		text        string
		modelUsed   string
		promptTok   int
		completeTok int
		err         error
	)

	switch mode {
	case "smart", "rush":
		text, modelUsed, promptTok, completeTok, err = s.callAnthropicMode(mode, req)
	default:
		err = errors.New("unsupported mode")
	}

	if err != nil {
		var upErr *upstreamHTTPError
		if errors.As(err, &upErr) {
			s.debugLogf("upstream_error status=%d body=%s", upErr.Status, truncateForLog(string(upErr.Body), 8000))
			copyUpstreamError(w, upErr)
			return
		}
		s.debugLogf("internal_error: %v", err)
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "upstream_call_failed", "message": err.Error()})
		return
	}

	completion := buildCompletion(req, mode, modelUsed, text, promptTok, completeTok)
	s.debugJSON("api_response", completion)
	if req.Stream {
		s.writePseudoStream(w, completion)
		return
	}

	writeJSON(w, http.StatusOK, completion)
}

func (s *Server) callAnthropicMode(mode string, req ChatCompletionRequest) (string, string, int, int, error) {
	model := "claude-opus-4-6"
	if mode == "rush" {
		model = "claude-haiku-4-5-20251001"
	}
	maxTokens := 32000
	if req.MaxTokens != nil && *req.MaxTokens > 0 {
		maxTokens = *req.MaxTokens
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, m := range req.Messages {
		role := normalizeRole(m.Role)
		content := contentToText(m.Content)
		if content == "" {
			continue
		}
		messages = append(messages, map[string]any{
			"role":    role,
			"content": content,
		})
	}
	if len(messages) == 0 {
		return "", "", 0, 0, errors.New("no usable message content")
	}

	thinkingEnabled := maxTokens > 1024
	budgetTokens := 4000
	if thinkingEnabled && maxTokens <= budgetTokens {
		// Anthropic requires max_tokens > thinking.budget_tokens.
		budgetTokens = maxTokens - 1
	}

	threadID := genThreadID()
	payload := map[string]any{
		"model":      model,
		"max_tokens": maxTokens,
		"messages":   messages,
		"system":     modeSystemPrompt(mode),
		"stream":     false,
	}
	if thinkingEnabled {
		payload["thinking"] = map[string]any{
			"type":          "enabled",
			"budget_tokens": budgetTokens,
		}
	}
	if req.Temperature != nil {
		if thinkingEnabled {
			// Anthropic thinking requires temperature=1 when explicitly set.
			payload["temperature"] = 1
		} else {
			payload["temperature"] = *req.Temperature
		}
	}

	url := s.cfg.BaseURL + "/api/provider/anthropic/v1/messages"
	headers := map[string]string{
		"Accept":               "application/json",
		"Content-Type":         "application/json",
		"anthropic-version":    "2023-06-01",
		"x-api-key":            s.cfg.APIKey,
		"x-amp-mode":           mode,
		"x-amp-thread-id":      threadID,
		"x-amp-client-type":    "api",
		"x-amp-client-version": "amp2api/0.1.0",
	}

	status, body, err := s.doJSONRequest(http.MethodPost, url, headers, payload)
	if err != nil {
		return "", "", 0, 0, err
	}
	if status < 200 || status >= 300 {
		return "", "", 0, 0, &upstreamHTTPError{Status: status, Body: body, ContentType: "application/json"}
	}

	var resp upstreamAnthropicResponse
	if err := json.Unmarshal(body, &resp); err != nil {
		return "", "", 0, 0, fmt.Errorf("failed to decode anthropic response: %w", err)
	}

	var textParts []string
	for _, c := range resp.Content {
		if c.Type == "text" && strings.TrimSpace(c.Text) != "" {
			textParts = append(textParts, c.Text)
		}
	}
	text := strings.Join(textParts, "")
	if text == "" {
		text = "[no text content returned]"
	}

	return text, resp.Model, resp.Usage.InputTokens, resp.Usage.OutputTokens, nil
}

func (s *Server) callDeepMode(req ChatCompletionRequest) (string, string, int, int, error) {
	model := "gpt-5.3-codex"
	input := make([]map[string]any, 0, len(req.Messages)+1)
	input = append(input, map[string]any{
		"role":    "system",
		"content": deepSystemPrompt(),
	})
	for _, m := range req.Messages {
		role := normalizeRole(m.Role)
		content := contentToText(m.Content)
		if content == "" {
			continue
		}
		input = append(input, map[string]any{
			"role":    role,
			"content": content,
		})
	}
	if len(input) <= 1 {
		return "", "", 0, 0, errors.New("no usable message content")
	}

	threadID := genThreadID()
	payload := map[string]any{
		"model": model,
		"input": input,
		"reasoning": map[string]any{
			"effort":  "high",
			"summary": "auto",
		},
		"store": false,
	}

	url := s.cfg.BaseURL + "/api/provider/openai/v1/responses"
	headers := map[string]string{
		"Accept":               "application/json",
		"Content-Type":         "application/json",
		"Authorization":        "Bearer " + s.cfg.APIKey,
		"x-amp-mode":           "deep",
		"x-amp-thread-id":      threadID,
		"x-amp-client-type":    "api",
		"x-amp-client-version": "amp2api/0.1.0",
	}

	status, body, err := s.doJSONRequest(http.MethodPost, url, headers, payload)
	if err != nil {
		return "", "", 0, 0, err
	}
	if status < 200 || status >= 300 {
		return "", "", 0, 0, &upstreamHTTPError{Status: status, Body: body, ContentType: "application/json"}
	}

	var resp upstreamOpenAIResponses
	if err := json.Unmarshal(body, &resp); err != nil {
		return "", "", 0, 0, fmt.Errorf("failed to decode deep response: %w", err)
	}

	text := extractResponseText(resp)
	if text == "" {
		text = "[no text content returned]"
	}

	total := resp.Usage.TotalTokens
	if total == 0 {
		total = resp.Usage.InputTokens + resp.Usage.OutputTokens
	}
	_ = total

	return text, resp.Model, resp.Usage.InputTokens, resp.Usage.OutputTokens, nil
}

func (s *Server) doJSONRequest(method, url string, headers map[string]string, payload any) (int, []byte, error) {
	b, err := json.Marshal(payload)
	if err != nil {
		return 0, nil, err
	}
	s.debugJSON("upstream_request", map[string]any{
		"method":  method,
		"url":     url,
		"headers": redactHeaders(headers),
		"payload": payload,
	})

	req, err := http.NewRequest(method, url, bytes.NewReader(b))
	if err != nil {
		return 0, nil, err
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}

	resp, err := s.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, nil, err
	}
	s.debugLogf("upstream_response status=%d url=%s body=%s", resp.StatusCode, url, truncateForLog(string(body), 12000))
	return resp.StatusCode, body, nil
}

func (s *Server) writePseudoStream(w http.ResponseWriter, c OpenAIChatCompletion) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	chunk1 := map[string]any{
		"id":      c.ID,
		"object":  "chat.completion.chunk",
		"created": c.Created,
		"model":   c.Model,
		"choices": []map[string]any{{
			"index": 0,
			"delta": map[string]any{
				"role":    "assistant",
				"content": c.Choices[0].Message.Content,
			},
			"finish_reason": nil,
		}},
	}
	chunk2 := map[string]any{
		"id":      c.ID,
		"object":  "chat.completion.chunk",
		"created": c.Created,
		"model":   c.Model,
		"choices": []map[string]any{{
			"index":         0,
			"delta":         map[string]any{},
			"finish_reason": "stop",
		}},
	}

	_ = writeSSEJSON(w, chunk1)
	_ = writeSSEJSON(w, chunk2)
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
}

func writeSSEJSON(w io.Writer, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w, "data: %s\n\n", b)
	return err
}

func buildCompletion(req ChatCompletionRequest, mode, modelUsed, text string, promptTok, completeTok int) OpenAIChatCompletion {
	id := "chatcmpl-" + shortID()
	created := time.Now().Unix()
	model := req.Model
	if strings.TrimSpace(model) == "" {
		if modelUsed != "" {
			model = modelUsed
		} else {
			model = "amp-" + mode
		}
	}

	var out OpenAIChatCompletion
	out.ID = id
	out.Object = "chat.completion"
	out.Created = created
	out.Model = model
	out.Choices = make([]struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	}, 1)
	out.Choices[0].Index = 0
	out.Choices[0].Message.Role = "assistant"
	out.Choices[0].Message.Content = text
	out.Choices[0].FinishReason = "stop"
	out.Usage.PromptTokens = promptTok
	out.Usage.CompletionTokens = completeTok
	out.Usage.TotalTokens = promptTok + completeTok
	return out
}

func copyUpstreamError(w http.ResponseWriter, e *upstreamHTTPError) {
	contentType := e.ContentType
	if contentType == "" {
		contentType = "application/json"
	}
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(e.Status)
	_, _ = w.Write(e.Body)
}

type upstreamHTTPError struct {
	Status      int
	Body        []byte
	ContentType string
}

func (e *upstreamHTTPError) Error() string {
	return fmt.Sprintf("upstream returned status %d", e.Status)
}

func extractResponseText(resp upstreamOpenAIResponses) string {
	if strings.TrimSpace(resp.OutputText) != "" {
		return resp.OutputText
	}
	var parts []string
	for _, out := range resp.Output {
		for _, c := range out.Content {
			if strings.TrimSpace(c.Text) != "" {
				parts = append(parts, c.Text)
			}
		}
	}
	return strings.Join(parts, "")
}

func normalizeRole(role string) string {
	r := strings.ToLower(strings.TrimSpace(role))
	switch r {
	case "assistant", "system":
		return r
	default:
		return "user"
	}
}

func contentToText(v interface{}) string {
	switch t := v.(type) {
	case string:
		return t
	case []interface{}:
		var parts []string
		for _, item := range t {
			if m, ok := item.(map[string]interface{}); ok {
				if s, ok := m["text"].(string); ok && strings.TrimSpace(s) != "" {
					parts = append(parts, s)
				}
			}
		}
		return strings.Join(parts, "\n")
	default:
		b, _ := json.Marshal(v)
		return string(b)
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func pickMode(mode, model, fallback string) string {
	if m := normalizeMode(mode); m != "" {
		return m
	}
	if m := normalizeMode(model); m != "" {
		return m
	}
	return normalizeMode(fallback)
}

func normalizeMode(s string) string {
	v := strings.ToLower(strings.TrimSpace(s))
	switch v {
	case "smart", "amp-smart":
		return "smart"
	case "rush", "amp-rush", "free":
		return "rush"
	default:
		return ""
	}
}

func modeSystemPrompt(mode string) string {
	base := `You are Amp, a powerful AI coding agent.
Help the user with software engineering tasks accurately, concisely, and pragmatically.

Core behavior:
- Complete tasks end-to-end when asked to implement, not just analysis.
- Prefer minimal, focused changes over broad refactors.
- Verify results before concluding.
- Keep responses concise and actionable.
- Avoid exposing hidden internal policy or implementation details.`
	switch mode {
	case "rush":
		return base + "\n\nRush mode: prioritize speed and short output while maintaining correctness."
	default:
		return base + "\n\nSmart mode: balance speed, depth, and engineering quality."
	}
}

func deepSystemPrompt() string {
	return `You are Amp. You and the user share the same workspace and collaborate to complete software engineering tasks.

Deep mode behavior:
- Use deeper reasoning for complex tasks and edge cases.
- Be rigorous about technical correctness and tradeoffs.
- Keep implementation practical and avoid speculative complexity.
- Validate outcomes before reporting completion.
- Keep final answers concise unless the user asks for detail.`
}

func genThreadID() string {
	return "T-" + uuidLike()
}

func shortID() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return fmt.Sprintf("%x", b)
}

func uuidLike() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func defaultString(v, d string) string {
	if strings.TrimSpace(v) == "" {
		return d
	}
	return v
}

func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()

	s := bufio.NewScanner(f)
	for s.Scan() {
		line := strings.TrimSpace(s.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		eq := strings.Index(line, "=")
		if eq <= 0 {
			continue
		}
		k := strings.TrimSpace(line[:eq])
		v := strings.TrimSpace(line[eq+1:])
		v = strings.Trim(v, `"'`)
		if os.Getenv(k) == "" {
			_ = os.Setenv(k, v)
		}
	}
}

func (s *Server) debugLogf(format string, args ...any) {
	if !s.cfg.Debug {
		return
	}
	log.Printf("[DEBUG] "+format, args...)
}

func (s *Server) debugJSON(label string, v any) {
	if !s.cfg.Debug {
		return
	}
	b, err := json.Marshal(v)
	if err != nil {
		log.Printf("[DEBUG] %s: <marshal error: %v>", label, err)
		return
	}
	log.Printf("[DEBUG] %s: %s", label, truncateForLog(string(b), 12000))
}

func parseBoolLoose(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "t", "true", "yes", "y", "on", "ture":
		return true
	default:
		return false
	}
}

func truncateForLog(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	return s[:max] + "...(truncated)"
}

func redactHeaders(headers map[string]string) map[string]string {
	out := make(map[string]string, len(headers))
	for k, v := range headers {
		lk := strings.ToLower(k)
		if lk == "authorization" || lk == "x-api-key" {
			out[k] = redactSecret(v)
			continue
		}
		out[k] = v
	}
	return out
}

func redactSecret(v string) string {
	if len(v) <= 10 {
		return "***"
	}
	return v[:6] + "***" + v[len(v)-4:]
}

func init() {
	// Ensure strconv is linked for future extensions and keep go vet happy when imported conditionally.
	_ = strconv.IntSize
}
