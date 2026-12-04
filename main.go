package main

import (
        "bufio"
        "bytes"
        "context"
        "crypto/rand"
        "encoding/hex"
        "encoding/json"
        "fmt"
        "io"
        "log"
        "math/big"
        "net"
        "net/http"
        "os"
        "os/signal"
        "strings"
        "syscall"
        "time"
)

// ═══════════════════════════════════════════════════════════════════════════════
// Configuration
// ═══════════════════════════════════════════════════════════════════════════════

var (
        tokens       [5]string // Up to 5 DeepSeek session tokens
        tokenCount   int
        apiKey       string // Optional proxy auth key
        listenAddr   = ":7860"
        dsBaseURL    = "https://chat.deepseek.com"
        dsAPIPrefix  = "/api/v0"
)

func loadConfig() {
        for i := 0; i < 5; i++ {
                envName := "DEEPSEEK_TOKEN"
                if i > 0 {
                        envName = fmt.Sprintf("DEEPSEEK_TOKEN%d", i+1)
                }
                if t := os.Getenv(envName); t != "" {
                        tokens[tokenCount] = t
                        tokenCount++
                }
        }
        // Also accept TOKEN env
        if tokenCount == 0 {
                if t := os.Getenv("TOKEN"); t != "" {
                        tokens[0] = t
                        tokenCount = 1
                }
        }
        // CLI-style token env vars
        for i := 0; i < 5; i++ {
                envName := "TOKEN"
                if i > 0 {
                        envName = fmt.Sprintf("TOKEN%d", i+1)
                }
                if t := os.Getenv(envName); t != "" {
                        found := false
                        for j := 0; j < tokenCount; j++ {
                                if tokens[j] == t {
                                        found = true
                                        break
                                }
                        }
                        if !found && tokenCount < 5 {
                                tokens[tokenCount] = t
                                tokenCount++
                        }
                }
        }

        if k := os.Getenv("API_KEY"); k != "" {
                apiKey = k
        }
        if k := os.Getenv("APIKEY"); k != "" {
                apiKey = k
        }
        if l := os.Getenv("LISTEN"); l != "" {
                listenAddr = l
        }
        if p := os.Getenv("PORT"); p != "" {
                listenAddr = ":" + p
        }
}

func getRandomToken() string {
        if tokenCount == 0 {
                return ""
        }
        if tokenCount == 1 {
                return tokens[0]
        }
        n, _ := rand.Int(rand.Reader, big.NewInt(int64(tokenCount)))
        return tokens[n.Int64()]
}

func randomString(n int) string {
        b := make([]byte, n)
        rand.Read(b)
        return hex.EncodeToString(b)[:n]
}

// ═══════════════════════════════════════════════════════════════════════════════
// OpenAI-Compatible Types
// ═══════════════════════════════════════════════════════════════════════════════

type ChatRequest struct {
        Model       string      `json:"model"`
        Messages    []Message   `json:"messages"`
        Stream      bool        `json:"stream"`
        Temperature *float64    `json:"temperature,omitempty"`
        TopP        *float64    `json:"top_p,omitempty"`
        MaxTokens   *int        `json:"max_tokens,omitempty"`
        Tools       []Tool      `json:"tools,omitempty"`
        ToolChoice  interface{} `json:"tool_choice,omitempty"`
}

type Message struct {
        Role       string     `json:"role"`
        Content    string     `json:"content"`
        Name       string     `json:"name,omitempty"`
        ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
        ToolCallID string     `json:"tool_call_id,omitempty"`
}

type Tool struct {
        Type     string       `json:"type"`
        Function FunctionDef  `json:"function"`
}

type FunctionDef struct {
        Name        string         `json:"name"`
        Description string         `json:"description"`
        Parameters  map[string]any `json:"parameters"`
}

type ToolCall struct {
        ID       string        `json:"id"`
        Type     string        `json:"type"`
        Function FunctionCall  `json:"function"`
}

type FunctionCall struct {
        Name      string `json:"name"`
        Arguments string `json:"arguments"`
}

type ChatCompletion struct {
        ID      string   `json:"id"`
        Object  string   `json:"object"`
        Created int64    `json:"created"`
        Model   string   `json:"model"`
        Choices []Choice `json:"choices"`
        Usage   *Usage   `json:"usage,omitempty"`
}

type Choice struct {
        Index        int      `json:"index"`
        Message      *Message `json:"message,omitempty"`
        Delta        *Delta   `json:"delta,omitempty"`
        FinishReason *string  `json:"finish_reason"`
}

type Delta struct {
        Role             string     `json:"role,omitempty"`
        Content          *string    `json:"content,omitempty"`
        ReasoningContent *string    `json:"reasoning_content,omitempty"`
        ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

type Usage struct {
        PromptTokens     int `json:"prompt_tokens"`
        CompletionTokens int `json:"completion_tokens"`
        TotalTokens      int `json:"total_tokens"`
}

type ChatCompletionChunk struct {
        ID      string        `json:"id"`
        Object  string        `json:"object"`
        Created int64         `json:"created"`
        Model   string        `json:"model"`
        Choices []ChunkChoice `json:"choices"`
}

type ChunkChoice struct {
        Index        int    `json:"index"`
        Delta        Delta  `json:"delta"`
        FinishReason *string `json:"finish_reason"`
}

type ModelList struct {
        Object string  `json:"object"`
        Data   []Model `json:"data"`
}

type Model struct {
        ID      string `json:"id"`
        Object  string `json:"object"`
        Created int64  `json:"created"`
        OwnedBy string `json:"owned_by"`
}

type ErrorResp struct {
        Error ErrorDetail `json:"error"`
}

type ErrorDetail struct {
        Message string `json:"message"`
        Type    string `json:"type"`
        Code    string `json:"code"`
}

// ═══════════════════════════════════════════════════════════════════════════════
// Model Definitions & Mapping
// ═══════════════════════════════════════════════════════════════════════════════

var modelList = []Model{
        {ID: "deepseek-chat", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-v3", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-reasoner", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-r1", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-chat-search", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-v3-search", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-reasoner-search", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
        {ID: "deepseek-r1-search", Object: "model", Created: 1700000000, OwnedBy: "deepseek"},
}

// modelAliases maps external model names to DeepSeek model IDs
var modelAliases = map[string]string{
        // OpenAI aliases
        "gpt-4o":         "deepseek-chat",
        "gpt-4o-mini":    "deepseek-chat",
        "gpt-4":          "deepseek-chat",
        "gpt-4-turbo":    "deepseek-chat",
        "gpt-3.5-turbo":  "deepseek-chat",
        "o1":             "deepseek-reasoner",
        "o1-mini":        "deepseek-reasoner",
        "o1-preview":     "deepseek-reasoner",
        "o3-mini":        "deepseek-reasoner",
        // Anthropic aliases
        "claude-3.5-sonnet": "deepseek-chat",
        "claude-3-opus":     "deepseek-chat",
        "claude-3-haiku":    "deepseek-chat",
        // Google aliases
        "gemini-pro":       "deepseek-chat",
        "gemini-2.0-flash": "deepseek-chat",
        // DeepSeek aliases
        "deepseek-v3-search":       "deepseek-chat-search",
        "deepseek-r1-search":       "deepseek-reasoner-search",
}

// resolveModel maps a model name to the canonical DeepSeek model ID
func resolveModel(model string) string {
        if alias, ok := modelAliases[model]; ok {
                return alias
        }
        // Pass through if it starts with deepseek-
        if strings.HasPrefix(model, "deepseek-") {
                return model
        }
        // Default
        return "deepseek-chat"
}

// modelConfig returns thinking_enabled and search_enabled for a model
func modelConfig(model string) (thinking bool, search bool) {
        m := resolveModel(model)
        if strings.Contains(m, "reasoner") || strings.Contains(m, "r1") {
                thinking = true
        }
        if strings.Contains(m, "search") {
                search = true
        }
        return
}

// ═══════════════════════════════════════════════════════════════════════════════
// DeepSeek API Client
// ═══════════════════════════════════════════════════════════════════════════════

var httpClient = &http.Client{
        Timeout: 10 * time.Minute,
        Transport: &http.Transport{
                MaxIdleConns:        100,
                MaxIdleConnsPerHost: 20,
                IdleConnTimeout:     90 * time.Second,
                DialContext: (&net.Dialer{
                        Timeout:   30 * time.Second,
                        KeepAlive: 30 * time.Second,
                }).DialContext,
        },
}

// dsRequest makes an authenticated request to the DeepSeek API
func dsRequest(ctx context.Context, method, path string, body any, token string, powHeader string) (*http.Response, error) {
        var reqBody io.Reader
        if body != nil {
                b, err := json.Marshal(body)
                if err != nil {
                        return nil, err
                }
                reqBody = bytes.NewReader(b)
        }

        req, err := http.NewRequestWithContext(ctx, method, dsBaseURL+dsAPIPrefix+path, reqBody)
        if err != nil {
                return nil, err
        }

        // Headers matching the DeepSeek Android app
        req.Header.Set("Host", "chat.deepseek.com")
        req.Header.Set("User-Agent", "DeepSeek/1.8.0 Android/35")
        req.Header.Set("Accept", "application/json")
        req.Header.Set("Content-Type", "application/json")
        req.Header.Set("Authorization", "Bearer "+token)
        req.Header.Set("x-client-platform", "android")
        req.Header.Set("x-client-version", "1.8.0")
        req.Header.Set("x-client-locale", "en_US")
        req.Header.Set("accept-charset", "UTF-8")

        if powHeader != "" {
                req.Header.Set("x-ds-pow-response", powHeader)
        }

        return httpClient.Do(req)
}

// dsCreateSession creates a new chat session and returns the session ID
func dsCreateSession(ctx context.Context, token string) (string, error) {
        resp, err := dsRequest(ctx, "POST", "/chat_session/create", map[string]any{}, token, "")
        if err != nil {
                return "", fmt.Errorf("create session: %w", err)
        }
        defer resp.Body.Close()

        var result map[string]any
        if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
                return "", fmt.Errorf("decode session response: %w", err)
        }

        // Navigate: data.biz_data.chat_session.id
        data, _ := result["data"].(map[string]any)
        bizData, _ := data["biz_data"].(map[string]any)
        chatSession, _ := bizData["chat_session"].(map[string]any)
        sessionID, _ := chatSession["id"].(string)
        if sessionID == "" {
                return "", fmt.Errorf("empty session id in response: %v", result)
        }
        return sessionID, nil
}

// dsDeleteSession deletes a chat session
func dsDeleteSession(ctx context.Context, token, sessionID string) {
        body := map[string]any{"chat_session_id": sessionID}
        resp, err := dsRequest(ctx, "POST", "/chat_session/delete", body, token, "")
        if err != nil {
                return
        }
        io.Copy(io.Discard, resp.Body)
        resp.Body.Close()
}

// dsGetPowChallenge requests a PoW challenge and solves it
func dsGetPowChallenge(ctx context.Context, token, targetPath string) (string, error) {
        resp, err := dsRequest(ctx, "POST", "/chat/create_pow_challenge",
                map[string]any{"target_path": targetPath}, token, "")
        if err != nil {
                return "", fmt.Errorf("pow challenge request: %w", err)
        }
        defer resp.Body.Close()

        var result map[string]any
        if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
                return "", fmt.Errorf("decode pow response: %w", err)
        }

        data, _ := result["data"].(map[string]any)
        bizData, _ := data["biz_data"].(map[string]any)
        challenge, _ := bizData["challenge"].(map[string]any)
        if challenge == nil {
                // Some accounts/regions may not require PoW
                return "", nil
        }

        powChallenge := &PowChallenge{
                Algorithm:  strVal(challenge["algorithm"]),
                Challenge:  strVal(challenge["challenge"]),
                Salt:       strVal(challenge["salt"]),
                ExpireAt:   int64Val(challenge["expire_at"]),
                Difficulty: int64Val(challenge["difficulty"]),
                Signature:  strVal(challenge["signature"]),
                TargetPath: strVal(challenge["target_path"]),
        }

        if powChallenge.Algorithm == "" {
                return "", nil
        }

        powHeader, err := SolveAndBuildHeader(ctx, powChallenge)
        if err != nil {
                return "", fmt.Errorf("solve pow: %w", err)
        }
        return powHeader, nil
}

// dsChatCompletion sends a chat completion request to DeepSeek and returns the raw response
func dsChatCompletion(ctx context.Context, token, sessionID, prompt string, thinkingEnabled, searchEnabled bool, powHeader string) (*http.Response, error) {
        payload := map[string]any{
                "chat_session_id":   sessionID,
                "parent_message_id": nil,
                "prompt":            prompt,
                "ref_file_ids":      []any{},
                "thinking_enabled":  thinkingEnabled,
                "search_enabled":    searchEnabled,
        }

        return dsRequest(ctx, "POST", "/chat/completion", payload, token, powHeader)
}

// ═══════════════════════════════════════════════════════════════════════════════
// SSE Parsing for DeepSeek's JSON Patch Protocol
// ═══════════════════════════════════════════════════════════════════════════════

// ContentPart represents a piece of extracted content (text or thinking)
type ContentPart struct {
        Text string
        Type string // "thinking" or "text"
}

// parseDeepSeekSSE parses the custom DeepSeek SSE stream and emits OpenAI-compatible chunks.
// When hasTools is true, it uses the StructuredResponseStreamParser to incrementally
// parse structured JSON tool responses, streaming "final" content while buffering
// tool_call plans until complete.
func parseDeepSeekSSE(ctx context.Context, body io.Reader, model string, thinkingEnabled bool, hasTools bool, flusher http.Flusher, w http.ResponseWriter) {
        scanner := bufio.NewScanner(body)
        scanner.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)

        chatID := "chatcmpl-" + randomString(24)
        created := time.Now().Unix()
        currentFragmentType := "text"
        if thinkingEnabled {
                currentFragmentType = "thinking"
        }

        var (
                fullText     strings.Builder
                fullThinking strings.Builder
        )

        // Tool stream parser for structured JSON output
        var toolParser *StructuredResponseStreamParser
        var toolBuf strings.Builder // fallback buffer if parser can't stream
        if hasTools {
                toolParser = NewStructuredResponseStreamParser()
        }

        sendDelta := func(content *string, reasoning *string, finishReason *string) {
                delta := Delta{}
                if content != nil {
                        delta.Content = content
                }
                if reasoning != nil {
                        delta.ReasoningContent = reasoning
                }

                chunk := ChatCompletionChunk{
                        ID:      chatID,
                        Object:  "chat.completion.chunk",
                        Created: created,
                        Model:   model,
                        Choices: []ChunkChoice{
                                {
                                        Index:        0,
                                        Delta:        delta,
                                        FinishReason: finishReason,
                                },
                        },
                }
                data, _ := json.Marshal(chunk)
                fmt.Fprintf(w, "data: %s\n\n", data)
                if flusher != nil {
                        flusher.Flush()
                }
        }

        // Send initial role delta
        roleDelta := Delta{Role: "assistant"}
        roleChunk := ChatCompletionChunk{
                ID:      chatID,
                Object:  "chat.completion.chunk",
                Created: created,
                Model:   model,
                Choices: []ChunkChoice{{Index: 0, Delta: roleDelta}},
        }
        data, _ := json.Marshal(roleChunk)
        fmt.Fprintf(w, "data: %s\n\n", data)
        if flusher != nil {
                flusher.Flush()
        }

        // Handle tool calls found by the stream parser
        emitToolCalls := func(calls []streamToolCall) {
                openaiCalls := toOpenAIToolCalls(calls)
                finishReason := "tool_calls"
                msg := &Message{
                        Role:      "assistant",
                        Content:   "",
                        ToolCalls: openaiCalls,
                }
                completion := ChatCompletion{
                        ID:      chatID,
                        Object:  "chat.completion",
                        Created: created,
                        Model:   model,
                        Choices: []Choice{{
                                Index:        0,
                                Message:      msg,
                                FinishReason: &finishReason,
                        }},
                }
                data, _ := json.Marshal(completion)
                fmt.Fprintf(w, "data: %s\n\n", data)
                if flusher != nil {
                        flusher.Flush()
                }
        }

        for scanner.Scan() {
                select {
                case <-ctx.Done():
                        break
                default:
                }

                line := strings.TrimSpace(scanner.Text())
                if line == "" {
                        continue
                }
                if !strings.HasPrefix(line, "data:") {
                        continue
                }

                dataStr := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
                if dataStr == "[DONE]" {
                        break
                }

                var chunk map[string]any
                if err := json.Unmarshal([]byte(dataStr), &chunk); err != nil {
                        continue
                }

                // Check for error
                if errMsg, ok := chunk["error"]; ok {
                        log.Printf("[SSE] Error from DeepSeek: %v", errMsg)
                        break
                }

                // Extract content parts from the chunk
                parts, finished, nextType := extractContentParts(chunk, thinkingEnabled, currentFragmentType)
                currentFragmentType = nextType

                if hasTools && toolParser != nil {
                        // Feed text content to the structured stream parser
                        for _, p := range parts {
                                if p.Type == "thinking" {
                                        fullThinking.WriteString(p.Text)
                                } else {
                                        // Feed to stream parser for incremental parsing
                                        streamText, streamCalls := toolParser.Feed(p.Text)
                                        if streamText != "" {
                                                // "final" action content - stream it directly
                                                sendDelta(strPtr(streamText), nil, nil)
                                        }
                                        if len(streamCalls) > 0 {
                                                // "tool_call" action - emit tool calls
                                                emitToolCalls(streamCalls)
                                        }
                                        // Also keep a full buffer as fallback
                                        toolBuf.WriteString(p.Text)
                                }
                        }
                        if finished {
                                // If the stream parser didn't find structured output,
                                // fall back to full-text parsing
                                if !toolParser.emittedCalls && !toolParser.done {
                                        fullToolText := toolBuf.String()
                                        plan := ParseToolResponse(fullToolText)
                                        if plan.Action == "tool_call" && len(plan.ToolCalls) > 0 {
                                                emitStreamToolCallPlan(plan, chatID, created, model, w, flusher)
                                        } else {
                                                // No tool calls found, stream all buffered content
                                                content := plan.Content
                                                if content == "" {
                                                        content = stripStructuredJSON(fullToolText)
                                                }
                                                if fullThinking.Len() > 0 {
                                                        sendDelta(nil, strPtr(fullThinking.String()), nil)
                                                }
                                                if content != "" {
                                                        sendDelta(strPtr(content), nil, nil)
                                                }
                                                fr := "stop"
                                                sendDelta(nil, nil, &fr)
                                        }
                                } else if toolParser.action == "final" {
                                        // Structured "final" response was being streamed
                                        fr := "stop"
                                        sendDelta(nil, nil, &fr)
                                }
                        }
                } else {
                        // Stream content directly (no tools)
                        for _, p := range parts {
                                if p.Type == "thinking" {
                                        trimmed := trimContinuationOverlap(fullThinking.String(), p.Text)
                                        if trimmed != "" {
                                                fullThinking.WriteString(trimmed)
                                                sendDelta(nil, strPtr(trimmed), nil)
                                        }
                                } else {
                                        trimmed := trimContinuationOverlap(fullText.String(), p.Text)
                                        if trimmed != "" {
                                                fullText.WriteString(trimmed)
                                                sendDelta(strPtr(trimmed), nil, nil)
                                        }
                                }
                        }
                        if finished {
                                fr := "stop"
                                sendDelta(nil, nil, &fr)
                        }
                }
        }

        fmt.Fprintf(w, "data: [DONE]\n\n")
        if flusher != nil {
                flusher.Flush()
        }
}

// emitStreamToolCallPlan emits a ToolCallPlan as an SSE data event
func emitStreamToolCallPlan(plan ToolCallPlan, chatID string, created int64, model string, w http.ResponseWriter, flusher http.Flusher) {
        finishReason := "tool_calls"
        msg := &Message{
                Role:      "assistant",
                Content:   "",
                ToolCalls: plan.ToolCalls,
        }
        completion := ChatCompletion{
                ID:      chatID,
                Object:  "chat.completion",
                Created: created,
                Model:   model,
                Choices: []Choice{{
                        Index:        0,
                        Message:      msg,
                        FinishReason: &finishReason,
                }},
        }
        data, _ := json.Marshal(completion)
        fmt.Fprintf(w, "data: %s\n\n", data)
        if flusher != nil {
                flusher.Flush()
        }
}

// extractContentParts parses a single SSE chunk from DeepSeek and returns content parts.
// DeepSeek uses a JSON Patch-like protocol with "p" (path), "o" (operation), "v" (value).
func extractContentParts(chunk map[string]any, thinkingEnabled bool, currentType string) ([]ContentPart, bool, string) {
        v, ok := chunk["v"]
        if !ok {
                // Check for status in the chunk itself
                if status, ok := chunk["p"]; ok {
                        if statusStr, ok := status.(string); ok && isStatusPath(statusStr) {
                                if val, ok := chunk["v"]; ok {
                                        if s, ok := val.(string); ok && strings.EqualFold(strings.TrimSpace(s), "FINISHED") {
                                                return nil, true, currentType
                                        }
                                }
                        }
                }
                return nil, false, currentType
        }

        path, _ := chunk["p"].(string)
        newType := currentType
        var parts []ContentPart

        // Handle full response object (initial snapshot)
        if path == "" || path == "response" {
                switch val := v.(type) {
                case map[string]any:
                        parts, newType = extractFromResponseObject(val, thinkingEnabled, currentType)
                case []any:
                        // Batch operations
                        for _, item := range val {
                                if m, ok := item.(map[string]any); ok {
                                        subParts, finished, nt := extractContentParts(m, thinkingEnabled, newType)
                                        newType = nt
                                        parts = append(parts, subParts...)
                                        if finished {
                                                return parts, true, newType
                                        }
                                }
                        }
                case string:
                        if val == "FINISHED" {
                                return nil, true, newType
                        }
                        // Empty-path string values are token-level content deltas
                        // (DeepSeek sends these for incremental content after the initial fragment)
                        if val != "" {
                                return []ContentPart{{Text: val, Type: currentType}}, false, currentType
                        }
                }
                return parts, false, newType
        }

        // Status path
        if isStatusPath(path) {
                if s, ok := v.(string); ok && strings.EqualFold(strings.TrimSpace(s), "FINISHED") {
                        return nil, true, newType
                }
                return nil, false, newType
        }

        // Direct content paths (simpler format)
        if path == "response/content" {
                if s, ok := v.(string); ok && s != "" {
                        return []ContentPart{{Text: s, Type: "text"}}, false, "text"
                }
        }
        if path == "response/thinking_content" {
                if s, ok := v.(string); ok && s != "" {
                        pt := "thinking"
                        if currentType == "text" {
                                pt = "text"
                        }
                        return []ContentPart{{Text: s, Type: pt}}, false, currentType
                }
        }

        // Fragment-based paths: response/fragments/-1/content
        if strings.Contains(path, "response/fragments") && strings.Contains(path, "/content") {
                if s, ok := v.(string); ok && s != "" {
                        pt := newType
                        if newType == "" {
                                pt = "text"
                        }
                        return []ContentPart{{Text: s, Type: pt}}, false, newType
                }
        }

        // Fragment append: new fragment added
        if path == "response/fragments" {
                op, _ := chunk["o"].(string)
                if strings.EqualFold(op, "APPEND") {
                        if frags, ok := v.([]any); ok {
                                for _, frag := range frags {
                                        if m, ok := frag.(map[string]any); ok {
                                                typeName, _ := m["type"].(string)
                                                content, _ := m["content"].(string)
                                                typeName = strings.ToUpper(typeName)
                                                switch typeName {
                                                case "THINK", "THINKING":
                                                        newType = "thinking"
                                                        if content != "" {
                                                                parts = append(parts, ContentPart{Text: content, Type: "thinking"})
                                                        }
                                                case "RESPONSE":
                                                        newType = "text"
                                                        if content != "" {
                                                                parts = append(parts, ContentPart{Text: content, Type: "text"})
                                                        }
                                                }
                                        }
                                }
                        }
                }
                return parts, false, newType
        }

        return nil, false, newType
}

// extractFromResponseObject extracts content from a full response object
func extractFromResponseObject(obj map[string]any, thinkingEnabled bool, currentType string) ([]ContentPart, string) {
        resp := obj
        if wrapped, ok := obj["response"].(map[string]any); ok {
                resp = wrapped
        }
        fragments, _ := resp["fragments"].([]any)
        if fragments == nil {
                return nil, currentType
        }

        var parts []ContentPart
        newType := currentType
        for _, frag := range fragments {
                m, ok := frag.(map[string]any)
                if !ok {
                        continue
                }
                typeName, _ := m["type"].(string)
                content, _ := m["content"].(string)
                typeName = strings.ToUpper(typeName)
                switch typeName {
                case "THINK", "THINKING":
                        newType = "thinking"
                        if content != "" {
                                parts = append(parts, ContentPart{Text: content, Type: "thinking"})
                        }
                case "RESPONSE":
                        newType = "text"
                        if content != "" {
                                parts = append(parts, ContentPart{Text: content, Type: "text"})
                        }
                }
        }
        return parts, newType
}

func isStatusPath(path string) bool {
        return path == "response/status" || path == "status" || path == "quasi_status"
}

// trimContinuationOverlap handles DeepSeek's occasional re-sending of already-seen content
func trimContinuationOverlap(existing, incoming string) string {
        if incoming == "" {
                return ""
        }
        if existing == "" {
                return incoming
        }
        // If incoming starts with existing, it's a full snapshot - return only the new part
        if len(incoming) >= 32 && strings.HasPrefix(incoming, existing) {
                return incoming[len(existing):]
        }
        // If existing starts with incoming, incoming is a subset - skip
        if len(incoming) >= 32 && strings.HasPrefix(existing, incoming) {
                return ""
        }
        return incoming
}

// ═══════════════════════════════════════════════════════════════════════════════
// Message Conversion: OpenAI Messages → DeepSeek Prompt
// ═══════════════════════════════════════════════════════════════════════════════

// messagesToPrompt converts OpenAI-style messages to a single DeepSeek prompt string.
// DeepSeek web chat takes a single prompt field, so we flatten the conversation.
func messagesToPrompt(messages []Message) string {
        var sb strings.Builder
        for i, msg := range messages {
                if i > 0 {
                        sb.WriteString("\n\n")
                }
                switch msg.Role {
                case "system":
                        sb.WriteString("System: ")
                        sb.WriteString(msg.Content)
                case "user":
                        sb.WriteString("Human: ")
                        sb.WriteString(msg.Content)
                case "assistant":
                        sb.WriteString("Assistant: ")
                        sb.WriteString(msg.Content)
                case "tool":
                        sb.WriteString("Human: [Tool Result")
                        if msg.Name != "" {
                                sb.WriteString(" for ")
                                sb.WriteString(msg.Name)
                        }
                        sb.WriteString("] ")
                        sb.WriteString(msg.Content)
                default:
                        sb.WriteString(msg.Role)
                        sb.WriteString(": ")
                        sb.WriteString(msg.Content)
                }
        }
        if len(messages) > 0 && messages[len(messages)-1].Role != "assistant" {
                sb.WriteString("\n\nAssistant: ")
        }
        return sb.String()
}

// ═══════════════════════════════════════════════════════════════════════════════
// Non-Streaming Response Collection
// ═══════════════════════════════════════════════════════════════════════════════

// collectNonStreamResponse reads the entire SSE stream and returns the full text + thinking
func collectNonStreamResponse(ctx context.Context, body io.Reader, thinkingEnabled bool) (text string, thinking string) {
        scanner := bufio.NewScanner(body)
        scanner.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)

        var textBuf, thinkBuf strings.Builder
        currentType := "text"
        if thinkingEnabled {
                currentType = "thinking"
        }

        for scanner.Scan() {
                select {
                case <-ctx.Done():
                        break
                default:
                }

                line := strings.TrimSpace(scanner.Text())
                if line == "" || !strings.HasPrefix(line, "data:") {
                        continue
                }
                dataStr := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
                if dataStr == "[DONE]" {
                        break
                }

                var chunk map[string]any
                if err := json.Unmarshal([]byte(dataStr), &chunk); err != nil {
                        continue
                }

                parts, finished, nextType := extractContentParts(chunk, thinkingEnabled, currentType)
                currentType = nextType

                for _, p := range parts {
                        if p.Type == "thinking" {
                                trimmed := trimContinuationOverlap(thinkBuf.String(), p.Text)
                                thinkBuf.WriteString(trimmed)
                        } else {
                                trimmed := trimContinuationOverlap(textBuf.String(), p.Text)
                                textBuf.WriteString(trimmed)
                        }
                }
                if finished {
                        break
                }
        }

        return textBuf.String(), thinkBuf.String()
}

// ═══════════════════════════════════════════════════════════════════════════════
// HTTP Handlers
// ═══════════════════════════════════════════════════════════════════════════════

// checkAuth validates the Bearer token if API_KEY is configured
func checkAuth(r *http.Request) bool {
        if apiKey == "" {
                return true
        }
        auth := r.Header.Get("Authorization")
        if auth == "" {
                return false
        }
        token := strings.TrimPrefix(auth, "Bearer ")
        return token == apiKey
}

func handleModels(w http.ResponseWriter, r *http.Request) {
        if !checkAuth(r) {
                writeError(w, 401, "Unauthorized", "authentication_error", "invalid_api_key")
                return
        }
        writeJSON(w, 200, ModelList{Object: "list", Data: modelList})
}

func handleChatCompletions(w http.ResponseWriter, r *http.Request) {
        if !checkAuth(r) {
                writeError(w, 401, "Unauthorized", "authentication_error", "invalid_api_key")
                return
        }

        if tokenCount == 0 {
                writeError(w, 500, "No DeepSeek tokens configured", "server_error", "no_tokens")
                return
        }

        var req ChatRequest
        if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
                writeError(w, 400, "Invalid request body: "+err.Error(), "invalid_request_error", "invalid_json")
                return
        }

        if len(req.Messages) == 0 {
                writeError(w, 400, "Messages array is empty", "invalid_request_error", "empty_messages")
                return
        }

        model := resolveModel(req.Model)
        thinkingEnabled, searchEnabled := modelConfig(req.Model)
        hasTools := hasToolUsage(req.Messages, req.Tools)

        // Process messages
        var processedMessages []Message

        if hasTools {
                // Use the structured tool adapter to build messages with tool instructions
                processedMessages = buildToolMessages(req.Tools, req.Messages, req.ToolChoice)
        } else {
                // Standard processing: extract system prompt
                var systemPrompt string
                var filteredMessages []Message
                for _, msg := range req.Messages {
                        if msg.Role == "system" {
                                systemPrompt += msg.Content + "\n"
                        } else {
                                filteredMessages = append(filteredMessages, msg)
                        }
                }
                if systemPrompt != "" {
                        systemPrompt = strings.TrimSpace(systemPrompt)
                }
                if systemPrompt != "" {
                        filteredMessages = append([]Message{{Role: "system", Content: systemPrompt}}, filteredMessages...)
                }
                processedMessages = filteredMessages
        }

        prompt := messagesToPrompt(processedMessages)

        // Get a random token
        token := getRandomToken()

        // Create session
        ctx, cancel := context.WithTimeout(r.Context(), 5*time.Minute)
        defer cancel()

        sessionID, err := dsCreateSession(ctx, token)
        if err != nil {
                log.Printf("[ERROR] Create session: %v", err)
                writeError(w, 502, "Failed to create session: "+err.Error(), "server_error", "session_error")
                return
        }
        defer dsDeleteSession(context.Background(), token, sessionID)

        // Get PoW challenge and solve
        powHeader, err := dsGetPowChallenge(ctx, token, "/api/v0/chat/completion")
        if err != nil {
                log.Printf("[WARN] PoW challenge failed (continuing without): %v", err)
                powHeader = ""
        }

        // Make chat completion request
        resp, err := dsChatCompletion(ctx, token, sessionID, prompt, thinkingEnabled, searchEnabled, powHeader)
        if err != nil {
                log.Printf("[ERROR] Chat completion: %v", err)
                writeError(w, 502, "Failed to get completion: "+err.Error(), "server_error", "completion_error")
                return
        }
        defer resp.Body.Close()

        if resp.StatusCode != http.StatusOK {
                body, _ := io.ReadAll(resp.Body)
                log.Printf("[ERROR] DeepSeek returned status %d: %s", resp.StatusCode, string(body))
                writeError(w, resp.StatusCode, "DeepSeek returned error: "+string(body), "upstream_error", "deepseek_error")
                return
        }

        chatID := "chatcmpl-" + randomString(24)
        created := time.Now().Unix()

        if req.Stream || hasTools {
                // Streaming response
                w.Header().Set("Content-Type", "text/event-stream")
                w.Header().Set("Cache-Control", "no-cache")
                w.Header().Set("Connection", "keep-alive")
                w.Header().Set("X-Accel-Buffering", "no")

                flusher, canFlush := w.(http.Flusher)

                if hasTools && !req.Stream {
                        // Non-stream but has tools: collect full response, then parse for tool calls
                        text, thinking := collectNonStreamResponse(ctx, resp.Body, thinkingEnabled)

                        plan := ParseToolResponse(text)
                        if plan.Action == "tool_call" && len(plan.ToolCalls) > 0 {
                                finishReason := "tool_calls"
                                msg := &Message{
                                        Role:      "assistant",
                                        Content:   stripStructuredJSON(text),
                                        ToolCalls: plan.ToolCalls,
                                }
                                completion := ChatCompletion{
                                        ID:      chatID,
                                        Object:  "chat.completion",
                                        Created: created,
                                        Model:   model,
                                        Choices: []Choice{{
                                                Index:        0,
                                                Message:      msg,
                                                FinishReason: &finishReason,
                                        }},
                                }
                                writeJSON(w, 200, completion)
                                return
                        }

                        // No tool calls found, return as normal completion
                        content := plan.Content
                        if content == "" {
                                content = stripStructuredJSON(text)
                        }
                        finishReason := "stop"
                        msg := &Message{Role: "assistant", Content: content}
                        completion := ChatCompletion{
                                ID:      chatID,
                                Object:  "chat.completion",
                                Created: created,
                                Model:   model,
                                Choices: []Choice{{
                                        Index:        0,
                                        Message:      msg,
                                        FinishReason: &finishReason,
                                }},
                        }
                        // Add thinking content if present
                        if thinking != "" {
                                msg.Content = content
                                if thinkingEnabled {
                                        msg.Content = "<think " + thinking + "</think " + content
                                }
                        }
                        writeJSON(w, 200, completion)
                        return
                }

                // Stream the SSE response (with tool parser if tools present)
                parseDeepSeekSSE(ctx, resp.Body, model, thinkingEnabled, hasTools, flusher, w)
                if canFlush {
                        flusher.Flush()
                }
        } else {
                // Non-streaming response
                text, thinking := collectNonStreamResponse(ctx, resp.Body, thinkingEnabled)

                finishReason := "stop"
                msg := &Message{Role: "assistant"}

                if thinking != "" && thinkingEnabled {
                        msg.Content = "<think " + thinking + "</think " + text
                } else {
                        msg.Content = text
                }

                completion := ChatCompletion{
                        ID:      chatID,
                        Object:  "chat.completion",
                        Created: created,
                        Model:   model,
                        Choices: []Choice{{
                                Index:        0,
                                Message:      msg,
                                FinishReason: &finishReason,
                        }},
                }
                writeJSON(w, 200, completion)
        }
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
        w.Header().Set("Content-Type", "application/json")
        w.Write([]byte(`"ok"`))
}

func handleRoot(w http.ResponseWriter, r *http.Request) {
        info := map[string]any{
                "service":   "deepseek-2api",
                "version":   "1.0.0",
                "endpoints": []string{"/v1/chat/completions", "/v1/models", "/health"},
        }
        writeJSON(w, 200, info)
}

// ═══════════════════════════════════════════════════════════════════════════════
// Utility Functions
// ═══════════════════════════════════════════════════════════════════════════════

func writeJSON(w http.ResponseWriter, status int, v any) {
        w.Header().Set("Content-Type", "application/json")
        w.WriteHeader(status)
        json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, message, errType, code string) {
        writeJSON(w, status, ErrorResp{
                Error: ErrorDetail{Message: message, Type: errType, Code: code},
        })
}

func strPtr(s string) *string { return &s }

func strVal(v any) string {
        s, _ := v.(string)
        return s
}

func int64Val(v any) int64 {
        switch n := v.(type) {
        case float64:
                return int64(n)
        case int:
                return int64(n)
        case int64:
                return n
        case json.Number:
                i, _ := n.Int64()
                return i
        default:
                return 0
        }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════

// panicRecovery wraps an http.Handler with panic recovery
func panicRecovery(next http.Handler) http.Handler {
        return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
                defer func() {
                        if err := recover(); err != nil {
                                log.Printf("[PANIC] Recovered: %v", err)
                                writeError(w, 500, "Internal server error", "server_error", "panic")
                        }
                }()
                next.ServeHTTP(w, r)
        })
}

func main() {
        // Ignore SIGPIPE to prevent crashes when client disconnects mid-stream
        signal.Ignore(syscall.SIGPIPE)

        loadConfig()

        if tokenCount == 0 {
                log.Println("[WARN] No DEEPSEEK_TOKEN configured! Set DEEPSEEK_TOKEN env var.")
        } else {
                log.Printf("[INFO] Loaded %d DeepSeek token(s)", tokenCount)
        }

        mux := http.NewServeMux()
        mux.HandleFunc("/v1/chat/completions", handleChatCompletions)
        mux.HandleFunc("/v1/models", handleModels)
        mux.HandleFunc("/health", handleHealth)
        mux.HandleFunc("/", handleRoot)

        log.Printf("[INFO] deepseek-2api starting on %s", listenAddr)
        if err := http.ListenAndServe(listenAddr, panicRecovery(mux)); err != nil {
                log.Fatalf("[FATAL] Server failed: %v", err)
        }
}
