package main

import (
	"encoding/json"
	"fmt"
	"log"
	"regexp"
	"strings"
	"time"
)

// ═══════════════════════════════════════════════════════════════════════════════
// Tool Calling via Structured JSON Prompt Engineering
// ═══════════════════════════════════════════════════════════════════════════════
//
// DeepSeek web chat does not support native tool/function calling,
// so we inject tool definitions as structured JSON instructions and parse
// the model's output for structured tool call JSON.
//
// This adapter is based on the windsurf-proxy-go pattern:
//   - Structured JSON-only output format (no ##TOOL_CALL## markers)
//   - Incremental stream parser that can stream "final" content while
//     buffering tool_call plans until complete
//   - Proper JSON object extraction via bracket matching (not regex)
//   - tool_choice support (required/none/auto/named function)
//   - Legacy <tool Name {json}> fallback parsing
//   - Multi-part content extraction (OpenAI array content format)

// ─── Internal Types ───

// streamToolCall is the internal representation of a parsed tool call
// from the structured JSON adapter. It gets converted to the OpenAI-compatible
// ToolCall type at the boundary.
type streamToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"` // JSON string
}

// ToolCallPlan represents the parsed result from model output.
type ToolCallPlan struct {
	Action    string `json:"action"` // "tool_call" or "final"
	ToolCalls []ToolCall
	Content   string `json:"content"`
}

// toOpenAIToolCalls converts internal streamToolCalls to OpenAI-compatible ToolCalls.
func toOpenAIToolCalls(calls []streamToolCall) []ToolCall {
	if len(calls) == 0 {
		return nil
	}
	result := make([]ToolCall, len(calls))
	for i, c := range calls {
		result[i] = ToolCall{
			ID:   c.ID,
			Type: "function",
			Function: FunctionCall{
				Name:      c.Name,
				Arguments: c.Arguments,
			},
		}
	}
	return result
}

// ─── Structured Response Stream Parser ───

var (
	streamActionPattern  = regexp.MustCompile(`"action"\s*:\s*"(final|tool_calls?)"`)
	streamContentPattern = regexp.MustCompile(`"content"\s*:\s*"`)
)

// StructuredResponseStreamParser incrementally parses the JSON-only response
// format used by buildToolMessages. It can stream "final" content before the
// whole JSON object closes, while still buffering tool_call plans until the
// full object is available.
type StructuredResponseStreamParser struct {
	raw string

	jsonStart int
	action    string

	contentStart int
	contentScan  int
	contentEmit  int

	escaped       bool
	unicodeDigits int

	done         bool
	emittedCalls bool
}

// NewStructuredResponseStreamParser creates a parser for tool-adapted stream output.
func NewStructuredResponseStreamParser() *StructuredResponseStreamParser {
	return &StructuredResponseStreamParser{
		jsonStart:    -1,
		contentStart: -1,
	}
}

// Feed consumes a streamed text delta and returns any user-visible text plus
// any fully-parsed tool calls detected so far.
func (p *StructuredResponseStreamParser) Feed(delta string) (string, []streamToolCall) {
	if delta == "" {
		return "", nil
	}
	p.raw += delta
	if p.done {
		return "", nil
	}

	if p.jsonStart < 0 {
		if idx := strings.IndexByte(p.raw, '{'); idx >= 0 {
			p.jsonStart = idx
		}
	}
	if p.jsonStart < 0 {
		return "", nil
	}

	p.detectAction()

	if p.action == "final" {
		p.detectContentStart()
		if p.contentStart >= 0 {
			return p.decodeAvailableFinalContent(), nil
		}
	}

	if (p.action == "tool_call" || p.action == "tool_calls") && !p.emittedCalls {
		if jsonText, _, ok := extractJSONObject(p.raw, p.jsonStart); ok {
			if calls, ok := decodeStructuredToolPlan(jsonText); ok && len(calls) > 0 {
				p.done = true
				p.emittedCalls = true
				return "", calls
			}
		}
	}

	return "", nil
}

func (p *StructuredResponseStreamParser) detectAction() {
	if p.action != "" || p.jsonStart < 0 {
		return
	}
	if matches := streamActionPattern.FindStringSubmatch(p.raw[p.jsonStart:]); len(matches) == 2 {
		p.action = matches[1]
	}
}

func (p *StructuredResponseStreamParser) detectContentStart() {
	if p.action != "final" || p.contentStart >= 0 || p.jsonStart < 0 {
		return
	}
	if loc := streamContentPattern.FindStringIndex(p.raw[p.jsonStart:]); loc != nil {
		p.contentStart = p.jsonStart + loc[1]
		p.contentScan = p.contentStart
		p.contentEmit = p.contentStart
	}
}

func (p *StructuredResponseStreamParser) decodeAvailableFinalContent() string {
	if p.contentStart < 0 || p.done {
		return ""
	}

	safeEnd := p.contentEmit
	i := p.contentScan
	for i < len(p.raw) {
		ch := p.raw[i]

		if p.unicodeDigits > 0 {
			p.unicodeDigits--
			i++
			if p.unicodeDigits == 0 {
				safeEnd = i
			}
			continue
		}

		if p.escaped {
			p.escaped = false
			if ch == 'u' {
				p.unicodeDigits = 4
				i++
				continue
			}
			i++
			safeEnd = i
			continue
		}

		switch ch {
		case '\\':
			p.escaped = true
			i++
		case '"':
			p.contentScan = i + 1
			p.done = true
			return p.decodeJSONStringChunk(safeEnd)
		default:
			i++
			safeEnd = i
		}
	}

	p.contentScan = i
	return p.decodeJSONStringChunk(safeEnd)
}

func (p *StructuredResponseStreamParser) decodeJSONStringChunk(safeEnd int) string {
	if safeEnd <= p.contentEmit {
		return ""
	}
	rawChunk := p.raw[p.contentEmit:safeEnd]
	p.contentEmit = safeEnd

	var decoded string
	if err := json.Unmarshal([]byte(`"`+rawChunk+`"`), &decoded); err != nil {
		return ""
	}
	return decoded
}

// ─── Tool Prompt Instruction ───

// toolCallInstruction is the structured JSON-only instruction format injected into prompts.
const toolCallInstruction = `
Return exactly one JSON object and nothing else.

Tool call:
{"action":"tool_call","tool_calls":[{"name":"TOOL_NAME","arguments":{"param":"value"}}]}

Final answer:
{"action":"final","content":"your answer here"}

Tools:
%s

%s

Rules: JSON only. No markdown. Arguments must match each tool schema.
`

// summarizeTool summarizes a single tool definition compactly.
func summarizeTool(tool Tool) string {
	funcDef := tool.Function
	name := funcDef.Name
	if name == "" {
		name = "unknown"
	}

	lines := []string{fmt.Sprintf("- %s", name)}
	if funcDef.Description != "" {
		lines[0] += ": " + funcDef.Description
	}
	if len(funcDef.Parameters) > 0 {
		if schema, err := json.MarshalIndent(funcDef.Parameters, "", "  "); err == nil {
			lines = append(lines, "  parameters schema:")
			for _, line := range strings.Split(string(schema), "\n") {
				lines = append(lines, "  "+line)
			}
		}
	}
	return strings.Join(lines, "\n")
}

// ─── Build Tool Messages ───

// buildToolMessages converts an OpenAI chat request with tools into a flat
// message list with structured JSON tool-calling instructions injected.
// It handles:
//   - Tool definitions → system prompt instruction injection
//   - tool_choice → instruction reinforcement
//   - assistant tool_calls → structured JSON text
//   - tool results → user messages with [Tool result] prefix
//   - Multi-part content extraction
func buildToolMessages(tools []Tool, messages []Message, toolChoice interface{}) []Message {
	// Build tool list
	toolList := "(none)"
	if len(tools) > 0 {
		toolParts := make([]string, len(tools))
		for i, t := range tools {
			toolParts[i] = summarizeTool(t)
		}
		toolList = strings.Join(toolParts, "\n")
	}

	// Format instruction
	instruction := fmt.Sprintf(toolCallInstruction, toolList, buildToolChoiceInstruction(toolChoice))

	result := make([]Message, 0, len(messages))

	for _, msg := range messages {
		content := extractTextParts(msg.Content)

		if msg.Role == "system" {
			// Append tool-calling instructions to system prompt
			result = append(result, Message{
				Role:    "system",
				Content: content + instruction,
			})
		} else if msg.Role == "tool" {
			// Convert tool result to user message
			result = append(result, Message{
				Role:    "user",
				Content: fmt.Sprintf("[Tool result for %s (id=%s)]: %s", msg.Name, msg.ToolCallID, content),
			})
		} else if msg.Role == "assistant" {
			// Check for tool_calls
			if len(msg.ToolCalls) > 0 {
				// Convert assistant tool_calls to structured JSON text
				calls := make([]map[string]interface{}, len(msg.ToolCalls))
				for i, tc := range msg.ToolCalls {
					var args interface{}
					if tc.Function.Arguments != "" {
						json.Unmarshal([]byte(tc.Function.Arguments), &args)
					} else {
						args = map[string]interface{}{}
					}
					calls[i] = map[string]interface{}{
						"name":      tc.Function.Name,
						"arguments": args,
					}
				}
				tcText, _ := json.Marshal(map[string]interface{}{
					"action":     "tool_call",
					"tool_calls": calls,
				})
				result = append(result, Message{
					Role:    "assistant",
					Content: string(tcText),
				})
			} else {
				result = append(result, Message{
					Role:    msg.Role,
					Content: content,
				})
			}
		} else {
			result = append(result, Message{
				Role:    msg.Role,
				Content: content,
			})
		}
	}

	// If no system message exists, prepend tool instructions to first message
	if len(tools) > 0 && !hasSystemMessage(result) {
		if len(result) == 0 {
			result = append(result, Message{
				Role:    "user",
				Content: instruction,
			})
		} else {
			result[0].Content = instruction + "\n\n" + result[0].Content
		}
	}

	return result
}

func hasSystemMessage(messages []Message) bool {
	for _, msg := range messages {
		if msg.Role == "system" {
			return true
		}
	}
	return false
}

// ─── Tool Choice ───

func buildToolChoiceInstruction(toolChoice interface{}) string {
	mode, forceName := resolveToolChoice(toolChoice)
	switch mode {
	case "required":
		if forceName != "" {
			return fmt.Sprintf("Tool choice: you MUST call the tool %q and no other tool.", forceName)
		}
		return "Tool choice: you MUST emit at least one tool_call response."
	case "none":
		return "Tool choice: do not call tools; respond with action=final."
	default:
		return "Tool choice: if a listed tool is relevant, prefer calling it over guessing."
	}
}

func resolveToolChoice(toolChoice interface{}) (mode string, forceName string) {
	if toolChoice == nil {
		return "auto", ""
	}
	switch v := toolChoice.(type) {
	case string:
		switch v {
		case "required", "any":
			return "required", ""
		case "none":
			return "none", ""
		default:
			return "auto", ""
		}
	case map[string]interface{}:
		typeName, _ := v["type"].(string)
		switch typeName {
		case "required", "any":
			return "required", ""
		case "none":
			return "none", ""
		case "function":
			if fn, ok := v["function"].(map[string]interface{}); ok {
				if name, _ := fn["name"].(string); name != "" {
					return "required", name
				}
			}
			return "required", ""
		case "tool":
			if name, _ := v["name"].(string); name != "" {
				return "required", name
			}
			return "required", ""
		default:
			return "auto", ""
		}
	default:
		return "auto", ""
	}
}

// ─── Content Extraction ───

// extractTextParts extracts text from OpenAI message content.
// Handles both string content and multi-part array content.
func extractTextParts(content interface{}) string {
	if content == nil {
		return ""
	}

	if str, ok := content.(string); ok {
		return str
	}

	if arr, ok := content.([]interface{}); ok {
		parts := []string{}
		for _, p := range arr {
			if pMap, ok := p.(map[string]interface{}); ok {
				if pMap["type"] == "text" {
					if text, ok := pMap["text"].(string); ok {
						parts = append(parts, text)
					}
				}
			}
		}
		return strings.Join(parts, "\n")
	}

	return fmt.Sprintf("%v", content)
}

// ─── Full Response Parser (Non-Streaming) ───

// ParseToolResponse parses model output to extract tool calls or final answer.
// It tries structured JSON first, then falls back to legacy <tool Name {json}> format.
func ParseToolResponse(output string) ToolCallPlan {
	if calls, prefixLen, ok := parseStructuredToolResponse(output); ok {
		log.Printf(
			"[Tool parse] structured response parsed: tool_calls=%d prefix_len=%d",
			len(calls), prefixLen,
		)
		openaiCalls := toOpenAIToolCalls(calls)
		return ToolCallPlan{
			Action:    "tool_call",
			ToolCalls: openaiCalls,
			Content:   "",
		}
	}

	// Check for structured "final" response
	if plan, ok := parseStructuredFinalResponse(output); ok {
		log.Printf("[Tool parse] structured final response parsed: content_len=%d", len(plan.Content))
		return plan
	}

	// Fallback: try legacy "<tool Name {json}" format
	if calls := parseTaggedToolCalls(output); len(calls) > 0 {
		log.Printf("[Tool parse] legacy tagged tool calls parsed: count=%d", len(calls))
		openaiCalls := toOpenAIToolCalls(calls)
		return ToolCallPlan{
			Action:    "tool_call",
			ToolCalls: openaiCalls,
			Content:   "",
		}
	}

	// Fallback: try legacy ##TOOL_CALL## format for backward compatibility
	if calls := parseLegacyMarkerToolCalls(output); len(calls) > 0 {
		log.Printf("[Tool parse] legacy marker tool calls parsed: count=%d", len(calls))
		openaiCalls := toOpenAIToolCalls(calls)
		return ToolCallPlan{
			Action:    "tool_call",
			ToolCalls: openaiCalls,
			Content:   "",
		}
	}

	// Fallback: return as plain content
	log.Printf("[Tool parse] no structured response found; returning plain content (len=%d)", len(output))
	return ToolCallPlan{
		Action:    "final",
		ToolCalls: nil,
		Content:   output,
	}
}

// parseStructuredToolResponse looks for a structured {"action":"tool_call",...} JSON object.
func parseStructuredToolResponse(output string) ([]streamToolCall, int, bool) {
	for start := 0; start < len(output); {
		idx := strings.IndexByte(output[start:], '{')
		if idx == -1 {
			break
		}
		jsonStart := start + idx
		jsonText, next, ok := extractJSONObject(output, jsonStart)
		if !ok {
			start = jsonStart + 1
			continue
		}
		if calls, ok := decodeStructuredToolPlan(jsonText); ok {
			return calls, jsonStart, true
		}
		start = next
	}
	return nil, 0, false
}

// parseStructuredFinalResponse looks for a structured {"action":"final","content":"..."} JSON object.
func parseStructuredFinalResponse(output string) (ToolCallPlan, bool) {
	for start := 0; start < len(output); {
		idx := strings.IndexByte(output[start:], '{')
		if idx == -1 {
			break
		}
		jsonStart := start + idx
		jsonText, next, ok := extractJSONObject(output, jsonStart)
		if !ok {
			start = jsonStart + 1
			continue
		}
		var parsed map[string]interface{}
		if err := json.Unmarshal([]byte(jsonText), &parsed); err != nil {
			start = next
			continue
		}
		action, _ := parsed["action"].(string)
		if action == "final" {
			content, _ := parsed["content"].(string)
			return ToolCallPlan{
				Action:    "final",
				ToolCalls: nil,
				Content:   content,
			}, true
		}
		start = next
	}
	return ToolCallPlan{}, false
}

// decodeStructuredToolPlan decodes a JSON object into tool calls.
func decodeStructuredToolPlan(jsonText string) ([]streamToolCall, bool) {
	var parsed map[string]interface{}
	if err := json.Unmarshal([]byte(jsonText), &parsed); err != nil {
		return nil, false
	}

	action, _ := parsed["action"].(string)
	switch action {
	case "tool_call", "tool_calls":
		tcArr, ok := parsed["tool_calls"].([]interface{})
		if !ok {
			return nil, false
		}
		var calls []streamToolCall
		for i, tc := range tcArr {
			tcMap, ok := tc.(map[string]interface{})
			if !ok {
				continue
			}
			name, _ := tcMap["name"].(string)
			if name == "" {
				continue
			}
			args := normalizeArguments(tcMap["arguments"])
			argsJSON, _ := json.Marshal(args)
			calls = append(calls, streamToolCall{
				ID:        fmt.Sprintf("call_%d_%d", time.Now().Unix(), i),
				Name:      name,
				Arguments: string(argsJSON),
			})
		}
		if len(calls) == 0 {
			return nil, false
		}
		return calls, true
	default:
		return nil, false
	}
}

// ─── Legacy Format Parsers (Backward Compatibility) ───

// parseTaggedToolCalls parses the legacy "<tool Name {json}>" format.
func parseTaggedToolCalls(output string) []streamToolCall {
	var calls []streamToolCall
	for pos := 0; pos < len(output); {
		idx := strings.Index(output[pos:], "<tool")
		if idx == -1 {
			break
		}

		cursor := pos + idx + len("<tool")
		cursor = skipToolWhitespace(output, cursor)
		nameStart := cursor
		for cursor < len(output) && isToolNameChar(output[cursor]) {
			cursor++
		}
		if cursor == nameStart {
			pos = pos + idx + len("<tool")
			continue
		}

		name := output[nameStart:cursor]
		cursor = skipToolWhitespace(output, cursor)
		if cursor >= len(output) || output[cursor] != '{' {
			pos = cursor
			continue
		}

		argsText, next, ok := extractJSONObject(output, cursor)
		if !ok {
			pos = cursor + 1
			continue
		}

		var args interface{}
		if err := json.Unmarshal([]byte(argsText), &args); err == nil {
			args = normalizeArguments(args)
		} else {
			args = map[string]interface{}{}
		}
		argsJSON, _ := json.Marshal(args)
		calls = append(calls, streamToolCall{
			ID:        fmt.Sprintf("call_%d_%d", time.Now().Unix(), len(calls)),
			Name:      name,
			Arguments: string(argsJSON),
		})

		pos = next
	}
	return calls
}

func skipToolWhitespace(s string, pos int) int {
	for pos < len(s) {
		switch s[pos] {
		case ' ', '\n', '\r', '\t':
			pos++
		default:
			return pos
		}
	}
	return pos
}

func isToolNameChar(ch byte) bool {
	return (ch >= 'a' && ch <= 'z') ||
		(ch >= 'A' && ch <= 'Z') ||
		(ch >= '0' && ch <= '9') ||
		ch == '_' || ch == '.' || ch == '-'
}

// parseLegacyMarkerToolCalls parses the old ##TOOL_CALL## ... ##END_CALL## format
// for backward compatibility with previous versions.
func parseLegacyMarkerToolCalls(text string) []streamToolCall {
	markerPattern := regexp.MustCompile(`(?s)##TOOL_CALL##\s*(.*?)\s*##END_CALL##`)
	markerMatches := markerPattern.FindAllStringSubmatch(text, -1)
	var calls []streamToolCall
	for _, m := range markerMatches {
		tc := parseSingleStreamToolCall(m[1])
		if tc != nil {
			calls = append(calls, *tc)
		}
	}
	if len(calls) > 0 {
		return calls
	}

	// Also try XML-style <tool_calls>...</tool_calls>
	xmlPattern := regexp.MustCompile(`(?s)<tool_calls>\s*(.*?)\s*</tool_calls>`)
	xmlMatches := xmlPattern.FindAllStringSubmatch(text, -1)
	for _, m := range xmlMatches {
		tc := parseSingleStreamToolCall(m[1])
		if tc != nil {
			calls = append(calls, *tc)
		}
	}

	return calls
}

func parseSingleStreamToolCall(raw string) *streamToolCall {
	raw = strings.TrimSpace(raw)
	var obj map[string]any
	if err := json.Unmarshal([]byte(raw), &obj); err != nil {
		return nil
	}

	name, _ := obj["name"].(string)
	if name == "" {
		return nil
	}

	var argsStr string
	if args, ok := obj["arguments"]; ok {
		args = normalizeArguments(args)
		b, _ := json.Marshal(args)
		argsStr = string(b)
	} else if params, ok := obj["parameters"]; ok {
		params = normalizeArguments(params)
		b, _ := json.Marshal(params)
		argsStr = string(b)
	}

	return &streamToolCall{
		ID:        fmt.Sprintf("call_%s_%d", randomString(4), time.Now().UnixNano()%10000),
		Name:      name,
		Arguments: argsStr,
	}
}

// ─── JSON Object Extraction ───

// extractJSONObject extracts a complete JSON object starting at position `start`
// by tracking brace depth and string boundaries. Returns the JSON text,
// the position after the closing brace, and whether extraction succeeded.
func extractJSONObject(s string, start int) (string, int, bool) {
	if start >= len(s) || s[start] != '{' {
		return "", start, false
	}

	depth := 0
	inString := false
	escaped := false

	for i := start; i < len(s); i++ {
		ch := s[i]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			switch ch {
			case '\\':
				escaped = true
			case '"':
				inString = false
			}
			continue
		}

		switch ch {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return s[start : i+1], i + 1, true
			}
		}
	}

	return "", start, false
}

// ─── Argument Normalization ───

// normalizeArguments recursively normalizes tool arguments:
//   - String arguments that look like JSON are parsed and normalized
//   - Maps and arrays are recursively normalized
//   - Nil becomes empty map
func normalizeArguments(raw interface{}) interface{} {
	if raw == nil {
		return map[string]interface{}{}
	}

	if str, ok := raw.(string); ok {
		trimmed := strings.TrimSpace(str)
		if (strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}")) ||
			(strings.HasPrefix(trimmed, "[") && strings.HasSuffix(trimmed, "]")) {
			var parsed interface{}
			if err := json.Unmarshal([]byte(trimmed), &parsed); err == nil {
				return normalizeArguments(parsed)
			}
		}
		return raw
	}

	if arr, ok := raw.([]interface{}); ok {
		result := make([]interface{}, len(arr))
		for i, item := range arr {
			result[i] = normalizeArguments(item)
		}
		return result
	}

	if m, ok := raw.(map[string]interface{}); ok {
		result := make(map[string]interface{}, len(m))
		for k, v := range m {
			result[k] = normalizeArguments(v)
		}
		return result
	}

	return raw
}

// ─── Tool Usage Detection ───

// hasToolUsage checks if the request involves tool calling.
func hasToolUsage(messages []Message, tools []Tool) bool {
	if len(tools) > 0 {
		return true
	}

	for _, msg := range messages {
		if msg.Role == "tool" {
			return true
		}
		if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
			return true
		}
	}

	return false
}

// ─── Clean Output ───

// stripStructuredJSON removes structured JSON objects from text for clean display.
func stripStructuredJSON(text string) string {
	// Remove complete {"action":"tool_call",...} or {"action":"final",...} objects
	for {
		idx := strings.IndexByte(text, '{')
		if idx == -1 {
			break
		}
		jsonText, next, ok := extractJSONObject(text, idx)
		if !ok {
			break
		}
		var parsed map[string]interface{}
		if err := json.Unmarshal([]byte(jsonText), &parsed); err != nil {
			break
		}
		if action, _ := parsed["action"].(string); action == "tool_call" || action == "tool_calls" || action == "final" {
			text = text[:idx] + text[next:]
		} else {
			break
		}
	}

	// Remove legacy markers
	text = regexp.MustCompile(`(?s)##TOOL_CALL##.*?##END_CALL##`).ReplaceAllString(text, "")
	text = regexp.MustCompile(`(?s)<tool_calls>.*?</tool_calls>`).ReplaceAllString(text, "")

	return strings.TrimSpace(text)
}
