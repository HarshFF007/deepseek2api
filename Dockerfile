FROM golang:1.24-alpine AS builder

WORKDIR /app
COPY go.mod ./
COPY main.go ./
COPY pow.go ./
COPY tool_adapter.go ./

RUN CGO_ENABLED=0 go build -ldflags="-s -w" -o deepseek-2api .

FROM alpine:3.19

RUN apk add --no-cache ca-certificates
COPY --from=builder /app/deepseek-2api /usr/local/bin/deepseek-2api

EXPOSE 7860

ENTRYPOINT ["deepseek-2api"]
