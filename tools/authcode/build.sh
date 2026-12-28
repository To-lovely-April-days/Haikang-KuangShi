#!/bin/bash
# 生成 Windows 版的授权码生成工具（在 Mac / Linux / Windows 上都能编，只要装了 Go 1.21 以上，不需要别的东西）。
# 产物：tools/授权码生成工具.exe（64 位，双击运行，没有命令行窗口）。
set -euo pipefail
cd "$(dirname "$0")"
go test ./...
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags "-H=windowsgui -s -w" -o "../授权码生成工具.exe" .
ls -l "../授权码生成工具.exe"
