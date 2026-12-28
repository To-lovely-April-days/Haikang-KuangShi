//go:build !windows

package main

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
)

// 非 Windows 只是开发时自己测用：用默认浏览器打开。
func openWindow(url string) func() {
	if os.Getenv("AUTHCODE_PRINT_URL") == "" {
		if runtime.GOOS == "darwin" {
			exec.Command("open", url).Start()
		} else {
			exec.Command("xdg-open", url).Start()
		}
	}
	return func() {}
}

func revealFile(path string) {
	if os.Getenv("AUTHCODE_PRINT_URL") != "" {
		return
	}
	if runtime.GOOS == "darwin" {
		exec.Command("open", "-R", path).Start()
	}
}

func fatal(msg string) {
	fmt.Fprintln(os.Stderr, msg)
	os.Exit(1)
}
