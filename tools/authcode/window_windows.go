//go:build windows

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

// browserPath 找系统里能开"应用窗口"的浏览器：先 Edge（Win10 / Win11 自带），再 Chrome。
func browserPath() string {
	roots := []string{os.Getenv("ProgramFiles(x86)"), os.Getenv("ProgramFiles"), os.Getenv("LOCALAPPDATA")}
	for _, rel := range []string{`Microsoft\Edge\Application\msedge.exe`, `Google\Chrome\Application\chrome.exe`} {
		for _, root := range roots {
			if root == "" {
				continue
			}
			p := filepath.Join(root, rel)
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				return p
			}
		}
	}
	return ""
}

// openWindow 打开工具窗口，返回退出时的清理函数。
func openWindow(url string) func() {
	if exe := browserPath(); exe != "" {
		// 单独的临时资料目录：不动用户自己的浏览器，窗口也不会并进已经开着的浏览器里
		profile, _ := os.MkdirTemp("", "authcode-")
		cmd := exec.Command(exe,
			"--app="+url, "--user-data-dir="+profile, "--window-size=1120,800",
			"--no-first-run", "--no-default-browser-check", "--disable-extensions",
			"--disable-sync", "--disable-background-mode", "--disable-features=Translate")
		if err := cmd.Start(); err == nil {
			return func() {
				if cmd.Process != nil {
					cmd.Process.Kill()
				}
				go cmd.Wait()
				os.RemoveAll(profile)
			}
		}
		os.RemoveAll(profile)
	}
	// 没找到 Edge / Chrome：用默认浏览器开
	exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	return func() {}
}

// revealFile 在资源管理器里打开记录文件所在的文件夹并选中它；文件还没有时只打开文件夹。
func revealFile(path string) {
	if _, err := os.Stat(path); err != nil {
		exec.Command("explorer", filepath.Dir(path)).Start()
		return
	}
	exec.Command("explorer", "/select,"+path).Start()
}

// fatal 弹一个错误框（本程序没有命令行窗口，打印出来没人看得到）。
func fatal(msg string) {
	text, _ := syscall.UTF16PtrFromString(msg)
	title, _ := syscall.UTF16PtrFromString("授权码生成工具")
	syscall.NewLazyDLL("user32.dll").NewProc("MessageBoxW").Call(
		0, uintptr(unsafe.Pointer(text)), uintptr(unsafe.Pointer(title)), 0x10)
}
