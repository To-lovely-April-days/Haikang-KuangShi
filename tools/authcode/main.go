// 授权码生成工具（Windows 下双击运行的 exe）。
//
// 做法：程序在本机起一个只有自己能访问的小网页服务，再用系统自带的 Edge 以"应用窗口"的方式
// 打开它——看上去是一个独立的窗口，没有地址栏。授权码在本程序里算，不联网。
// 发过的码记在 exe 旁边的"授权码记录.csv"里（Excel 能直接打开）。
// 窗口关掉后几秒程序自己退出。只用 Go 标准库，没有第三方依赖。
package main

import (
	"crypto/rand"
	_ "embed"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

//go:embed page.html
var page string

const (
	recordName   = "授权码记录.csv"
	startGrace   = 90 * time.Second // 窗口一直没打开：这么久后自己退出
	closeGrace   = 8 * time.Second  // 窗口关掉（不再报平安）这么久后退出
	historyLimit = 300
)

var recordHeader = []string{"发码时间", "机器码", "可用到", "授权码"}

type app struct {
	token  string
	record string
	mu     sync.Mutex
	last   time.Time
	seen   bool
	quit   bool // 界面上点了“关闭”
}

func (a *app) touch() {
	a.mu.Lock()
	a.last, a.seen = time.Now(), true
	a.mu.Unlock()
}

// readRecords 读记录文件（去掉表头），最新的在前。
func (a *app) readRecords() [][]string {
	f, err := os.Open(a.record)
	if err != nil {
		return nil
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	rows, _ := r.ReadAll()
	out := [][]string{}
	for i := len(rows) - 1; i >= 1 && len(out) < historyLimit; i-- {
		if len(rows[i]) >= 4 {
			out = append(out, rows[i][:4])
		}
	}
	return out
}

func (a *app) appendRecord(row []string) error {
	_, statErr := os.Stat(a.record)
	f, err := os.OpenFile(a.record, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	if statErr != nil {
		f.WriteString("\ufeff") // 让 Excel 按 UTF-8 认中文
		w := csv.NewWriter(f)
		w.Write(recordHeader)
		w.Flush()
	}
	w := csv.NewWriter(f)
	// 机器码和授权码前面加制表符：Excel 不会把长数字变成科学计数法
	w.Write([]string{row[0], "\t" + row[1], row[2], "\t" + row[3]})
	w.Flush()
	return w.Error()
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

// guard 只放行本窗口发来的请求：带着启动时随机生成的口令，而且是发给本机的。
func (a *app) guard(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		host, _, _ := net.SplitHostPort(r.Host)
		if host != "127.0.0.1" || r.Header.Get("X-Token") != a.token {
			fail(w, http.StatusForbidden, "拒绝访问")
			return
		}
		a.touch()
		h(w, r)
	}
}

func group(s string) string {
	var b strings.Builder
	for i, c := range s {
		if i > 0 && i%4 == 0 {
			b.WriteByte(' ')
		}
		b.WriteRune(c)
	}
	return b.String()
}

func (a *app) handleCode(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		fail(w, http.StatusMethodNotAllowed, "只能用 POST")
		return
	}
	var in struct {
		Machine   string `json:"machine"`
		Until     string `json:"until"`
		Permanent bool   `json:"permanent"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&in); err != nil {
		fail(w, http.StatusBadRequest, "请求格式不对")
		return
	}
	machine := cleanMachine(in.Machine)
	if machine == "" {
		fail(w, http.StatusBadRequest, "机器码应为 12 位数字，请对照客户屏幕上的数字检查")
		return
	}
	now := time.Now()
	issue := dayOf(now.Year(), now.Month(), now.Day())
	days, until := 0, "永久"
	if !in.Permanent {
		t, err := time.Parse("2006-01-02", in.Until)
		if err != nil {
			fail(w, http.StatusBadRequest, "请选到期日期")
			return
		}
		days = dayOf(t.Year(), t.Month(), t.Day()) - issue
		until = in.Until
	}
	code, err := makeCode(machine, issue, days, in.Permanent)
	if err != nil {
		fail(w, http.StatusBadRequest, err.Error())
		return
	}
	row := []string{now.Format("2006-01-02 15:04"), machine, until, code}
	saved := true
	a.mu.Lock()
	if err := a.appendRecord(row); err != nil {
		saved = false
	}
	a.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"code": group(code), "machine": group(machine), "until": until,
		"days": days, "permanent": in.Permanent, "saved": saved, "at": row[0],
	})
}

func (a *app) handleHistory(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	rows := a.readRecords()
	a.mu.Unlock()
	out := make([]map[string]string, 0, len(rows))
	for _, x := range rows {
		out = append(out, map[string]string{
			"at": x[0], "machine": group(strings.TrimSpace(x[1])),
			"until": x[2], "code": group(strings.TrimSpace(x[3])),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"rows": out, "file": a.record})
}

func exeDir() string {
	exe, err := os.Executable()
	if err != nil {
		return "."
	}
	if real, err := filepath.EvalSymlinks(exe); err == nil {
		exe = real
	}
	return filepath.Dir(exe)
}

func main() {
	if err := selfCheck(); err != nil {
		fatal(err.Error())
		return
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fatal("程序启动失败：" + err.Error())
		return
	}
	tok := make([]byte, 16)
	rand.Read(tok)
	a := &app{token: hex.EncodeToString(tok), record: filepath.Join(exeDir(), recordName), last: time.Now()}

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" || r.URL.Query().Get("t") != a.token {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		today := time.Now()
		next := today.AddDate(0, 1, 0)
		fmt.Fprint(w, strings.NewReplacer(
			"{{TOKEN}}", a.token,
			"{{TODAY}}", today.Format("2006-01-02"),
			"{{TOMORROW}}", today.AddDate(0, 0, 1).Format("2006-01-02"),
			"{{DEFAULT_UNTIL}}", next.Format("2006-01-02"),
		).Replace(page))
	})
	mux.HandleFunc("/api/code", a.guard(a.handleCode))
	mux.HandleFunc("/api/history", a.guard(a.handleHistory))
	mux.HandleFunc("/api/reveal", a.guard(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			fail(w, http.StatusMethodNotAllowed, "只能用 POST")
			return
		}
		revealFile(a.record)
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	}))
	mux.HandleFunc("/api/quit", a.guard(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			fail(w, http.StatusMethodNotAllowed, "只能用 POST")
			return
		}
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
		a.mu.Lock()
		a.quit = true
		a.mu.Unlock()
	}))
	mux.HandleFunc("/api/ping", a.guard(func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]bool{"ok": true})
	}))
	go http.Serve(ln, mux)

	url := fmt.Sprintf("http://%s/?t=%s", ln.Addr().String(), a.token)
	cleanup := openWindow(url)
	if os.Getenv("AUTHCODE_PRINT_URL") != "" { // 开发时用：把地址打出来，自己用浏览器开
		fmt.Println(url)
	}
	for {
		time.Sleep(300 * time.Millisecond)
		a.mu.Lock()
		idle, seen, quit := time.Since(a.last), a.seen, a.quit
		a.mu.Unlock()
		if quit || (seen && idle > closeGrace) || (!seen && idle > startGrace) {
			break
		}
	}
	cleanup()
}
