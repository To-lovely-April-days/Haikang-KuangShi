// 授权码算法。和设备里的 oresorter/runtime/license.py 完全一致，改一边必须改另一边
// （code_test.go 和 tests/test_license.py 用同一组数核对）。
package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"
)

const secretHex = "c6459c1003f87bf0f41fd0f3e55c25bb069516bd40ee3ff0605e02ae8dda5669"

const (
	issueBits = 13
	daysBits  = 11
	macBits   = 28
	maxDays   = 1<<daysBits - 1
)

var secret, _ = hex.DecodeString(secretHex)

// dayOf 把日期换成"从 2026-01-01 起的第几天"。
func dayOf(y int, m time.Month, d int) int {
	epoch := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	return int(time.Date(y, m, d, 0, 0, 0, 0, time.UTC).Sub(epoch).Hours() / 24)
}

func head32(parts ...[]byte) uint32 {
	h := hmac.New(sha256.New, secret)
	for _, p := range parts {
		h.Write(p)
	}
	return binary.BigEndian.Uint32(h.Sum(nil)[:4])
}

func be32(n uint32) []byte {
	b := make([]byte, 4)
	binary.BigEndian.PutUint32(b, n)
	return b
}

// cleanMachine 去掉机器码里的空格和横线；不是 12 位数字返回空串。
func cleanMachine(s string) string {
	s = strings.NewReplacer(" ", "", "-", "", "\u3000", "").Replace(s)
	if len(s) != 12 {
		return ""
	}
	for _, c := range s {
		if c < '0' || c > '9' {
			return ""
		}
	}
	return s
}

// makeCode 生成 16 位授权码。permanent 为真时 days 不用。
func makeCode(machine string, issueDay, days int, permanent bool) (string, error) {
	m := cleanMachine(machine)
	if m == "" {
		return "", errors.New("机器码应为 12 位数字")
	}
	if issueDay < 0 || issueDay >= 1<<issueBits {
		return "", errors.New("今天的日期超出了工具支持的范围，请检查电脑时间")
	}
	perm := uint32(0)
	if permanent {
		days, perm = 0, 1
	} else if days < 1 || days > maxDays {
		return "", fmt.Errorf("到期日期要晚于今天，且最多 %d 天", maxDays)
	}
	payload := uint32(issueDay)<<(daysBits+1) | uint32(days)<<1 | perm
	mac := head32([]byte(m), be32(payload)) >> (32 - macBits)
	mask := head32([]byte("mask"), []byte(m), be32(mac)) >> (32 - (issueBits + daysBits + 1))
	value := uint64(payload^mask)<<macBits | uint64(mac)
	return fmt.Sprintf("%016d", value), nil
}

// selfCheck 用和设备程序对过的数验一遍，防止程序文件损坏后发出错码。
func selfCheck() error {
	a, _ := makeCode("482719365501", dayOf(2026, 12, 29), 30, false)
	b, _ := makeCode("482719365501", dayOf(2026, 12, 29), 0, true)
	if a != "1292475911159323" || b != "0570185213240737" {
		return errors.New("自检没通过：这个程序文件可能已损坏，不要用它发码")
	}
	return nil
}
