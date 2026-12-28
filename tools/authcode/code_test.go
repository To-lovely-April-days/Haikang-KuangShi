package main

import "testing"

// 这四个数和 oresorter/runtime/license.py、tools/授权码生成工具.html 算出来的一致。
func TestKnownVectors(t *testing.T) {
	cases := []struct {
		machine   string
		y, m, d   int
		days      int
		permanent bool
		want      string
	}{
		{"482719365501", 2026, 12, 29, 30, false, "1292475911159323"},
		{"482719365501", 2026, 12, 29, 0, true, "0570185213240737"},
		{"000000000001", 2031, 6, 15, 2047, false, "5970480939981290"},
		{"9999 9999-9999", 2026, 1, 1, 1, false, "5636379545652630"},
	}
	for _, c := range cases {
		got, err := makeCode(c.machine, dayOf(c.y, timeMonth(c.m), c.d), c.days, c.permanent)
		if err != nil || got != c.want {
			t.Errorf("%v: got %q err %v, want %q", c, got, err, c.want)
		}
	}
	if err := selfCheck(); err != nil {
		t.Fatal(err)
	}
}

func TestRejects(t *testing.T) {
	day := dayOf(2026, 12, 29)
	for _, m := range []string{"", "123", "48271936550a", "4827193655011"} {
		if _, err := makeCode(m, day, 30, false); err == nil {
			t.Errorf("机器码 %q 应该被拒绝", m)
		}
	}
	for _, d := range []int{0, -3, 2048} {
		if _, err := makeCode("482719365501", day, d, false); err == nil {
			t.Errorf("天数 %d 应该被拒绝", d)
		}
	}
	if _, err := makeCode("482719365501", -1, 30, false); err == nil {
		t.Error("2026 年以前的日期应该被拒绝")
	}
	if dayOf(2026, 1, 1) != 0 || dayOf(2027, 1, 1) != 365 || dayOf(2028, 3, 1) != 790 {
		t.Error("dayOf 算错了")
	}
}
