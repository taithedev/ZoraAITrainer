//go:build !windows

package terminal

import "os"

func Enable() bool { s, e := os.Stdout.Stat(); return e == nil && s.Mode()&os.ModeCharDevice != 0 }
