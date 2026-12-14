//go:build windows

package quickstart

import (
	"bytes"
	_ "embed"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os/exec"
	"unicode/utf16"
)

//go:embed picker.ps1
var script string

func Pick() (Selection, error) {
	runes := utf16.Encode([]rune(script))
	encoded := make([]byte, len(runes)*2)
	for i, r := range runes {
		binary.LittleEndian.PutUint16(encoded[i*2:], r)
	}
	cmd := exec.Command("powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-STA",
		"-EncodedCommand", base64.StdEncoding.EncodeToString(encoded))
	raw, err := cmd.Output()
	if err != nil {
		return Selection{}, fmt.Errorf("Windows file picker unavailable: %w", err)
	}
	var selected Selection
	if err := json.Unmarshal(bytes.TrimPrefix(bytes.TrimSpace(raw), []byte{0xef, 0xbb, 0xbf}), &selected); err != nil {
		return Selection{}, fmt.Errorf("Windows file picker did not return a path: %w", err)
	}
	return selected, nil
}
