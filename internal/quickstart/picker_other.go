//go:build !windows

package quickstart

import "errors"

func Pick() (Selection, error) {
	return Selection{}, errors.New("the graphical picker is available on Windows")
}
