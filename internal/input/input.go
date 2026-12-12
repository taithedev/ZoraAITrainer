package input

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
)

type Reader struct {
	r    *bufio.Reader
	w    io.Writer
	Done bool
}

func New(r io.Reader, w io.Writer) *Reader { return &Reader{r: bufio.NewReader(r), w: w} }
func (r *Reader) Ask(p string) string {
	fmt.Fprint(r.w, p)
	s, e := r.r.ReadString('\n')
	if e != nil {
		r.Done = true
	}
	return strings.TrimSpace(s)
}
func (r *Reader) Int(p string, d, min, max int) int {
	for !r.Done {
		s := r.Ask(fmt.Sprintf("%s [%d]: ", p, d))
		if s == "" {
			return d
		}
		n, e := strconv.Atoi(s)
		if e == nil && n >= min && n <= max {
			return n
		}
		fmt.Fprintf(r.w, "Enter %d–%d.\n", min, max)
	}
	return d
}

func (r *Reader) Key() (byte, error) { return r.r.ReadByte() }
