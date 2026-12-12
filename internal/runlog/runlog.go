package runlog

import (
	"encoding/csv"
	"os"
	"strconv"
	"time"
)

type Log struct {
	f *os.File
	w *csv.Writer
}

func Open(p string) (*Log, error) {
	f, e := os.Create(p)
	if e != nil {
		return nil, e
	}
	l := &Log{f, csv.NewWriter(f)}
	l.w.Write([]string{"epoch", "step", "loss", "tokens_per_second", "elapsed_seconds"})
	return l, nil
}
func (l *Log) Add(ep, step int, loss, rate float64, d time.Duration) {
	l.w.Write([]string{strconv.Itoa(ep), strconv.Itoa(step), strconv.FormatFloat(loss, 'f', 6, 64), strconv.FormatFloat(rate, 'f', 2, 64), strconv.FormatFloat(d.Seconds(), 'f', 3, 64)})
}
func (l *Log) Close() error {
	l.w.Flush()
	e := l.w.Error()
	c := l.f.Close()
	if e != nil {
		return e
	}
	return c
}
