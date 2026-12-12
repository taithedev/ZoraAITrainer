package interrupt

import (
	"context"
	"os"
	"os/signal"
)

func Watch() (context.Context, context.CancelFunc) {
	return signal.NotifyContext(context.Background(), os.Interrupt)
}
