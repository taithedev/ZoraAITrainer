package status

import (
	"fmt"
	"time"
	"zora/internal/eta"
	"zora/internal/metrics"
	"zora/internal/telemetry"
	"zora/internal/ui"
)

func Line(ep, epochs, step, total int, loss float64, d time.Duration) string {
	done := (ep-1)*total + step
	return fmt.Sprintf("%s%s TRAIN%s %03d/%03d %s %d/%d | loss %.4f | ppl %.2f | %.0f tok/s | ETA %s | %s", ui.Green, []string{"✿", "❀", "❁", "❀"}[step%4], ui.Reset, ep, epochs, ui.Bar(step, total), step, total, loss, metrics.PPL(loss), telemetry.Rate(done, d), eta.Remaining(done, epochs*total, d).Round(time.Second), telemetry.Memory())
}
