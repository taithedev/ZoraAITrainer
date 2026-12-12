package checkpoint

import "fmt"

func Name(epoch int) string { return fmt.Sprintf("checkpoint-%04d.zora", epoch) }
