package reports

import (
	"fmt"
	"zora/internal/model"
	"zora/internal/parameters"
)

func Model(m *model.Model) string {
	return fmt.Sprintf("Vocabulary: %d | Hidden: %d | Parameters: %d | Updates: %d | Tokenizer: %d", len(m.Vocab), m.Hidden, parameters.Count(len(m.Vocab), m.Hidden), m.Steps, m.Tokenizer)
}
