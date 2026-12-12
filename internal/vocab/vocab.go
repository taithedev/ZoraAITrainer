package vocab

import "sort"

func Build(words []string, max int) []string {
	freq := map[string]int{}
	for _, w := range words {
		freq[w]++
	}
	v := make([]string, 0, len(freq))
	for w := range freq {
		v = append(v, w)
	}
	sort.Slice(v, func(i, j int) bool {
		if freq[v[i]] == freq[v[j]] {
			return v[i] < v[j]
		}
		return freq[v[i]] > freq[v[j]]
	})
	if len(v) > max-1 {
		v = v[:max-1]
	}
	return append([]string{"<unk>"}, v...)
}
func Encode(words, v []string) []int {
	idx := map[string]int{}
	for i, w := range v {
		idx[w] = i
	}
	out := make([]int, len(words))
	for i, w := range words {
		out[i] = idx[w]
	}
	return out
}
