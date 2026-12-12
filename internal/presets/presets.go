package presets

type Preset struct {
	Name                  string
	Hidden, Epochs, Steps int
	Rate                  float64
}

var All = []Preset{{"Quick", 32, 3, 4000, .04}, {"Balanced", 64, 8, 16000, .025}, {"Detailed", 96, 15, 40000, .015}}
