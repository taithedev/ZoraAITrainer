package mascot

import (
	"fmt"
	"math"
	"strings"
)

type pixel struct{ r, g, b float64 }

func clamp(x float64) int { return int(math.Max(0, math.Min(255, x))) }

func rainbow(h float64) pixel {
	h = h - math.Floor(h)
	x := h * 6
	f := x - math.Floor(x)
	switch int(x) {
	case 0: return pixel{255, 255*f, 0}
	case 1: return pixel{255*(1-f), 255, 0}
	case 2: return pixel{0, 255, 255*f}
	case 3: return pixel{0, 255*(1-f), 255}
	case 4: return pixel{255*f, 0, 255}
	default: return pixel{255, 0, 255*(1-f)}
	}
}

func (p *pixel) add(c pixel, a float64) {
	p.r += c.r*a
	p.g += c.g*a
	p.b += c.b*a
}

func scene(w, h int, t float64) []pixel {
	p := make([]pixel, w*h)
	scale := float64(min(w,h))*0.46
	if scale <= 0 { return p }
	cx, cy := float64(w-1)/2, float64(h-1)/2
	for y:=0; y<h; y++ {
		for x:=0; x<w; x++ {
			u,v := (float64(x)-cx)/scale, (float64(y)-cy)/scale
			r := math.Hypot(u,v)
			q := &p[y*w+x]
			if r<0.44 {
				z := math.Sqrt(math.Max(0,1-r*r/(0.44*0.44)))
				a := math.Atan2(v,u)
				wave := math.Pow(0.5+0.5*math.Sin(a*5+r*28+t*2+z*5),6)
				mesh := math.Pow(0.5+0.5*math.Cos(u*58+math.Sin(v*22+t)*3),10)*math.Pow(0.5+0.5*math.Cos(v*57),5)
				q.add(rainbow(a/(2*math.Pi)+z*0.5+t*0.12),0.12+0.55*wave+0.24*mesh)
				q.add(pixel{190,210,255},0.48*math.Exp(-math.Pow((r-0.42)/0.025,2)))
				q.add(pixel{255,230,255},1.4*math.Exp(-r*r/0.012))
			} else if r<0.65 {
				q.add(pixel{60,22,130},0.25*math.Exp(-math.Pow((r-0.44)/0.08,2)))
			}
		}
	}
	for ring:=0; ring<3; ring++ {
		angle := float64(ring)*math.Pi/3 + t*0.13
		tilt := 0.29+0.16*(1+math.Sin(t*0.6+float64(ring)*2.1))
		ca,sa := math.Cos(angle),math.Sin(angle)
		n := max(160,int(scale*12))
		for i:=0; i<n; i++ {
			a:=float64(i)*2*math.Pi/float64(n)
			u,v:=0.96*math.Cos(a),0.96*tilt*math.Sin(a)
			xx,yy:=u*ca-v*sa,u*sa+v*ca
			if math.Sin(a)<0 && math.Hypot(xx,yy)<0.44 { continue }
			fx,fy:=cx+xx*scale,cy+yy*scale
			c:=rainbow(float64(i)/float64(n)+t*0.20+float64(ring)/3)
			for y:=int(fy)-2;y<=int(fy)+2;y++ {
				for x:=int(fx)-2;x<=int(fx)+2;x++ {
					if x<0||x>=w||y<0||y>=h { continue }
					d:=math.Hypot(float64(x)-fx,float64(y)-fy)
					weight:=0.20*math.Exp(-d*d/2.2)+0.66*math.Exp(-d*d/0.27)
					p[y*w+x].add(c,weight*float64(w)/float64(max(w,h)))
				}
			}
		}
	}
	return p
}

func Frame(w, rows int, t float64) []string {
	if w<1||rows<1 { return nil }
	p:=scene(w,rows*2,t)
	out:=make([]string,rows)
	for y:=0;y<rows;y++ {
		var b strings.Builder
		for x:=0;x<w;x++ {
			a,z:=p[2*y*w+x],p[(2*y+1)*w+x]
			fmt.Fprintf(&b,"\x1b[38;2;%d;%d;%dm\x1b[48;2;%d;%d;%dm▀",clamp(a.r),clamp(a.g),clamp(a.b),clamp(z.r),clamp(z.g),clamp(z.b))
		}
		b.WriteString("\x1b[0m")
		out[y]=b.String()
	}
	return out
}
