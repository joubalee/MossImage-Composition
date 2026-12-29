// A golden rectangle divided recursively into squares. The quarter-circle
// arcs form the familiar golden-spiral composition guide (not a log spiral).
export const PHI = (1 + Math.sqrt(5)) / 2;

export const defaultGoldenGuide = () => ({
  show_golden: false, golden_angle: 0, golden_flip_x: false, golden_flip_y: false,
  golden_scale: 1, golden_opacity: .75, golden_x: .5, golden_y: .5,
  golden_rectangles: true
});

export function goldenSpiralGeometry(turns = 12) {
  let x = 0, y = 0, w = PHI, h = 1;
  const squares = [], arcs = [];
  for (let i = 0; i < turns; i++) {
    const side = Math.min(w, h);
    let sx = x, sy = y, start, end;
    switch (i % 4) {
      case 0: // Remove the left square, arc from bottom left to top right.
        start = [x, y+side]; end = [x+side, y];
        x += side; w -= side;
        break;
      case 1:
        start = [x, y]; end = [x+side, y+side];
        y += side; h -= side;
        break;
      case 2:
        sx = x+w-side;
        start = [sx+side, y]; end = [sx, y+side];
        w -= side;
        break;
      default:
        sy = y+h-side;
        start = [x+side, sy+side]; end = [x, sy];
        h -= side;
    }
    squares.push({x:sx,y:sy,width:side,height:side});
    arcs.push({radius:side,start,end});
  }
  const path = arcs.length ?
    "M "+arcs[0].start.join(" ")+" "+arcs.map(a=>"A "+a.radius+" "+a.radius+" 0 0 1 "+a.end.join(" ")).join(" ")
    : "";
  return {width:PHI,height:1,squares,arcs,path};
}

export const GOLDEN_GEOMETRY = goldenSpiralGeometry();

// Fit the *rotated* golden rectangle uniformly into the actual image aspect.
// Flips are local to the spiral before rotation. Scale and center can then
// deliberately move the guide partly outside the canvas.
export function goldenTransform(width, height, settings) {
  const rad = settings.golden_angle * Math.PI / 180;
  const c = Math.abs(Math.cos(rad)), s = Math.abs(Math.sin(rad));
  const fit = Math.min(width/(PHI*c+s),height/(PHI*s+c));
  const scale = fit * settings.golden_scale;
  const sx = scale * (settings.golden_flip_x ? -1 : 1);
  const sy = scale * (settings.golden_flip_y ? -1 : 1);
  return {
    scale,
    transform: "translate("+width*settings.golden_x+" "+height*settings.golden_y+") "+
      "rotate("+settings.golden_angle+") scale("+sx+" "+sy+") translate("+(-PHI/2)+" -0.5)"
  };
}
