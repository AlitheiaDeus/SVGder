use std::io::{self, BufReader, BufWriter, Read, Write};

#[derive(Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
}

impl Pt {
    #[inline(always)]
    fn sub(self, o: Pt) -> Pt {
        Pt {
            x: self.x - o.x,
            y: self.y - o.y,
        }
    }

    #[inline(always)]
    fn add(self, o: Pt) -> Pt {
        Pt {
            x: self.x + o.x,
            y: self.y + o.y,
        }
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Pt {
        Pt {
            x: self.x * s,
            y: self.y * s,
        }
    }

    #[inline(always)]
    fn dot(self, o: Pt) -> f64 {
        self.x * o.x + self.y * o.y
    }

    #[inline(always)]
    fn norm(self) -> f64 {
        self.x.hypot(self.y)
    }

    #[inline(always)]
    fn neg(self) -> Pt {
        Pt {
            x: -self.x,
            y: -self.y,
        }
    }
}

#[inline(always)]
fn unit(v: Pt) -> Pt {
    let n = v.norm();
    if n < 1e-8 {
        Pt { x: 1.0, y: 0.0 }
    } else {
        Pt {
            x: v.x / n,
            y: v.y / n,
        }
    }
}

fn point_at_arc_offset(
    pts: &[Pt],
    cum_len: &[f64],
    total_len: f64,
    idx: usize,
    offset: f64,
) -> Pt {
    let n = pts.len();
    let target = (cum_len[idx] + offset).rem_euclid(total_len);
    let pos = cum_len.partition_point(|&v| v <= target).saturating_sub(1) % n;
    let next_pos = (pos + 1) % n;
    let seg_len = if next_pos == 0 {
        total_len - cum_len[pos]
    } else {
        cum_len[next_pos] - cum_len[pos]
    };
    if seg_len <= 1e-6 {
        return pts[pos];
    }
    let t = if target < cum_len[pos] {
        (target + total_len - cum_len[pos]) / seg_len
    } else {
        (target - cum_len[pos]) / seg_len
    }
    .clamp(0.0, 1.0);
    pts[pos].scale(1.0 - t).add(pts[next_pos].scale(t))
}

fn detect_corners(pts: &[Pt], angle_threshold_deg: f64) -> Vec<usize> {
    let n = pts.len();
    if n < 6 {
        return (0..n).collect();
    }
    let window_px = 4.5_f64;
    let min_corner_sep_px = 6.0_f64;

    let mut cum_len = Vec::with_capacity(n);
    cum_len.push(0.0);
    let mut total_len = 0.0_f64;
    for i in 0..n {
        let next = pts[(i + 1) % n];
        let d = next.sub(pts[i]).norm();
        total_len += d;
        if i + 1 < n {
            cum_len.push(total_len);
        }
    }

    if total_len < window_px * 2.5 {
        return Vec::new();
    }

    let w = window_px.min(total_len * 0.18);
    let mut angles = vec![0.0_f64; n];
    for i in 0..n {
        let p_prev = point_at_arc_offset(pts, &cum_len, total_len, i, -w);
        let p_next = point_at_arc_offset(pts, &cum_len, total_len, i, w);
        let v1 = pts[i].sub(p_prev);
        let v2 = p_next.sub(pts[i]);
        let n1 = v1.norm();
        let n2 = v2.norm();
        if n1 < 1e-5 || n2 < 1e-5 {
            continue;
        }
        let cos_a = (v1.dot(v2) / (n1 * n2)).clamp(-1.0, 1.0);
        angles[i] = cos_a.acos().to_degrees();
    }

    let nbr = (n / 20).clamp(2, 8) as isize;
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for i in 0..n {
        if angles[i] < angle_threshold_deg {
            continue;
        }
        let mut is_max = true;
        for d in -nbr..=nbr {
            if d == 0 {
                continue;
            }
            let j = (i as isize + d).rem_euclid(n as isize) as usize;
            if angles[j] > angles[i] || (angles[j] == angles[i] && j < i) {
                is_max = false;
                break;
            }
        }
        if is_max {
            candidates.push((angles[i], i));
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut kept: Vec<usize> = Vec::new();
    for &(_, idx) in &candidates {
        let mut too_close = false;
        for &k in &kept {
            let mut d = (cum_len[idx] - cum_len[k]).abs();
            d = d.min(total_len - d);
            if d < min_corner_sep_px {
                too_close = true;
                break;
            }
        }
        if !too_close {
            kept.push(idx);
        }
    }
    kept.sort_unstable();
    kept
}

fn chord_params(seg: &[Pt], out_u: &mut Vec<f64>) {
    let n = seg.len();
    out_u.clear();
    out_u.push(0.0);
    let mut total = 0.0_f64;
    for i in 1..n {
        total += seg[i].sub(seg[i - 1]).norm();
        out_u.push(total);
    }
    if total < 1e-8 {
        let denom = (n - 1).max(1) as f64;
        for i in 0..n {
            out_u[i] = (i as f64) / denom;
        }
    } else {
        for v in out_u.iter_mut() {
            *v /= total;
        }
    }
}

#[inline(always)]
fn eval_cubic_pt(p0: Pt, p1: Pt, p2: Pt, p3: Pt, u: f64) -> Pt {
    let om = 1.0 - u;
    let om2 = om * om;
    let u2 = u * u;
    let b0 = om2 * om;
    let b1 = 3.0 * om2 * u;
    let b2 = 3.0 * om * u2;
    let b3 = u2 * u;
    Pt {
        x: b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
        y: b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
    }
}

fn generate_bezier(seg: &[Pt], u: &[f64], t1: Pt, t2: Pt) -> (Pt, Pt, Pt, Pt) {
    let p0 = seg[0];
    let p3 = seg[seg.len() - 1];
    let chord = p3.sub(p0).norm();
    if seg.len() <= 2 || chord < 1e-6 {
        let dist = chord / 3.0;
        return (p0, p0.add(t1.scale(dist)), p3.add(t2.scale(dist)), p3);
    }

    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut x0 = 0.0_f64;
    let mut x1 = 0.0_f64;

    for i in 0..seg.len() {
        let ui = u[i];
        let om = 1.0 - ui;
        let b1 = 3.0 * om * om * ui;
        let b2 = 3.0 * om * ui * ui;
        let b0 = om * om * om + b1;
        let b3 = ui * ui * ui + b2;

        let a1x = b1 * t1.x;
        let a1y = b1 * t1.y;
        let a2x = b2 * t2.x;
        let a2y = b2 * t2.y;

        c00 += a1x * a1x + a1y * a1y;
        c01 += a1x * a2x + a1y * a2y;
        c11 += a2x * a2x + a2y * a2y;

        let rx = seg[i].x - (b0 * p0.x + b3 * p3.x);
        let ry = seg[i].y - (b0 * p0.y + b3 * p3.y);
        x0 += rx * a1x + ry * a1y;
        x1 += rx * a2x + ry * a2y;
    }

    let det = c00 * c11 - c01 * c01;
    let (alpha1, alpha2) = if det.abs() > 1e-9 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (-1.0, -1.0)
    };

    let eps = 1e-6 * chord;
    if alpha1 < eps || alpha2 < eps || alpha1 > chord * 2.5 || alpha2 > chord * 2.5 {
        let dist = chord / 3.0;
        return (p0, p0.add(t1.scale(dist)), p3.add(t2.scale(dist)), p3);
    }

    (p0, p0.add(t1.scale(alpha1)), p3.add(t2.scale(alpha2)), p3)
}

fn reparameterize(seg: &[Pt], u: &mut [f64], p0: Pt, p1: Pt, p2: Pt, p3: Pt) {
    let n = seg.len();
    let d1_0 = p1.sub(p0);
    let d1_1 = p2.sub(p1);
    let d1_2 = p3.sub(p2);
    let d2_0 = p2.sub(p1.scale(2.0)).add(p0);
    let d2_1 = p3.sub(p2.scale(2.0)).add(p1);

    for i in 1..(n - 1) {
        let ui = u[i];
        let om = 1.0 - ui;
        let q = eval_cubic_pt(p0, p1, p2, p3, ui);
        let d1 = Pt {
            x: 3.0 * om * om * d1_0.x + 6.0 * om * ui * d1_1.x + 3.0 * ui * ui * d1_2.x,
            y: 3.0 * om * om * d1_0.y + 6.0 * om * ui * d1_1.y + 3.0 * ui * ui * d1_2.y,
        };
        let d2 = Pt {
            x: 6.0 * om * d2_0.x + 6.0 * ui * d2_1.x,
            y: 6.0 * om * d2_0.y + 6.0 * ui * d2_1.y,
        };
        let diff = q.sub(seg[i]);
        let num = diff.dot(d1);
        let den = d1.dot(d1) + diff.dot(d2);
        if den.abs() > 1e-8 {
            u[i] = (ui - num / den).clamp(0.0, 1.0);
        }
    }
    u[0] = 0.0;
    u[n - 1] = 1.0;
}

fn max_error(seg: &[Pt], u: &[f64], p0: Pt, p1: Pt, p2: Pt, p3: Pt) -> (f64, usize) {
    let mut best_err = -1.0_f64;
    let mut best_idx = 0_usize;
    for i in 0..seg.len() {
        let q = eval_cubic_pt(p0, p1, p2, p3, u[i]);
        let d = q.sub(seg[i]).norm();
        if d > best_err {
            best_err = d;
            best_idx = i;
        }
    }
    (best_err, best_idx)
}

#[inline]
fn endpoint_tangent(seg: &[Pt], at_start: bool) -> Pt {
    let k = 4.min(seg.len() - 1);
    if k == 0 {
        return Pt { x: 1.0, y: 0.0 };
    }
    if at_start {
        unit(seg[k].sub(seg[0]))
    } else {
        unit(seg[seg.len() - 1 - k].sub(seg[seg.len() - 1]))
    }
}

enum Cmd {
    Line(Pt),
    Cubic(Pt, Pt, Pt),
}

fn fit_cubic_recursive(
    seg: &[Pt],
    t1: Pt,
    t2: Pt,
    tolerance: f64,
    depth: usize,
    out: &mut Vec<Cmd>,
    u_buf: &mut Vec<f64>,
) {
    let n = seg.len();
    if n <= 2 {
        out.push(Cmd::Line(seg[n - 1]));
        return;
    }

    let p0 = seg[0];
    let p3 = seg[n - 1];
    let line_vec = p3.sub(p0);
    let line_len = line_vec.norm();
    if line_len > 1e-6 {
        let unit_line = Pt {
            x: line_vec.x / line_len,
            y: line_vec.y / line_len,
        };
        let mut is_line = true;
        let perp_lim = tolerance * 0.45;
        let proj_max = line_len + tolerance;
        for &pt in seg {
            let rel = pt.sub(p0);
            let proj = rel.dot(unit_line);
            if proj < -tolerance || proj > proj_max {
                is_line = false;
                break;
            }
            let perp = Pt {
                x: rel.x - proj * unit_line.x,
                y: rel.y - proj * unit_line.y,
            }
            .norm();
            if perp > perp_lim {
                is_line = false;
                break;
            }
        }
        if is_line {
            out.push(Cmd::Line(p3));
            return;
        }
    }

    chord_params(seg, u_buf);
    let (_, mut p1, mut p2, _) = generate_bezier(seg, u_buf, t1, t2);
    let (mut err, mut split_idx) = max_error(seg, u_buf, p0, p1, p2, p3);

    if err <= tolerance || depth >= 8 || n <= 4 {
        out.push(Cmd::Cubic(p1, p2, p3));
        return;
    }

    for _ in 0..2 {
        reparameterize(seg, u_buf, p0, p1, p2, p3);
        let (_, np1, np2, _) = generate_bezier(seg, u_buf, t1, t2);
        p1 = np1;
        p2 = np2;
        let (nerr, nsplit) = max_error(seg, u_buf, p0, p1, p2, p3);
        err = nerr;
        split_idx = nsplit;
        if err <= tolerance {
            out.push(Cmd::Cubic(p1, p2, p3));
            return;
        }
    }

    let s = split_idx.clamp(1, n - 2);
    let t_center = unit(seg[s + 1].sub(seg[s - 1]));
    fit_cubic_recursive(&seg[..=s], t1, t_center.neg(), tolerance, depth + 1, out, u_buf);
    fit_cubic_recursive(&seg[s..], t_center, t2, tolerance, depth + 1, out, u_buf);
}

#[inline]
fn fmt_num(val: f64, buf: &mut String) {
    let mut tmp = format!("{:.2}", val);
    if tmp.contains('.') {
        while tmp.ends_with('0') {
            tmp.pop();
        }
        if tmp.ends_with('.') {
            tmp.pop();
        }
    }
    if tmp == "-0" || tmp.is_empty() {
        buf.push('0');
    } else {
        buf.push_str(&tmp);
    }
}

fn append_cmds(cmds: &[Cmd], out: &mut String) {
    for cmd in cmds {
        match *cmd {
            Cmd::Line(p) => {
                out.push_str(" L ");
                fmt_num(p.x, out);
                out.push(' ');
                fmt_num(p.y, out);
            }
            Cmd::Cubic(p1, p2, p3) => {
                out.push_str(" C ");
                fmt_num(p1.x, out);
                out.push(' ');
                fmt_num(p1.y, out);
                out.push_str(", ");
                fmt_num(p2.x, out);
                out.push(' ');
                fmt_num(p2.y, out);
                out.push_str(", ");
                fmt_num(p3.x, out);
                out.push(' ');
                fmt_num(p3.y, out);
            }
        }
    }
}

fn fit_contour(
    pts: &[Pt],
    tolerance: f64,
    corner_angle_deg: f64,
    closed: bool,
    out_str: &mut String,
) {
    out_str.clear();
    let n = pts.len();
    if n < 2 {
        return;
    }

    let mut cmds = Vec::with_capacity(64);
    let mut u_buf = Vec::with_capacity(n);

    if !closed {
        let t1 = endpoint_tangent(pts, true);
        let t2 = endpoint_tangent(pts, false);
        fit_cubic_recursive(pts, t1, t2, tolerance, 0, &mut cmds, &mut u_buf);
        out_str.push_str("M ");
        fmt_num(pts[0].x, out_str);
        out_str.push(' ');
        fmt_num(pts[0].y, out_str);
        append_cmds(&cmds, out_str);
        return;
    }

    if n < 3 {
        return;
    }

    let corners = detect_corners(pts, corner_angle_deg);
    if corners.is_empty() {
        let mid = n / 2;
        let mut seg2 = Vec::with_capacity(n - mid + 1);
        seg2.extend_from_slice(&pts[mid..]);
        seg2.push(pts[0]);

        out_str.push_str("M ");
        fmt_num(pts[0].x, out_str);
        out_str.push(' ');
        fmt_num(pts[0].y, out_str);

        let t1_a = unit(pts[3 % n].sub(pts[(n - 3 % n) % n]));
        let t2_a = unit(pts[(mid + 3) % n].sub(pts[(mid + n - 3 % n) % n])).neg();
        fit_cubic_recursive(&pts[..=mid], t1_a, t2_a, tolerance, 0, &mut cmds, &mut u_buf);

        let t1_b = unit(pts[(mid + 3) % n].sub(pts[(mid + n - 3 % n) % n]));
        let t2_b = unit(pts[3 % n].sub(pts[(n - 3 % n) % n])).neg();
        fit_cubic_recursive(&seg2, t1_b, t2_b, tolerance, 0, &mut cmds, &mut u_buf);

        append_cmds(&cmds, out_str);
        out_str.push_str(" Z");
        return;
    }

    let start_pt = pts[corners[0]];
    out_str.push_str("M ");
    fmt_num(start_pt.x, out_str);
    out_str.push(' ');
    fmt_num(start_pt.y, out_str);

    let mut wrap_seg = Vec::new();
    for idx in 0..corners.len() {
        let c0 = corners[idx];
        let c1 = corners[(idx + 1) % corners.len()];
        let seg: &[Pt] = if c1 > c0 {
            &pts[c0..=c1]
        } else {
            wrap_seg.clear();
            wrap_seg.extend_from_slice(&pts[c0..]);
            wrap_seg.extend_from_slice(&pts[..=c1]);
            &wrap_seg
        };
        if seg.len() >= 2 {
            let t1 = endpoint_tangent(seg, true);
            let t2 = endpoint_tangent(seg, false);
            fit_cubic_recursive(seg, t1, t2, tolerance, 0, &mut cmds, &mut u_buf);
        }
    }

    append_cmds(&cmds, out_str);
    out_str.push_str(" Z");
}

fn main() {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());

    let mut hdr = [0_u8; 24];
    let mut pts: Vec<Pt> = Vec::with_capacity(2048);
    let mut coord_bytes: Vec<u8> = Vec::with_capacity(2048 * 16);
    let mut out_str = String::with_capacity(4096);

    loop {
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => {
                eprintln!("curves-rs read error: {}", e);
                std::process::exit(1);
            }
        }

        let n_pts = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let closed = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) != 0;
        let tolerance = f64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let corner_angle_deg = f64::from_le_bytes(hdr[16..24].try_into().unwrap());

        let payload_len = n_pts * 16;
        coord_bytes.resize(payload_len, 0);
        if payload_len > 0 {
            reader.read_exact(&mut coord_bytes).expect("payload read");
        }

        pts.clear();
        for chunk in coord_bytes.chunks_exact(16) {
            let x = f64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let y = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
            pts.push(Pt { x, y });
        }

        fit_contour(&pts, tolerance, corner_angle_deg, closed, &mut out_str);
        let _ = writeln!(writer, "{}", out_str);
        writer.flush().unwrap();
    }
}
