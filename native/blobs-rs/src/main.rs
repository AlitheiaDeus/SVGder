use std::env;
use std::f32::consts::PI;
use std::io::{self, BufWriter, Read, Write};

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16_777_216.0
    }

    #[inline(always)]
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline(always)]
    fn normal_approx(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        z * std
    }
}

fn median_u8_to_f32(vals: &mut [u8]) -> f32 {
    if vals.is_empty() {
        return 255.0;
    }
    vals.sort_unstable();
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2] as f32
    } else {
        (vals[n / 2 - 1] as f32 + vals[n / 2] as f32) * 0.5
    }
}

#[derive(Clone, Copy)]
struct BlobEval {
    gain: f32,
    color: [f32; 3],
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_blob(
    target: &[f32],
    canvas: &[f32],
    ww: usize,
    wh: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    angle: f32,
    alpha: f32,
    soft: bool,
    sharpness: f32,
    w_buf: &mut [f32],
) -> BlobEval {
    let extent_scale = if soft {
        (4.2 / sharpness.max(1.0)).sqrt()
    } else {
        1.05
    };
    let extent = (rx.max(ry) * extent_scale).ceil() + 1.0;
    let x0 = ((cx - extent).floor() as isize).max(0) as usize;
    let y0 = ((cy - extent).floor() as isize).max(0) as usize;
    let x1 = ((cx + extent).ceil() as isize).min(ww as isize) as usize;
    let y1 = ((cy + extent).ceil() as isize).min(wh as isize) as usize;

    if x1 <= x0 || y1 <= y0 {
        return BlobEval {
            gain: -1.0e18,
            color: [0.0; 3],
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
    }

    let ca = angle.cos();
    let sa = angle.sin();
    let inv_rx2 = 1.0 / rx.max(0.5).powi(2);
    let inv_ry2 = 1.0 / ry.max(0.5).powi(2);
    let cutoff = 4.2 / sharpness.max(1.0);
    let bw = x1 - x0;

    let mut w2 = 0.0_f32;
    let mut sum_wr0 = 0.0_f32;
    let mut sum_wr1 = 0.0_f32;
    let mut sum_wr2 = 0.0_f32;

    for y in y0..y1 {
        let gy = (y as f32) - cy;
        let row_base = y * ww;
        let w_row = (y - y0) * bw;
        for x in x0..x1 {
            let gx = (x as f32) - cx;
            let u = gx * ca + gy * sa;
            let v = -gx * sa + gy * ca;
            let dist2 = u * u * inv_rx2 + v * v * inv_ry2;

            let mask = if soft {
                if dist2 > cutoff {
                    0.0
                } else {
                    (-sharpness * dist2).exp()
                }
            } else if dist2 <= 1.0 {
                1.0
            } else {
                0.0
            };

            let w = alpha * mask;
            w_buf[w_row + (x - x0)] = w;
            if w > 0.0 {
                let pi = (row_base + x) * 3;
                let omw = 1.0 - w;
                w2 += w * w;
                sum_wr0 += w * (target[pi] - omw * canvas[pi]);
                sum_wr1 += w * (target[pi + 1] - omw * canvas[pi + 1]);
                sum_wr2 += w * (target[pi + 2] - omw * canvas[pi + 2]);
            }
        }
    }

    if w2 < 1e-6 {
        return BlobEval {
            gain: -1.0e18,
            color: [0.0; 3],
            x0,
            y0,
            x1,
            y1,
        };
    }

    let c0 = (sum_wr0 / w2).clamp(0.0, 255.0);
    let c1 = (sum_wr1 / w2).clamp(0.0, 255.0);
    let c2 = (sum_wr2 / w2).clamp(0.0, 255.0);

    let mut gain = 0.0_f32;
    for y in y0..y1 {
        let row_base = y * ww;
        let w_row = (y - y0) * bw;
        for x in x0..x1 {
            let w = w_buf[w_row + (x - x0)];
            if w > 0.0 {
                let pi = (row_base + x) * 3;
                let t0 = target[pi];
                let t1 = target[pi + 1];
                let t2 = target[pi + 2];
                let a0 = canvas[pi];
                let a1 = canvas[pi + 1];
                let a2 = canvas[pi + 2];

                let e0 = t0 - a0;
                let e1 = t1 - a1;
                let e2 = t2 - a2;
                let before = e0 * e0 + e1 * e1 + e2 * e2;

                let omw = 1.0 - w;
                let n0 = t0 - (omw * a0 + w * c0);
                let n1 = t1 - (omw * a1 + w * c1);
                let n2 = t2 - (omw * a2 + w * c2);
                let after = n0 * n0 + n1 * n1 + n2 * n2;
                gain += before - after;
            }
        }
    }

    BlobEval {
        gain,
        color: [c0, c1, c2],
        x0,
        y0,
        x1,
        y1,
    }
}

fn commit_blob(
    canvas: &mut [f32],
    ww: usize,
    eval: &BlobEval,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    angle: f32,
    alpha: f32,
    soft: bool,
    sharpness: f32,
) {
    let ca = angle.cos();
    let sa = angle.sin();
    let inv_rx2 = 1.0 / rx.max(0.5).powi(2);
    let inv_ry2 = 1.0 / ry.max(0.5).powi(2);
    let cutoff = 4.2 / sharpness.max(1.0);

    for y in eval.y0..eval.y1 {
        let gy = (y as f32) - cy;
        let row_base = y * ww;
        for x in eval.x0..eval.x1 {
            let gx = (x as f32) - cx;
            let u = gx * ca + gy * sa;
            let v = -gx * sa + gy * ca;
            let dist2 = u * u * inv_rx2 + v * v * inv_ry2;

            let mask = if soft {
                if dist2 > cutoff {
                    0.0
                } else {
                    (-sharpness * dist2).exp()
                }
            } else if dist2 <= 1.0 {
                1.0
            } else {
                0.0
            };

            let w = alpha * mask;
            if w > 0.0 {
                let pi = (row_base + x) * 3;
                let omw = 1.0 - w;
                canvas[pi] = omw * canvas[pi] + w * eval.color[0];
                canvas[pi + 1] = omw * canvas[pi + 1] + w * eval.color[1];
                canvas[pi + 2] = omw * canvas[pi + 2] + w * eval.color[2];
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        eprintln!(
            "Usage: blobs-rs <ww> <wh> <n_blobs> <candidates_per_step> <soft_gaussian:0|1> <seed>"
        );
        std::process::exit(2);
    }

    let ww: usize = args[1].parse().expect("ww");
    let wh: usize = args[2].parse().expect("wh");
    let n_blobs: usize = args[3].parse().expect("n_blobs");
    let candidates_per_step: usize = args[4].parse().expect("candidates_per_step");
    let soft_gaussian: bool = args[5].parse::<i32>().expect("soft") != 0;
    let seed: u64 = args[6].parse().expect("seed");

    let expected_bytes = ww * wh * 3;
    let mut raw = Vec::with_capacity(expected_bytes);
    io::stdin().read_to_end(&mut raw).expect("stdin read");
    if raw.len() != expected_bytes {
        eprintln!("Expected {} RGB bytes, got {}", expected_bytes, raw.len());
        std::process::exit(2);
    }

    let target: Vec<f32> = raw.iter().map(|&b| b as f32).collect();
    let n_pix = ww * wh;

    // Grayscale & 3x3 Sobel for edge-aligned anisotropic proposals
    let mut gray = vec![0.0_f32; n_pix];
    for i in 0..n_pix {
        let pi = i * 3;
        gray[i] = 0.299 * target[pi] + 0.587 * target[pi + 1] + 0.114 * target[pi + 2];
    }

    let mut grad_mag = vec![0.0_f32; n_pix];
    let mut edge_tangent = vec![0.0_f32; n_pix];
    let sample_g = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, (ww - 1) as isize) as usize;
        let cy = y.clamp(0, (wh - 1) as isize) as usize;
        gray[cy * ww + cx]
    };
    for y in 0..wh {
        let yi = y as isize;
        for x in 0..ww {
            let xi = x as isize;
            let tl = sample_g(xi - 1, yi - 1);
            let tc = sample_g(xi, yi - 1);
            let tr = sample_g(xi + 1, yi - 1);
            let ml = sample_g(xi - 1, yi);
            let mr = sample_g(xi + 1, yi);
            let bl = sample_g(xi - 1, yi + 1);
            let bc = sample_g(xi, yi + 1);
            let br = sample_g(xi + 1, yi + 1);

            let gx = (-tl + tr) + 2.0 * (-ml + mr) + (-bl + br);
            let gy = (-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br);
            let idx = y * ww + x;
            grad_mag[idx] = gx.hypot(gy);
            edge_tangent[idx] = gy.atan2(gx) + PI * 0.5;
        }
    }

    // Border median background
    let mut rs = Vec::with_capacity(2 * ww + 2 * wh);
    let mut gs = Vec::with_capacity(2 * ww + 2 * wh);
    let mut bs = Vec::with_capacity(2 * ww + 2 * wh);
    for x in 0..ww {
        let pt = x * 3;
        rs.push(raw[pt]);
        gs.push(raw[pt + 1]);
        bs.push(raw[pt + 2]);
        let pb = ((wh - 1) * ww + x) * 3;
        rs.push(raw[pb]);
        gs.push(raw[pb + 1]);
        bs.push(raw[pb + 2]);
    }
    for y in 0..wh {
        let pl = (y * ww) * 3;
        rs.push(raw[pl]);
        gs.push(raw[pl + 1]);
        bs.push(raw[pl + 2]);
        let pr = (y * ww + (ww - 1)) * 3;
        rs.push(raw[pr]);
        gs.push(raw[pr + 1]);
        bs.push(raw[pr + 2]);
    }
    let bg_rgb = [
        median_u8_to_f32(&mut rs),
        median_u8_to_f32(&mut gs),
        median_u8_to_f32(&mut bs),
    ];

    let mut canvas = Vec::with_capacity(expected_bytes);
    for _ in 0..n_pix {
        canvas.extend_from_slice(&bg_rgb);
    }

    let mut cdf = vec![0.0_f64; n_pix];
    let mut w_buf = vec![0.0_f32; n_pix];
    let mut rng = XorShift64::new(seed);
    let mut chosen: Vec<(f32, f32, f32, f32, f32, f32, f32, [f32; 3])> = Vec::with_capacity(n_blobs);

    let min_dim = ww.min(wh) as f32;
    let w_lim = (ww - 1) as f32;
    let h_lim = (wh - 1) as f32;
    let rx_max_lim = (ww as f32) * 0.55;
    let ry_max_lim = (wh as f32) * 0.55;

    for i in 0..n_blobs {
        let mut total_err = 0.0_f64;
        for p in 0..n_pix {
            let pi = p * 3;
            let d0 = (target[pi] - canvas[pi]) as f64;
            let d1 = (target[pi + 1] - canvas[pi + 1]) as f64;
            let d2 = (target[pi + 2] - canvas[pi + 2]) as f64;
            total_err += d0 * d0 + d1 * d1 + d2 * d2;
            cdf[p] = total_err;
        }
        if total_err < 1e-3 {
            break;
        }

        let progress = (i as f32) / (n_blobs.max(1) as f32);
        let sharpness = 2.6 + 5.4 * progress.powf(1.15);
        let max_r = (min_dim * (0.34 * (1.0 - progress).powf(1.35) + 0.03)).max(4.5);
        let min_r = (max_r * (0.14 * (1.0 - 0.65 * progress))).max(0.75);

        let mut best_eval = BlobEval {
            gain: -1.0e18,
            color: [0.0; 3],
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
        let mut best_params = [0.0_f32; 6];
        let mut has_best = false;

        for cand_idx in 0..candidates_per_step {
            let u = (rng.next_f32() as f64) * total_err;
            let flat_idx = cdf.partition_point(|&v| v < u).min(n_pix - 1);
            let iy = flat_idx / ww;
            let ix = flat_idx % ww;
            let cy = iy as f32;
            let cx = ix as f32;

            let (rx, ry, angle) = if cand_idx % 2 == 0 && grad_mag[flat_idx] > 12.0 {
                let rx = rng.uniform((min_r * 1.8).max(2.0), (max_r * 0.75).max(4.5));
                let ry = rng.uniform((min_r * 0.5).max(0.65), (min_r * 1.8).max(1.4));
                let a = (edge_tangent[flat_idx] + rng.normal_approx(0.14)).rem_euclid(PI);
                (rx, ry, a)
            } else {
                (
                    rng.uniform(min_r, max_r),
                    rng.uniform(min_r, max_r),
                    rng.uniform(0.0, PI),
                )
            };
            let alpha = rng.uniform(0.45, 0.94);

            let ev = eval_blob(
                &target,
                &canvas,
                ww,
                wh,
                cx,
                cy,
                rx,
                ry,
                angle,
                alpha,
                soft_gaussian,
                sharpness,
                &mut w_buf,
            );
            if ev.gain > best_eval.gain {
                best_eval = ev;
                best_params = [cx, cy, rx, ry, angle, alpha];
                has_best = true;
            }
        }

        if !has_best || best_eval.gain <= 0.0 {
            continue;
        }

        let pos_step = (best_params[2].min(best_params[3]) * 0.45).clamp(0.8, 3.5);
        let steps = [
            pos_step,
            pos_step,
            (best_params[2] * 0.25).max(0.4),
            (best_params[3] * 0.25).max(0.35),
            0.28_f32,
            0.12_f32,
        ];

        for round_scale in [1.0_f32, 0.45_f32] {
            for p_idx in 0..6 {
                for sign in [-1.0_f32, 1.0_f32] {
                    let mut cand = best_params;
                    cand[p_idx] += sign * steps[p_idx] * round_scale;
                    cand[0] = cand[0].clamp(0.0, w_lim);
                    cand[1] = cand[1].clamp(0.0, h_lim);
                    cand[2] = cand[2].clamp(0.65, rx_max_lim);
                    cand[3] = cand[3].clamp(0.65, ry_max_lim);
                    cand[5] = cand[5].clamp(0.2, 0.96);

                    let ev = eval_blob(
                        &target,
                        &canvas,
                        ww,
                        wh,
                        cand[0],
                        cand[1],
                        cand[2],
                        cand[3],
                        cand[4],
                        cand[5],
                        soft_gaussian,
                        sharpness,
                        &mut w_buf,
                    );
                    if ev.gain > best_eval.gain {
                        best_eval = ev;
                        best_params = cand;
                    }
                }
            }
        }

        commit_blob(
            &mut canvas,
            ww,
            &best_eval,
            best_params[0],
            best_params[1],
            best_params[2],
            best_params[3],
            best_params[4],
            best_params[5],
            soft_gaussian,
            sharpness,
        );

        chosen.push((
            best_params[0],
            best_params[1],
            best_params[2],
            best_params[3],
            best_params[4],
            best_params[5],
            sharpness,
            best_eval.color,
        ));
    }

    let mut sq_err = 0.0_f64;
    for i in 0..expected_bytes {
        let d = (target[i] - canvas[i]) as f64;
        sq_err += d * d;
    }
    let rmse = (sq_err / (expected_bytes as f64)).sqrt();

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    writeln!(
        out,
        "META {} {} {} {:.4}",
        bg_rgb[0].round() as i32,
        bg_rgb[1].round() as i32,
        bg_rgb[2].round() as i32,
        rmse
    )
    .unwrap();
    for (cx, cy, rx, ry, angle, alpha, sharpness, c) in chosen {
        writeln!(
            out,
            "{:.3} {:.3} {:.3} {:.3} {:.5} {:.4} {:.4} {} {} {}",
            cx,
            cy,
            rx,
            ry,
            angle,
            alpha,
            sharpness,
            c[0].round().clamp(0.0, 255.0) as i32,
            c[1].round().clamp(0.0, 255.0) as i32,
            c[2].round().clamp(0.0, 255.0) as i32
        )
        .unwrap();
    }
    out.flush().unwrap();
}
