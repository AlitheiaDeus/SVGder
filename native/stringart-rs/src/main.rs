use std::env;
use std::f64::consts::PI;
use std::io::{self, BufWriter, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, RwLock};
use std::thread;

const SAMPLES_PER_CHORD: usize = 64;
const CMYK_PALETTE: [[f32; 3]; 4] = [
    [0.0, 183.0, 235.0],
    [255.0, 0.0, 144.0],
    [255.0, 239.0, 0.0],
    [17.0, 17.0, 17.0],
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorMode {
    Color,
    Mono,
    Cmyk,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CropMode {
    Rect,
    Circle,
}

struct Chord {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    len: f32,
    idx: [u32; SAMPLES_PER_CHORD],
}

#[derive(Clone, Copy)]
struct StepBest {
    gain: f32,
    cand_pos: usize,
    color: [f32; 3],
}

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
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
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

fn build_chord_pool(
    ww: usize,
    wh: usize,
    pins: usize,
    ring_scale: f64,
    crop: CropMode,
) -> Vec<Chord> {
    let cx = ww as f64 * 0.5;
    let cy = wh as f64 * 0.5;
    let radius = (ww as f64).hypot(wh as f64) * 0.5 * ring_scale.max(1.0);

    let mut px = Vec::with_capacity(pins);
    let mut py = Vec::with_capacity(pins);
    for k in 0..pins {
        let theta = 2.0 * PI * (k as f64) / (pins as f64);
        px.push(cx + radius * theta.cos());
        py.push(cy + radius * theta.sin());
    }

    let max_x = (ww - 1) as f64;
    let max_y = (wh - 1) as f64;
    let r_crop = (ww.min(wh) as f64) * 0.5 - 0.5;

    let mut chords = Vec::with_capacity(pins * pins / 4);
    for i in 0..pins {
        let x0 = px[i];
        let y0 = py[i];
        for j in (i + 1)..pins {
            let dx = px[j] - x0;
            let dy = py[j] - y0;

            let mut t0 = 0.0_f64;
            let mut t1 = 1.0_f64;
            let mut alive = true;

            for &(p, q) in &[
                (-dx, x0),
                (dx, max_x - x0),
                (-dy, y0),
                (dy, max_y - y0),
            ] {
                if p.abs() < 1e-12 {
                    if q < 0.0 {
                        alive = false;
                        break;
                    }
                } else {
                    let r = q / p;
                    if p < 0.0 {
                        if r > t0 {
                            t0 = r;
                        }
                    } else if r < t1 {
                        t1 = r;
                    }
                }
            }
            if !alive || t0 >= t1 {
                continue;
            }

            if crop == CropMode::Circle {
                let fx = x0 - cx;
                let fy = y0 - cy;
                let a = dx * dx + dy * dy;
                let b = 2.0 * (fx * dx + fy * dy);
                let c = fx * fx + fy * fy - r_crop * r_crop;
                let disc = b * b - 4.0 * a * c;
                if disc <= 0.0 || a <= 1e-9 {
                    continue;
                }
                let sq = disc.sqrt();
                let tc0 = (-b - sq) / (2.0 * a);
                let tc1 = (-b + sq) / (2.0 * a);
                if tc0 > t0 {
                    t0 = tc0;
                }
                if tc1 < t1 {
                    t1 = tc1;
                }
                if t0 >= t1 {
                    continue;
                }
            }

            let cx1 = (x0 + t0 * dx) as f32;
            let cy1 = (y0 + t0 * dy) as f32;
            let cx2 = (x0 + t1 * dx) as f32;
            let cy2 = (y0 + t1 * dy) as f32;
            let len = (cx2 - cx1).hypot(cy2 - cy1);
            if len < 4.0 {
                continue;
            }

            let mut idx = [0_u32; SAMPLES_PER_CHORD];
            let dcx = cx2 - cx1;
            let dcy = cy2 - cy1;
            let denom = (SAMPLES_PER_CHORD - 1) as f32;
            let w_max = (ww - 1) as f32;
            let h_max = (wh - 1) as f32;
            for s in 0..SAMPLES_PER_CHORD {
                let t = (s as f32) / denom;
                let xs = (cx1 + t * dcx).round().clamp(0.0, w_max) as usize;
                let ys = (cy1 + t * dcy).round().clamp(0.0, h_max) as usize;
                idx[s] = ((ys * ww + xs) * 3) as u32;
            }

            chords.push(Chord {
                x1: cx1,
                y1: cy1,
                x2: cx2,
                y2: cy2,
                len,
                idx,
            });
        }
    }
    chords
}

#[inline]
fn eval_range(
    chords: &[Chord],
    cand: &[usize],
    range: std::ops::Range<usize>,
    target: &[f32],
    canvas: &[f32],
    color_mode: ColorMode,
    alpha: f32,
) -> StepBest {
    let alpha2 = alpha * alpha;
    let inv_alpha = 1.0 / alpha;
    let inv_samples = 1.0 / (SAMPLES_PER_CHORD as f32);

    let mut best = StepBest {
        gain: -1.0e30,
        cand_pos: 0,
        color: [0.0; 3],
    };

    for pos in range {
        let ch = &chords[cand[pos]];
        let weight = ch.len * inv_samples;

        match color_mode {
            ColorMode::Color => {
                let mut sum_c0 = 0.0_f32;
                let mut sum_c1 = 0.0_f32;
                let mut sum_c2 = 0.0_f32;
                for &p in &ch.idx {
                    let pi = p as usize;
                    let a0 = canvas[pi];
                    let a1 = canvas[pi + 1];
                    let a2 = canvas[pi + 2];
                    sum_c0 += a0 + (target[pi] - a0) * inv_alpha;
                    sum_c1 += a1 + (target[pi + 1] - a1) * inv_alpha;
                    sum_c2 += a2 + (target[pi + 2] - a2) * inv_alpha;
                }
                let c0 = (sum_c0 * inv_samples).clamp(0.0, 255.0);
                let c1 = (sum_c1 * inv_samples).clamp(0.0, 255.0);
                let c2 = (sum_c2 * inv_samples).clamp(0.0, 255.0);

                let mut g = 0.0_f32;
                for &p in &ch.idx {
                    let pi = p as usize;
                    let a0 = canvas[pi];
                    let a1 = canvas[pi + 1];
                    let a2 = canvas[pi + 2];
                    let r0 = target[pi] - a0;
                    let r1 = target[pi + 1] - a1;
                    let r2 = target[pi + 2] - a2;
                    let d0 = c0 - a0;
                    let d1 = c1 - a1;
                    let d2 = c2 - a2;
                    g += 2.0 * alpha * (r0 * d0 + r1 * d1 + r2 * d2)
                        - alpha2 * (d0 * d0 + d1 * d1 + d2 * d2);
                }
                let gain = g * weight;
                if gain > best.gain {
                    best.gain = gain;
                    best.cand_pos = pos;
                    best.color = [c0, c1, c2];
                }
            }
            ColorMode::Mono => {
                let mut g = 0.0_f32;
                for &p in &ch.idx {
                    let pi = p as usize;
                    let a0 = canvas[pi];
                    let a1 = canvas[pi + 1];
                    let a2 = canvas[pi + 2];
                    let r0 = target[pi] - a0;
                    let r1 = target[pi + 1] - a1;
                    let r2 = target[pi + 2] - a2;
                    g += -2.0 * alpha * (r0 * a0 + r1 * a1 + r2 * a2)
                        - alpha2 * (a0 * a0 + a1 * a1 + a2 * a2);
                }
                let gain = g * weight;
                if gain > best.gain {
                    best.gain = gain;
                    best.cand_pos = pos;
                    best.color = [0.0, 0.0, 0.0];
                }
            }
            ColorMode::Cmyk => {
                let mut g0 = 0.0_f32;
                let mut g1 = 0.0_f32;
                let mut g2 = 0.0_f32;
                let mut g3 = 0.0_f32;
                for &p in &ch.idx {
                    let pi = p as usize;
                    let a0 = canvas[pi];
                    let a1 = canvas[pi + 1];
                    let a2 = canvas[pi + 2];
                    let r0 = target[pi] - a0;
                    let r1 = target[pi + 1] - a1;
                    let r2 = target[pi + 2] - a2;

                    for (k, pal) in CMYK_PALETTE.iter().enumerate() {
                        let d0 = pal[0] - a0;
                        let d1 = pal[1] - a1;
                        let d2 = pal[2] - a2;
                        let v = 2.0 * alpha * (r0 * d0 + r1 * d1 + r2 * d2)
                            - alpha2 * (d0 * d0 + d1 * d1 + d2 * d2);
                        match k {
                            0 => g0 += v,
                            1 => g1 += v,
                            2 => g2 += v,
                            _ => g3 += v,
                        }
                    }
                }
                let gains = [g0 * weight, g1 * weight, g2 * weight, g3 * weight];
                for k in 0..4 {
                    if gains[k] > best.gain {
                        best.gain = gains[k];
                        best.cand_pos = pos;
                        best.color = CMYK_PALETTE[k];
                    }
                }
            }
        }
    }
    best
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 11 {
        eprintln!(
            "Usage: stringart-rs <ww> <wh> <lines> <pins> <ring_scale> <color_mode> <crop> <alpha> <candidates_per_step> <seed>"
        );
        std::process::exit(2);
    }

    let ww: usize = args[1].parse().expect("ww");
    let wh: usize = args[2].parse().expect("wh");
    let lines: usize = args[3].parse().expect("lines");
    let pins: usize = args[4].parse().expect("pins");
    let ring_scale: f64 = args[5].parse().expect("ring_scale");
    let color_mode = match args[6].as_str() {
        "mono" => ColorMode::Mono,
        "cmyk" => ColorMode::Cmyk,
        _ => ColorMode::Color,
    };
    let crop = match args[7].as_str() {
        "circle" => CropMode::Circle,
        _ => CropMode::Rect,
    };
    let alpha: f32 = args[8].parse::<f32>().expect("alpha").clamp(0.02, 1.0);
    let candidates_per_step: usize = args[9].parse().expect("candidates_per_step");
    let seed: u64 = args[10].parse().expect("seed");

    let expected_bytes = ww * wh * 3;
    let mut raw = Vec::with_capacity(expected_bytes);
    io::stdin().read_to_end(&mut raw).expect("stdin read");
    if raw.len() != expected_bytes {
        eprintln!("Expected {} RGB bytes, got {}", expected_bytes, raw.len());
        std::process::exit(2);
    }

    let target: Vec<f32> = raw.iter().map(|&b| b as f32).collect();

    let bg_rgb: [f32; 3] = if color_mode == ColorMode::Color {
        let mut rs = Vec::with_capacity(2 * ww + 2 * wh);
        let mut gs = Vec::with_capacity(2 * ww + 2 * wh);
        let mut bs = Vec::with_capacity(2 * ww + 2 * wh);
        for x in 0..ww {
            let p_top = x * 3;
            rs.push(raw[p_top]);
            gs.push(raw[p_top + 1]);
            bs.push(raw[p_top + 2]);
            let p_bot = ((wh - 1) * ww + x) * 3;
            rs.push(raw[p_bot]);
            gs.push(raw[p_bot + 1]);
            bs.push(raw[p_bot + 2]);
        }
        for y in 0..wh {
            let p_left = (y * ww) * 3;
            rs.push(raw[p_left]);
            gs.push(raw[p_left + 1]);
            bs.push(raw[p_left + 2]);
            let p_right = (y * ww + (ww - 1)) * 3;
            rs.push(raw[p_right]);
            gs.push(raw[p_right + 1]);
            bs.push(raw[p_right + 2]);
        }
        [
            median_u8_to_f32(&mut rs),
            median_u8_to_f32(&mut gs),
            median_u8_to_f32(&mut bs),
        ]
    } else {
        [255.0, 255.0, 255.0]
    };

    let mut canvas_init = Vec::with_capacity(expected_bytes);
    for _ in 0..(ww * wh) {
        canvas_init.extend_from_slice(&bg_rgb);
    }

    let chords = build_chord_pool(ww, wh, pins.max(12), ring_scale, crop);
    let m = chords.len();
    let full_scan = candidates_per_step == 0 || candidates_per_step >= m;
    let batch = if m == 0 {
        0
    } else if full_scan {
        m
    } else {
        candidates_per_step.max(16).min(m)
    };

    let mut rng = XorShift64::new(seed);
    let mut chosen: Vec<(f32, f32, f32, f32, [f32; 3])> = Vec::with_capacity(lines);

    let canvas_lock = RwLock::new(canvas_init);

    if m > 0 && lines > 0 {
        let n_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        let use_mt = n_threads > 1 && batch >= 1024;

        let cand_lock = RwLock::new((0..m).collect::<Vec<usize>>());
        let batch_len = AtomicUsize::new(batch);
        let quit = AtomicBool::new(false);
        let barrier_start = Barrier::new(if use_mt { n_threads + 1 } else { 1 });
        let barrier_end = Barrier::new(if use_mt { n_threads + 1 } else { 1 });
        let worker_results: Vec<Mutex<StepBest>> = (0..n_threads)
            .map(|_| {
                Mutex::new(StepBest {
                    gain: -1.0e30,
                    cand_pos: 0,
                    color: [0.0; 3],
                })
            })
            .collect();

        let commit_chord = |pool_i: usize, best_color: [f32; 3]| -> (f32, f32, f32, f32, [f32; 3]) {
            let ch = &chords[pool_i];
            let n_dense = (ch.len.ceil() as usize).max(2);
            let denom = (n_dense - 1) as f32;
            let dx = ch.x2 - ch.x1;
            let dy = ch.y2 - ch.y1;
            let w_max = (ww - 1) as f32;
            let h_max = (wh - 1) as f32;

            let mut canvas = canvas_lock.write().unwrap();
            let one_minus_a = 1.0 - alpha;
            let ac0 = alpha * best_color[0];
            let ac1 = alpha * best_color[1];
            let ac2 = alpha * best_color[2];
            let mut prev_pix = usize::MAX;
            for s in 0..n_dense {
                let t = (s as f32) / denom;
                let xs = (ch.x1 + t * dx).round().clamp(0.0, w_max) as usize;
                let ys = (ch.y1 + t * dy).round().clamp(0.0, h_max) as usize;
                let pix = (ys * ww + xs) * 3;
                if pix != prev_pix {
                    canvas[pix] = one_minus_a * canvas[pix] + ac0;
                    canvas[pix + 1] = one_minus_a * canvas[pix + 1] + ac1;
                    canvas[pix + 2] = one_minus_a * canvas[pix + 2] + ac2;
                    prev_pix = pix;
                }
            }
            (ch.x1, ch.y1, ch.x2, ch.y2, best_color)
        };

        if use_mt {
            thread::scope(|s| {
                for tid in 0..n_threads {
                    let chords_ref = &chords;
                    let cand_ref = &cand_lock;
                    let canvas_ref = &canvas_lock;
                    let target_ref = &target;
                    let b_len_ref = &batch_len;
                    let quit_ref = &quit;
                    let b_start = &barrier_start;
                    let b_end = &barrier_end;
                    let res_slot = &worker_results[tid];

                    s.spawn(move || loop {
                        b_start.wait();
                        if quit_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let cur_batch = b_len_ref.load(Ordering::Relaxed);
                        let chunk = (cur_batch + n_threads - 1) / n_threads;
                        let start = (tid * chunk).min(cur_batch);
                        let end = ((tid + 1) * chunk).min(cur_batch);

                        let best = if start < end {
                            let cand_g = cand_ref.read().unwrap();
                            let canvas_g = canvas_ref.read().unwrap();
                            eval_range(
                                chords_ref,
                                &cand_g,
                                start..end,
                                target_ref,
                                &canvas_g,
                                color_mode,
                                alpha,
                            )
                        } else {
                            StepBest {
                                gain: -1.0e30,
                                cand_pos: 0,
                                color: [0.0; 3],
                            }
                        };
                        *res_slot.lock().unwrap() = best;
                        b_end.wait();
                    });
                }

                for _ in 0..lines {
                    if !full_scan {
                        let mut cand_g = cand_lock.write().unwrap();
                        if cand_g.len() != batch {
                            cand_g.resize(batch, 0);
                        }
                        for slot in cand_g.iter_mut() {
                            *slot = rng.gen_range(m);
                        }
                    }

                    barrier_start.wait();
                    barrier_end.wait();

                    let mut best = StepBest {
                        gain: -1.0e30,
                        cand_pos: 0,
                        color: [0.0; 3],
                    };
                    for slot in &worker_results {
                        let r = *slot.lock().unwrap();
                        if r.gain > best.gain {
                            best = r;
                        }
                    }

                    if best.gain <= 0.0 {
                        break;
                    }

                    let pool_i = cand_lock.read().unwrap()[best.cand_pos];
                    chosen.push(commit_chord(pool_i, best.color));
                }

                quit.store(true, Ordering::Release);
                barrier_start.wait();
            });
        } else {
            let mut cand_vec: Vec<usize> = if full_scan {
                (0..m).collect()
            } else {
                vec![0; batch]
            };
            for _ in 0..lines {
                if !full_scan {
                    for slot in cand_vec.iter_mut() {
                        *slot = rng.gen_range(m);
                    }
                }
                let best = {
                    let canvas_g = canvas_lock.read().unwrap();
                    eval_range(
                        &chords,
                        &cand_vec,
                        0..batch,
                        &target,
                        &canvas_g,
                        color_mode,
                        alpha,
                    )
                };
                if best.gain <= 0.0 {
                    break;
                }
                let pool_i = cand_vec[best.cand_pos];
                chosen.push(commit_chord(pool_i, best.color));
            }
        }
    }

    let canvas = canvas_lock.into_inner().unwrap();
    let mut sq_err = 0.0_f64;
    for i in 0..target.len() {
        let d = (target[i] - canvas[i]) as f64;
        sq_err += d * d;
    }
    let rmse = (sq_err / (target.len() as f64)).sqrt();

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
    for (x1, y1, x2, y2, c) in chosen {
        writeln!(
            out,
            "{:.3} {:.3} {:.3} {:.3} {} {} {}",
            x1,
            y1,
            x2,
            y2,
            c[0].round().clamp(0.0, 255.0) as i32,
            c[1].round().clamp(0.0, 255.0) as i32,
            c[2].round().clamp(0.0, 255.0) as i32
        )
        .unwrap();
    }
    out.flush().unwrap();
}
