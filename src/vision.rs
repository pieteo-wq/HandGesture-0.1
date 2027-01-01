use image::{imageops::FilterType, RgbImage};
use ort::session::Session;
use std::env;
use std::path::PathBuf;
use v4l::buffer::Type;
use v4l::io::mmap::Stream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture;
use v4l::{Device, FourCC};

use crate::config::{CameraConfig, CameraSource};
use crate::gestures::{Landmark, MIDDLE_MCP, WRIST};

pub struct FrameData {
    pub rgb: RgbImage,
    pub landmarks: Option<Vec<Landmark>>,
}

#[derive(Debug, Clone, Copy)]
struct HandRoi {
    cx: f32,
    cy: f32,
    size: f32,
    rotation: f32,
}

pub fn default_models_dir() -> PathBuf {
    let base = env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::var_os("HOME")
                .map(|h| PathBuf::from(h).join(".local/share"))
                .unwrap_or_else(|| PathBuf::from(".local/share"))
        });
    base.join("handgestures").join("models")
}

/// Generate the 2016 SSD anchors for 192x192 MediaPipe palm detection.
fn generate_palm_anchors() -> Vec<(f32, f32)> {
    let mut anchors = Vec::with_capacity(2016);
    // Stride 8 -> 24x24, 2 anchors per cell = 1152
    for y in 0..24 {
        for x in 0..24 {
            let ax = (x as f32 + 0.5) / 24.0;
            let ay = (y as f32 + 0.5) / 24.0;
            anchors.push((ax, ay));
            anchors.push((ax, ay));
        }
    }
    // Stride 16 -> 12x12, 6 anchors per cell = 864
    for y in 0..12 {
        for x in 0..12 {
            let ax = (x as f32 + 0.5) / 12.0;
            let ay = (y as f32 + 0.5) / 12.0;
            for _ in 0..6 {
                anchors.push((ax, ay));
            }
        }
    }
    anchors
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

pub struct HandTracker {
    cfg: CameraConfig,
    stream: Option<Stream<'static>>,
    fourcc: FourCC,
    width: u32,
    height: u32,
    palm_session: Option<Session>,
    landmark_session: Option<Session>,
    anchors: Vec<(f32, f32)>,
    last_roi: Option<HandRoi>,
}

impl HandTracker {
    pub fn new(cfg: CameraConfig) -> Self {
        Self {
            cfg,
            stream: None,
            fourcc: FourCC::new(b"YUYV"),
            width: 640,
            height: 480,
            palm_session: None,
            landmark_session: None,
            anchors: generate_palm_anchors(),
            last_roi: None,
        }
    }

    pub fn is_open(&self) -> bool {
        self.stream.is_some()
    }

    pub fn open(&mut self) -> Result<(), String> {
        if self.is_open() {
            return Ok(());
        }

        let dev_idx = match &self.cfg.index {
            CameraSource::Index(idx) => *idx as usize,
            CameraSource::Url(url) => {
                return Err(format!(
                    "Stream URL '{url}' requires HTTP/FFmpeg support (use /dev/videoN via v4l2loopback in Rust)."
                ));
            }
        };

        let dev = Device::new(dev_idx)
            .map_err(|e| format!("Unable to open /dev/video{dev_idx}: {e}"))?;
        let fmt = dev
            .format()
            .map_err(|e| format!("Failed to read V4L2 format: {e}"))?;
        let mut req_fmt = fmt;
        req_fmt.width = self.cfg.width;
        req_fmt.height = self.cfg.height;
        // v4l2loopback returns EBUSY if a producer (e.g. scrcpy) is already streaming;
        // in that case, keep the active format reported by the device.
        let fmt = dev.set_format(&req_fmt).unwrap_or(fmt);

        self.width = fmt.width;
        self.height = fmt.height;
        self.fourcc = fmt.fourcc;

        // Leak Box<Device> for 'static mmap stream lifetime; released on close().
        let dev_box: &'static mut Device = Box::leak(Box::new(dev));
        let stream = Stream::with_buffers(dev_box, Type::VideoCapture, 4)
            .map_err(|e| format!("Failed to create V4L2 mmap stream: {e}"))?;
        self.stream = Some(stream);

        let models_dir = default_models_dir();
        let palm_path = models_dir.join("palm_detection.onnx");
        let lm_path = models_dir.join("hand_landmark.onnx");

        if palm_path.is_file() && lm_path.is_file() {
            if let Ok(env) = ort::init().build() {
                self.palm_session = Session::builder(&env)
                    .and_then(|mut b| b.commit_from_file(&palm_path))
                    .ok();
                self.landmark_session = Session::builder(&env)
                    .and_then(|mut b| b.commit_from_file(&lm_path))
                    .ok();
            }
        }

        Ok(())
    }

    pub fn close(&mut self) {
        self.stream = None;
        self.last_roi = None;
    }

    pub fn read(&mut self) -> Option<FrameData> {
        let stream = self.stream.as_mut()?;
        let (buf, _meta) = stream.next().ok()?;

        let mut rgb = match decode_frame(buf, self.width, self.height, self.fourcc) {
            Some(img) => img,
            None => {
                eprintln!("Unsupported V4L2 pixel format: {}", self.fourcc);
                return None;
            }
        };
        if self.cfg.flip_horizontal {
            image::imageops::flip_horizontal_in_place(&mut rgb);
        }

        let landmarks = self.track_hand(&rgb);
        Some(FrameData { rgb, landmarks })
    }

    fn track_hand(&mut self, rgb: &RgbImage) -> Option<Vec<Landmark>> {
        if self.last_roi.is_none() {
            self.last_roi = self.detect_palm_roi(rgb);
        }
        let roi = self.last_roi?;

        if let Some(lms) = self.infer_landmarks(rgb, roi) {
            self.last_roi = Some(roi_from_landmarks(&lms, rgb.width() as f32, rgb.height() as f32));
            return Some(lms);
        }

        // Fallback: re-run palm detection immediately if tracking lost
        self.last_roi = self.detect_palm_roi(rgb);
        let roi = self.last_roi?;
        let lms = self.infer_landmarks(rgb, roi)?;
        self.last_roi = Some(roi_from_landmarks(&lms, rgb.width() as f32, rgb.height() as f32));
        Some(lms)
    }

    fn detect_palm_roi(&mut self, rgb: &RgbImage) -> Option<HandRoi> {
        let palm_session = self.palm_session.as_mut()?;
        let w = rgb.width() as f32;
        let h = rgb.height() as f32;
        let max_dim = w.max(h);
        let pad_x = (max_dim - w) * 0.5;
        let pad_y = (max_dim - h) * 0.5;

        // Letterbox into 192x192 NHWC [0.0, 1.0]
        let resized = image::imageops::resize(
            rgb,
            ((w / max_dim) * 192.0).round() as u32,
            ((h / max_dim) * 192.0).round() as u32,
            FilterType::Triangle,
        );
        let mut input = vec![0.0f32; 192 * 192 * 3];
        let off_x = ((192 - resized.width()) / 2) as usize;
        let off_y = ((192 - resized.height()) / 2) as usize;
        for (x, y, px) in resized.enumerate_pixels() {
            let dx = off_x + x as usize;
            let dy = off_y + y as usize;
            if dx < 192 && dy < 192 {
                let base = (dy * 192 + dx) * 3;
                input[base] = px[0] as f32 / 255.0;
                input[base + 1] = px[1] as f32 / 255.0;
                input[base + 2] = px[2] as f32 / 255.0;
            }
        }

        let tensor =
            ort::value::TensorRef::from_array_view(([1usize, 192, 192, 3], input.as_slice()))
                .ok()?;
        let outputs = palm_session.run(ort::inputs![tensor]).ok()?;
        let (_r_shape, regs) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let (_c_shape, scores) = outputs[1].try_extract_tensor::<f32>().ok()?;

        let mut best_idx = None;
        let mut best_score = 0.5f32;
        for (i, &logit) in scores.iter().enumerate().take(self.anchors.len()) {
            let s = sigmoid(logit);
            if s > best_score {
                best_score = s;
                best_idx = Some(i);
            }
        }

        let idx = best_idx?;
        let (ax, ay) = self.anchors[idx];
        let r = &regs[idx * 18..(idx + 1) * 18];

        // Decode in letterboxed [0, 1] space, then un-letterbox to pixel space
        let cx_sq = ax + r[0] / 192.0;
        let cy_sq = ay + r[1] / 192.0;
        let bw_sq = r[2] / 192.0;
        let bh_sq = r[3] / 192.0;

        // Keypoint 0 (wrist) and Keypoint 2 (middle MCP)
        let kp0_x = (ax + r[4] / 192.0) * max_dim - pad_x;
        let kp0_y = (ay + r[5] / 192.0) * max_dim - pad_y;
        let kp2_x = (ax + r[8] / 192.0) * max_dim - pad_x;
        let kp2_y = (ay + r[9] / 192.0) * max_dim - pad_y;

        let angle = (kp2_y - kp0_y).atan2(kp2_x - kp0_x);
        let rotation = std::f32::consts::FRAC_PI_2 + angle;

        let cx_px = cx_sq * max_dim - pad_x;
        let cy_px = cy_sq * max_dim - pad_y;
        let box_size = bw_sq.max(bh_sq) * max_dim;

        // Shift center toward fingers along hand orientation and enlarge by 2.6x
        let shift = -0.5 * box_size;
        let roi_cx = cx_px + shift * angle.cos();
        let roi_cy = cy_px + shift * angle.sin();
        let roi_size = (box_size * 2.6).max(64.0);

        Some(HandRoi {
            cx: roi_cx,
            cy: roi_cy,
            size: roi_size,
            rotation,
        })
    }

    fn infer_landmarks(&mut self, rgb: &RgbImage, roi: HandRoi) -> Option<Vec<Landmark>> {
        let lm_session = self.landmark_session.as_mut()?;
        let w = rgb.width() as f32;
        let h = rgb.height() as f32;

        // Sample rotated 224x224 crop centered at (roi.cx, roi.cy)
        let mut input = vec![0.0f32; 224 * 224 * 3];
        let cos_r = roi.rotation.cos();
        let sin_r = roi.rotation.sin();
        let half = 112.0f32;
        let scale = roi.size / 224.0;

        for y in 0..224 {
            let dy = (y as f32 - half) * scale;
            for x in 0..224 {
                let dx = (x as f32 - half) * scale;
                let sx = roi.cx + dx * cos_r - dy * sin_r;
                let sy = roi.cy + dx * sin_r + dy * cos_r;
                let px = sample_rgb_bilinear(rgb, sx, sy);
                let base = (y * 224 + x) * 3;
                input[base] = px[0];
                input[base + 1] = px[1];
                input[base + 2] = px[2];
            }
        }

        let tensor =
            ort::value::TensorRef::from_array_view(([1usize, 224, 224, 3], input.as_slice()))
                .ok()?;
        let outputs = lm_session.run(ort::inputs![tensor]).ok()?;
        let (_shape, slice) = outputs[0].try_extract_tensor::<f32>().ok()?;
        if slice.len() < 63 {
            return None;
        }

        if outputs.len() > 1 {
            if let Ok((_s_shape, s_slice)) = outputs[1].try_extract_tensor::<f32>() {
                if let Some(&raw_score) = s_slice.first() {
                    let score = if raw_score < 0.0 || raw_score > 1.0 {
                        sigmoid(raw_score)
                    } else {
                        raw_score
                    };
                    if score < 0.5 {
                        return None;
                    }
                }
            }
        }

        let mut lms = Vec::with_capacity(21);
        for i in 0..21 {
            let dx = (slice[i * 3] - half) * scale;
            let dy = (slice[i * 3 + 1] - half) * scale;
            let ix = roi.cx + dx * cos_r - dy * sin_r;
            let iy = roi.cy + dx * sin_r + dy * cos_r;
            let iz = slice[i * 3 + 2] * scale / w.max(h);
            lms.push([ix / w, iy / h, iz]);
        }

        Some(lms)
    }
}

fn roi_from_landmarks(lms: &[Landmark], w: f32, h: f32) -> HandRoi {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for lm in lms {
        let px = lm[0] * w;
        let py = lm[1] * h;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let wx = lms[WRIST][0] * w;
    let wy = lms[WRIST][1] * h;
    let mx = lms[MIDDLE_MCP][0] * w;
    let my = lms[MIDDLE_MCP][1] * h;
    let angle = (my - wy).atan2(mx - wx);
    let rotation = std::f32::consts::FRAC_PI_2 + angle;
    let size = ((max_x - min_x).max(max_y - min_y) * 2.0).max(64.0);
    HandRoi {
        cx: 0.5 * (min_x + max_x),
        cy: 0.5 * (min_y + max_y),
        size,
        rotation,
    }
}

#[inline]
fn sample_rgb_bilinear(rgb: &RgbImage, x: f32, y: f32) -> [f32; 3] {
    let w = rgb.width() as i32;
    let h = rgb.height() as i32;
    if x < 0.0 || y < 0.0 || x >= (w - 1) as f32 || y >= (h - 1) as f32 {
        return [0.0, 0.0, 0.0];
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = rgb.get_pixel(x0, y0).0;
    let p10 = rgb.get_pixel(x0 + 1, y0).0;
    let p01 = rgb.get_pixel(x0, y0 + 1).0;
    let p11 = rgb.get_pixel(x0 + 1, y0 + 1).0;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
        let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
        out[c] = (top * (1.0 - fy) + bot * fy) / 255.0;
    }
    out
}

fn decode_frame(buf: &[u8], width: u32, height: u32, fourcc: FourCC) -> Option<RgbImage> {
    if &fourcc.repr == b"MJPG" || &fourcc.repr == b"JPEG" {
        return image::load_from_memory(buf).ok().map(|img| img.to_rgb8());
    }

    if &fourcc.repr == b"RGB3" {
        return RgbImage::from_raw(width, height, buf.to_vec());
    }

    if &fourcc.repr == b"BGR3" {
        let mut out = RgbImage::new(width, height);
        for (dst, src) in out.as_mut().chunks_exact_mut(3).zip(buf.chunks_exact(3)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        return Some(out);
    }

    if &fourcc.repr == b"YU12" || &fourcc.repr == b"I420" {
        let w = width as usize;
        let h = height as usize;
        let y_len = w * h;
        let uv_len = (w / 2) * (h / 2);
        if buf.len() < y_len + 2 * uv_len {
            return None;
        }
        let y_plane = &buf[..y_len];
        let u_plane = &buf[y_len..y_len + uv_len];
        let v_plane = &buf[y_len + uv_len..y_len + 2 * uv_len];
        let mut out = RgbImage::new(width, height);
        let pixels = out.as_mut();
        for py in 0..h {
            for px in 0..w {
                let y = y_plane[py * w + px] as f32;
                let uv_idx = (py / 2) * (w / 2) + (px / 2);
                let u = u_plane[uv_idx] as f32 - 128.0;
                let v = v_plane[uv_idx] as f32 - 128.0;
                let (r, g, b) = yuv_to_rgb(y, u, v);
                let base = (py * w + px) * 3;
                pixels[base] = r;
                pixels[base + 1] = g;
                pixels[base + 2] = b;
            }
        }
        return Some(out);
    }

    if &fourcc.repr == b"YUYV" {
        let mut out = RgbImage::new(width, height);
        let pixels = out.as_mut();
        let pairs = buf.chunks_exact(4);
        for (idx, chunk) in pairs.enumerate() {
            let base = idx * 6;
            if base + 5 >= pixels.len() {
                break;
            }
            let (y0, u, y1, v) = (
                chunk[0] as f32,
                chunk[1] as f32 - 128.0,
                chunk[2] as f32,
                chunk[3] as f32 - 128.0,
            );
            let (r0, g0, b0) = yuv_to_rgb(y0, u, v);
            let (r1, g1, b1) = yuv_to_rgb(y1, u, v);
            pixels[base] = r0;
            pixels[base + 1] = g0;
            pixels[base + 2] = b0;
            pixels[base + 3] = r1;
            pixels[base + 4] = g1;
            pixels[base + 5] = b1;
        }
        return Some(out);
    }

    None
}

#[inline]
fn yuv_to_rgb(y: f32, u: f32, v: f32) -> (u8, u8, u8) {
    let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
    let g = (y - 0.344_136 * u - 0.714_136 * v).clamp(0.0, 255.0) as u8;
    let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
    (r, g, b)
}
