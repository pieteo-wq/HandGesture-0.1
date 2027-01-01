use image::{imageops::FilterType, RgbImage};
use std::num::NonZeroU32;
use std::sync::Arc;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::{Event, KeyEvent, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::platform::pump_events::EventLoopExtPumpEvents;
use winit::platform::x11::{EventLoopBuilderExtX11, WindowAttributesExtX11, WindowType};
use winit::window::{Window, WindowAttributes, WindowLevel};

use crate::config::{ActiveBoxConfig, PreviewConfig};
use crate::gestures::{GestureAction, Landmark};

pub struct PreviewWindow {
    active_box: ActiveBoxConfig,
    cfg: PreviewConfig,
    event_loop: EventLoop<()>,
    window: Arc<Window>,
    surface: softbuffer::Surface<Arc<Window>, Arc<Window>>,
    closed: bool,
}

impl PreviewWindow {
    pub fn new(active_box: ActiveBoxConfig, cfg: PreviewConfig) -> Result<Self, String> {
        // Prefer X11/XWayland on GNOME Wayland so set_outer_position and AlwaysOnTop work.
        let event_loop = if std::env::var_os("DISPLAY").is_some() {
            EventLoop::builder()
                .with_x11()
                .build()
                .or_else(|_| EventLoop::new())
        } else {
            EventLoop::new()
        }
        .map_err(|e| format!("Failed to create EventLoop: {e}"))?;

        let mut attrs = WindowAttributes::default()
            .with_title("HandGestures")
            .with_inner_size(LogicalSize::new(cfg.width, cfg.height))
            .with_decorations(!cfg.borderless)
            .with_window_level(if cfg.topmost {
                WindowLevel::AlwaysOnTop
            } else {
                WindowLevel::Normal
            });
        if cfg.borderless {
            attrs = attrs.with_x11_window_type(vec![WindowType::Utility]);
        }

        #[allow(deprecated)]
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("Failed to create preview window: {e}"))?,
        );

        if let Some(monitor) = window.current_monitor() {
            let size = monitor.size();
            let scale = monitor.scale_factor();
            let screen_h = (size.height as f64 / scale) as i32;
            let y = (screen_h - cfg.height as i32 - cfg.margin_y).max(0);
            window.set_outer_position(LogicalPosition::new(cfg.margin_x, y));
        }

        let context = softbuffer::Context::new(window.clone())
            .map_err(|e| format!("Failed to create softbuffer context: {e}"))?;
        let mut surface = softbuffer::Surface::new(&context, window.clone())
            .map_err(|e| format!("Failed to create softbuffer surface: {e}"))?;

        if let (Some(w), Some(h)) = (NonZeroU32::new(cfg.width), NonZeroU32::new(cfg.height)) {
            let _ = surface.resize(w, h);
        }

        Ok(Self {
            active_box,
            cfg,
            event_loop,
            window,
            surface,
            closed: false,
        })
    }

    pub fn screen_size(&self) -> Option<(f32, f32)> {
        let monitor = self.window.current_monitor()?;
        let size = monitor.size();
        let scale = monitor.scale_factor();
        Some((
            (size.width as f64 / scale) as f32,
            (size.height as f64 / scale) as f32,
        ))
    }

    pub fn render(
        &mut self,
        rgb: &RgbImage,
        left_landmarks: Option<&[Landmark]>,
        right_landmarks: Option<&[Landmark]>,
        action: &GestureAction,
    ) -> bool {
        if self.closed {
            return false;
        }

        let w = self.cfg.width;
        let h = self.cfg.height;
        let mut resized = image::imageops::resize(rgb, w, h, FilterType::Triangle);

        // Draw active box border
        let box_color = if action.paused {
            [255, 165, 0]
        } else {
            [0, 220, 120]
        };
        let x1 = ((self.active_box.left * w as f32) as u32).min(w - 1);
        let y1 = ((self.active_box.top * h as f32) as u32).min(h - 1);
        let x2 = ((self.active_box.right * w as f32) as u32).min(w - 1);
        let y2 = ((self.active_box.bottom * h as f32) as u32).min(h - 1);
        draw_rect(&mut resized, x1, y1, x2, y2, box_color);

        // Draw hand landmarks (right = red, left = cyan)
        draw_landmarks(&mut resized, right_landmarks, w, h, [255, 80, 80]);
        draw_landmarks(&mut resized, left_landmarks, w, h, [80, 210, 255]);

        if let Ok(mut buffer) = self.surface.buffer_mut() {
            for (i, px) in resized.pixels().enumerate() {
                if i < buffer.len() {
                    buffer[i] = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
                }
            }
            let _ = buffer.present();
        }

        self.window.request_redraw();
        let closed_flag = &mut self.closed;
        #[allow(deprecated)]
        self.event_loop.pump_events(Some(std::time::Duration::ZERO), |ev, target| {
            target.set_control_flow(ControlFlow::Poll);
            if let Event::WindowEvent { event, .. } = ev {
                match event {
                    WindowEvent::CloseRequested => *closed_flag = true,
                    WindowEvent::KeyboardInput {
                        event:
                            KeyEvent {
                                logical_key: Key::Named(NamedKey::Escape),
                                ..
                            },
                        ..
                    } => *closed_flag = true,
                    WindowEvent::KeyboardInput {
                        event:
                            KeyEvent {
                                logical_key: Key::Character(ref s),
                                ..
                            },
                        ..
                    } if s.eq_ignore_ascii_case("q") => *closed_flag = true,
                    _ => {}
                }
            }
        });

        !self.closed
    }
}

fn draw_landmarks(
    img: &mut RgbImage,
    landmarks: Option<&[Landmark]>,
    w: u32,
    h: u32,
    color: [u8; 3],
) {
    let Some(lms) = landmarks else {
        return;
    };
    let px_color = image::Rgb(color);
    for lm in lms {
        let px = ((lm[0] * w as f32) as i32).clamp(1, w as i32 - 2) as u32;
        let py = ((lm[1] * h as f32) as i32).clamp(1, h as i32 - 2) as u32;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                img.put_pixel((px as i32 + dx) as u32, (py as i32 + dy) as u32, px_color);
            }
        }
    }
}

fn draw_rect(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, color: [u8; 3]) {
    let px = image::Rgb(color);
    for x in x1..=x2 {
        img.put_pixel(x, y1, px);
        img.put_pixel(x, y2, px);
    }
    for y in y1..=y2 {
        img.put_pixel(x1, y, px);
        img.put_pixel(x2, y, px);
    }
}
