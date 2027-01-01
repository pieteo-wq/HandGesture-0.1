use serde_json::json;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::AppConfig;
use crate::gestures::GestureEngine;
use crate::preview::PreviewWindow;
use crate::snap::{spawn_atspi_watcher, SnapSolver, WidgetRect};
use crate::uinput::UInputMouse;
use crate::vision::HandTracker;

pub fn default_socket_path() -> PathBuf {
    if let Some(rt) = env::var_os("XDG_RUNTIME_DIR") {
        PathBuf::from(rt).join("handgestures.sock")
    } else {
        PathBuf::from("/tmp/handgestures.sock")
    }
}

struct SharedState {
    camera_paused: bool,
    last_gesture: &'static str,
    engine: GestureEngine,
}

pub fn run_daemon(cfg: AppConfig, preview_enabled: bool) -> Result<(), String> {
    let stop = Arc::new(AtomicBool::new(false));
    let state = Arc::new(Mutex::new(SharedState {
        camera_paused: cfg.start_paused,
        last_gesture: if cfg.start_paused { "PAUSED" } else { "IDLE" },
        engine: GestureEngine::new(
            cfg.gestures.clone(),
            cfg.active_box.clone(),
            cfg.one_euro.clone(),
            cfg.start_paused,
        ),
    }));

    let sock_path = default_socket_path();
    let _ = fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path)
        .map_err(|e| format!("Failed to bind UNIX socket {}: {e}", sock_path.display()))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to set socket nonblocking: {e}"))?;

    let stop_ipc = Arc::clone(&stop);
    let state_ipc = Arc::clone(&state);
    let sock_cleanup = sock_path.clone();

    let ipc_handle = thread::spawn(move || {
        while !stop_ipc.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let mut buf = [0u8; 256];
                    if let Ok(n) = stream.read(&mut buf) {
                        let cmd = String::from_utf8_lossy(&buf[..n]).trim().to_lowercase();
                        let resp = handle_ipc(&cmd, &state_ipc, &stop_ipc, preview_enabled);
                        let _ = stream.write_all(resp.as_bytes());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(50));
                }
                Err(_) => break,
            }
        }
        let _ = fs::remove_file(&sock_cleanup);
    });

    let mut tracker = HandTracker::new(cfg.camera.clone());
    let mut mouse = UInputMouse::new("HandGestures Virtual Mouse")
        .map_err(|e| format!("Failed to open /dev/uinput: {e}"))?;
    let mut preview = if preview_enabled {
        Some(PreviewWindow::new(cfg.active_box.clone(), cfg.preview.clone())?)
    } else {
        None
    };

    let (snap_widgets, snap_handle) = if cfg.snap.enabled {
        let (w, h) = spawn_atspi_watcher(cfg.snap.refresh_ms, Arc::clone(&stop));
        (w, Some(h))
    } else {
        (Arc::new(std::sync::RwLock::new(Vec::<WidgetRect>::new())), None)
    };
    let (screen_w, screen_h) = preview
        .as_ref()
        .and_then(|p| p.screen_size())
        .unwrap_or((1920.0, 1080.0));
    let mut snap_solver = SnapSolver::new(cfg.snap.clone(), screen_w, screen_h, snap_widgets);

    let start_instant = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        let cam_paused = state.lock().unwrap().camera_paused;
        if cam_paused {
            if tracker.is_open() {
                let _ = mouse.release_buttons();
                tracker.close();
            }
            thread::sleep(Duration::from_millis(100));
            continue;
        }

        if !tracker.is_open() {
            tracker.open()?;
        }

        let Some(frame) = tracker.read() else {
            thread::sleep(Duration::from_millis(15));
            continue;
        };

        let now = start_instant.elapsed().as_secs_f64();
        let mut action = {
            let mut st = state.lock().unwrap();
            let act = st
                .engine
                .process_hands(frame.left.as_deref(), frame.right.as_deref(), now);
            st.last_gesture = act.gesture_name;
            act
        };

        if !action.left_drag_held {
            if let Some(xy) = action.cursor_xy {
                action.cursor_xy = Some(snap_solver.apply(xy));
            }
        } else {
            snap_solver.clear_lock();
        }

        let _ = mouse.apply(&action);

        if let Some(win) = preview.as_mut() {
            if !win.render(
                &frame.rgb,
                frame.left.as_deref(),
                frame.right.as_deref(),
                &action,
            ) {
                stop.store(true, Ordering::Relaxed);
            }
        }
    }

    stop.store(true, Ordering::Relaxed);
    tracker.close();
    let _ = mouse.release_buttons();
    let _ = ipc_handle.join();
    if let Some(h) = snap_handle {
        let _ = h.join();
    }
    Ok(())
}

fn handle_ipc(
    cmd: &str,
    state: &Arc<Mutex<SharedState>>,
    stop: &Arc<AtomicBool>,
    preview: bool,
) -> String {
    let mut st = state.lock().unwrap();
    let mut ok = true;
    let mut err_msg = None;

    match cmd {
        "pause" => {
            st.camera_paused = true;
            st.engine.set_paused(true);
            st.last_gesture = "PAUSED";
        }
        "resume" => {
            st.camera_paused = false;
            st.engine.set_paused(false);
            st.last_gesture = "ACTIVE";
        }
        "toggle" => {
            st.camera_paused = !st.camera_paused;
            let p = st.camera_paused;
            st.engine.set_paused(p);
            st.last_gesture = if p { "PAUSED" } else { "ACTIVE" };
        }
        "stop" => {
            stop.store(true, Ordering::Relaxed);
        }
        "status" => {}
        _ => {
            ok = false;
            err_msg = Some(format!("Unknown command: {cmd}"));
        }
    }

    let payload = if ok {
        json!({
            "ok": true,
            "camera_paused": st.camera_paused,
            "gesture_paused": st.engine.paused,
            "last_gesture": st.last_gesture,
            "preview": preview,
        })
    } else {
        json!({
            "ok": false,
            "error": err_msg,
        })
    };
    format!("{payload}\n")
}

pub fn send_ipc_command(cmd: &str, socket_path: Option<&Path>) -> Result<String, String> {
    let target = socket_path
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let mut stream = UnixStream::connect(&target)
        .map_err(|e| format!("HandGestures service not running ({}): {e}", target.display()))?;
    stream
        .write_all(cmd.as_bytes())
        .map_err(|e| format!("IPC write failed: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("IPC read failed: {e}"))?;
    Ok(resp)
}
