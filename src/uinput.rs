use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{
    AbsInfo, AbsoluteAxisType, AttributeSet, EventType, InputEvent, Key, RelativeAxisType,
    UinputAbsSetup,
};
use std::io;
use std::thread;
use std::time::Duration;

use crate::gestures::{GestureAction, ShortcutAction};

const ABS_MAX: i32 = 65535;

pub struct UInputMouse {
    device: VirtualDevice,
    left_down: bool,
}

impl UInputMouse {
    pub fn new(name: &str) -> io::Result<Self> {
        let mut keys = AttributeSet::<Key>::new();
        keys.insert(Key::BTN_LEFT);
        keys.insert(Key::BTN_RIGHT);
        keys.insert(Key::KEY_LEFTMETA);
        keys.insert(Key::KEY_LEFTCTRL);
        keys.insert(Key::KEY_LEFTALT);
        keys.insert(Key::KEY_LEFT);
        keys.insert(Key::KEY_RIGHT);
        keys.insert(Key::KEY_SYSRQ);

        let mut rels = AttributeSet::<RelativeAxisType>::new();
        rels.insert(RelativeAxisType::REL_WHEEL);
        rels.insert(RelativeAxisType::REL_WHEEL_HI_RES);
        rels.insert(RelativeAxisType::REL_HWHEEL);
        rels.insert(RelativeAxisType::REL_HWHEEL_HI_RES);

        let abs_x = UinputAbsSetup::new(
            AbsoluteAxisType::ABS_X,
            AbsInfo::new(0, 0, ABS_MAX, 0, 0, 0),
        );
        let abs_y = UinputAbsSetup::new(
            AbsoluteAxisType::ABS_Y,
            AbsInfo::new(0, 0, ABS_MAX, 0, 0, 0),
        );

        let device = VirtualDeviceBuilder::new()?
            .name(name)
            .with_keys(&keys)?
            .with_relative_axes(&rels)?
            .with_absolute_axis(&abs_x)?
            .with_absolute_axis(&abs_y)?
            .build()?;

        Ok(Self {
            device,
            left_down: false,
        })
    }

    pub fn apply(&mut self, action: &GestureAction) -> io::Result<()> {
        let mut events = Vec::with_capacity(12);

        if let Some((nx, ny)) = action.cursor_xy {
            let x_val = (nx.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
            let y_val = (ny.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
            events.push(InputEvent::new(
                EventType::ABSOLUTE,
                AbsoluteAxisType::ABS_X.0,
                x_val,
            ));
            events.push(InputEvent::new(
                EventType::ABSOLUTE,
                AbsoluteAxisType::ABS_Y.0,
                y_val,
            ));
        }

        if action.scroll_hi_res != 0 {
            events.push(InputEvent::new(
                EventType::RELATIVE,
                RelativeAxisType::REL_WHEEL_HI_RES.0,
                action.scroll_hi_res,
            ));
        }
        if action.scroll_delta != 0 {
            events.push(InputEvent::new(
                EventType::RELATIVE,
                RelativeAxisType::REL_WHEEL.0,
                action.scroll_delta,
            ));
        }

        if action.hscroll_hi_res != 0 {
            events.push(InputEvent::new(
                EventType::RELATIVE,
                RelativeAxisType::REL_HWHEEL_HI_RES.0,
                action.hscroll_hi_res,
            ));
        }
        if action.hscroll_delta != 0 {
            events.push(InputEvent::new(
                EventType::RELATIVE,
                RelativeAxisType::REL_HWHEEL.0,
                action.hscroll_delta,
            ));
        }

        if !events.is_empty() {
            self.device.emit(&events)?;
        }

        if action.left_click {
            if self.left_down {
                self.left_down = false;
                self.device
                    .emit(&[InputEvent::new(EventType::KEY, Key::BTN_LEFT.code(), 0)])?;
                thread::sleep(Duration::from_millis(8));
            }
            self.tap_key(Key::BTN_LEFT)?;
        } else if action.left_drag_held != self.left_down {
            self.left_down = action.left_drag_held;
            self.device.emit(&[InputEvent::new(
                EventType::KEY,
                Key::BTN_LEFT.code(),
                if self.left_down { 1 } else { 0 },
            )])?;
        }

        if action.right_click {
            self.tap_key(Key::BTN_RIGHT)?;
        }

        if action.zoom_hi_res != 0 || action.zoom_delta != 0 {
            self.device
                .emit(&[InputEvent::new(EventType::KEY, Key::KEY_LEFTCTRL.code(), 1)])?;
            thread::sleep(Duration::from_millis(6));
            let mut z_events = Vec::with_capacity(2);
            if action.zoom_hi_res != 0 {
                z_events.push(InputEvent::new(
                    EventType::RELATIVE,
                    RelativeAxisType::REL_WHEEL_HI_RES.0,
                    action.zoom_hi_res,
                ));
            }
            if action.zoom_delta != 0 {
                z_events.push(InputEvent::new(
                    EventType::RELATIVE,
                    RelativeAxisType::REL_WHEEL.0,
                    action.zoom_delta,
                ));
            }
            if !z_events.is_empty() {
                self.device.emit(&z_events)?;
                thread::sleep(Duration::from_millis(6));
            }
            self.device
                .emit(&[InputEvent::new(EventType::KEY, Key::KEY_LEFTCTRL.code(), 0)])?;
        }

        if let Some(shortcut) = action.shortcut {
            self.emit_shortcut(shortcut)?;
        }

        Ok(())
    }

    fn tap_key(&mut self, key: Key) -> io::Result<()> {
        self.device
            .emit(&[InputEvent::new(EventType::KEY, key.code(), 1)])?;
        thread::sleep(Duration::from_millis(12));
        self.device
            .emit(&[InputEvent::new(EventType::KEY, key.code(), 0)])
    }

    fn emit_shortcut(&mut self, shortcut: ShortcutAction) -> io::Result<()> {
        match shortcut {
            ShortcutAction::GnomeOverview => self.tap_key(Key::KEY_LEFTMETA),
            ShortcutAction::BrowserBack => self.send_combo(&[Key::KEY_LEFTALT], Key::KEY_LEFT),
            ShortcutAction::BrowserForward => self.send_combo(&[Key::KEY_LEFTALT], Key::KEY_RIGHT),
            ShortcutAction::WorkspacePrev => {
                self.send_combo(&[Key::KEY_LEFTCTRL, Key::KEY_LEFTALT], Key::KEY_LEFT)
            }
            ShortcutAction::WorkspaceNext => {
                self.send_combo(&[Key::KEY_LEFTCTRL, Key::KEY_LEFTALT], Key::KEY_RIGHT)
            }
            ShortcutAction::Screenshot => self.tap_key(Key::KEY_SYSRQ),
        }
    }

    fn send_combo(&mut self, mods: &[Key], key: Key) -> io::Result<()> {
        let down_mods: Vec<InputEvent> = mods
            .iter()
            .map(|&m| InputEvent::new(EventType::KEY, m.code(), 1))
            .collect();
        self.device.emit(&down_mods)?;
        thread::sleep(Duration::from_millis(12));
        self.tap_key(key)?;
        thread::sleep(Duration::from_millis(12));
        let up_mods: Vec<InputEvent> = mods
            .iter()
            .rev()
            .map(|&m| InputEvent::new(EventType::KEY, m.code(), 0))
            .collect();
        self.device.emit(&up_mods)
    }

    pub fn release_buttons(&mut self) -> io::Result<()> {
        if self.left_down {
            self.left_down = false;
            self.device
                .emit(&[InputEvent::new(EventType::KEY, Key::BTN_LEFT.code(), 0)])?;
        }
        Ok(())
    }
}
