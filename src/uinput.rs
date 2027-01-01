use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{AbsInfo, AbsoluteAxisType, AttributeSet, EventType, InputEvent, Key, RelativeAxisType, UinputAbsSetup};
use std::io;

use crate::gestures::GestureAction;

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
        let mut events = Vec::with_capacity(8);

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

        if action.left_pressed != self.left_down {
            self.left_down = action.left_pressed;
            events.push(InputEvent::new(
                EventType::KEY,
                Key::BTN_LEFT.code(),
                if self.left_down { 1 } else { 0 },
            ));
        }

        if action.right_click {
            events.push(InputEvent::new(EventType::KEY, Key::BTN_RIGHT.code(), 1));
            events.push(InputEvent::new(EventType::KEY, Key::BTN_RIGHT.code(), 0));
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
        Ok(())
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
