use std::f64::consts::PI;

fn smoothing_factor(dt: f64, cutoff: f64) -> f64 {
    let r = 2.0 * PI * cutoff * dt;
    r / (r + 1.0)
}

#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    x_prev: Option<f64>,
    dx_prev: f64,
    t_prev: Option<f64>,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
            t_prev: None,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = None;
    }

    pub fn filter(&mut self, x: f64, t: f64) -> f64 {
        let (Some(t_prev), Some(x_prev)) = (self.t_prev, self.x_prev) else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            self.t_prev = Some(t);
            return x;
        };

        let dt = (t - t_prev).max(1e-6);
        let a_d = smoothing_factor(dt, self.d_cutoff);
        let dx = (x - x_prev) / dt;
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;

        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = smoothing_factor(dt, cutoff);
        let x_hat = a * x + (1.0 - a) * x_prev;

        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        self.t_prev = Some(t);
        x_hat
    }
}

#[derive(Debug, Clone)]
pub struct OneEuroFilter2D {
    fx: OneEuroFilter,
    fy: OneEuroFilter,
}

impl OneEuroFilter2D {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            fx: OneEuroFilter::new(min_cutoff, beta, d_cutoff),
            fy: OneEuroFilter::new(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn reset(&mut self) {
        self.fx.reset();
        self.fy.reset();
    }

    pub fn filter(&mut self, x: f64, y: f64, t: f64) -> (f64, f64) {
        (self.fx.filter(x, t), self.fy.filter(y, t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooths_jitter_at_rest() {
        let mut flt = OneEuroFilter::new(1.0, 0.05, 1.0);
        let mut outputs = Vec::new();
        for i in 0..20 {
            let noisy = 0.5 + if i % 2 == 0 { 0.01 } else { -0.01 };
            outputs.push(flt.filter(noisy, (i as f64) * 0.033));
        }
        let tail = &outputs[5..];
        let max_v = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_v = tail.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(max_v - min_v < 0.012);
    }

    #[test]
    fn reset_reinitializes_2d() {
        let mut flt = OneEuroFilter2D::new(1.2, 0.08, 1.0);
        flt.filter(0.1, 0.2, 0.0);
        flt.filter(0.15, 0.25, 0.033);
        flt.reset();
        let (x, y) = flt.filter(0.9, 0.8, 1.0);
        assert!((x - 0.9).abs() < 1e-12);
        assert!((y - 0.8).abs() < 1e-12);
    }
}
