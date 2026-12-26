//! CTA assignment shared by the recorded reader and the host launch plan.
//! An occupied split is never removed, including each row's causal tail.
const LAST: u32 = 84;
pub(crate) const SLOTS: u32 = LAST + 1;

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    boundary: u32,
    rows: u32,
}

#[cfg(any(test, target_arch = "nvptx64"))]
pub(crate) struct Task {
    pub(crate) split: u32,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

impl Grid {
    /// All rows must have 85 active slots, including the earliest endpoint.
    /// Shorter prefixes need the neutral partial writes of the full grid.
    #[inline(always)]
    pub(crate) fn for_interval(past: u32, rows: u32, slots: u32) -> Option<Self> {
        if slots != SLOTS || past < LAST * 32 || !(2..=5).contains(&rows) {
            return None;
        }
        Some(Self {
            boundary: rows.min(32 - past % 32),
            rows,
        })
    }

    #[inline(always)]
    pub(crate) fn grouped_tasks(self) -> u32 {
        if self.boundary < self.rows {
            2 * SLOTS
        } else {
            SLOTS
        }
    }

    /// All rows in a task have a live key on their common terminal tile.
    /// Each row has a different causal endpoint inside that tile.
    #[inline(always)]
    #[cfg(any(test, target_arch = "nvptx64"))]
    pub(crate) fn grouped_task(self, y: u32) -> Option<Task> {
        if y >= self.grouped_tasks() {
            return None;
        }
        Some(if y < SLOTS {
            Task {
                split: y,
                first: 0,
                count: self.boundary,
            }
        } else {
            Task {
                split: y - SLOTS,
                first: self.boundary,
                count: self.rows - self.boundary,
            }
        })
    }
}
