use std::collections::VecDeque;  

use super::{PAGE_SIZE, SlotId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]  
pub struct KvLayout {
    pub num_layers: usize,  
    pub num_kv_heads: usize,  
    pub head_dim: usize, 
    pub dtype_bytes: usize,  
}

impl KvLayout {
    pub fn bytes_per_slot(&self) -> usize {
        2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes
    }

    pub fn bytes_per_slot_per_layer(&self) -> usize {
        2 * self.num_kv_heads * self.head_dim * self.dtype_bytes
    }

    pub fn slots_for_budget(&self, budget_bytes: usize) -> usize {
        budget_bytes / self.bytes_per_slot().max(1) 
    }
}

/// Hands out KV memory one PAGE at a time. Callers still see token slots
/// (`page * PAGE_SIZE + offset`), because the scheduler, radix tree and page
/// table all work per token. A request's slot list is always made of whole
/// pages in order: positions [k*P, k*P+P) are the P slots of one page.
#[derive(Debug)]
pub struct SlotAllocator {
    free: VecDeque<u32>, // free page ids
    pages: usize,
}

impl SlotAllocator {
    /// `capacity` in tokens; must be a whole number of pages.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity % PAGE_SIZE == 0, "KV capacity {capacity} is not a whole number of pages");
        assert!(capacity <= SlotId::MAX as usize, "too many slots for SlotId");
        let pages = capacity / PAGE_SIZE;
        Self { free: (0..pages as u32).collect(), pages }
    }

    /// Capacity in tokens.
    pub fn capacity(&self) -> usize {
        self.pages * PAGE_SIZE
    }

    /// Free space in tokens (always whole pages).
    pub fn free_len(&self) -> usize {
        self.free.len() * PAGE_SIZE
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// `n` whole pages, as page ids.
    pub fn alloc_pages(&mut self, n: usize) -> Option<Vec<u32>> {
        if n > self.free.len() {
            return None;
        }
        Some(self.free.drain(..n).collect())
    }

    /// Give back the pages behind `slots`. `slots` must start at a page boundary
    /// (it is a page-aligned piece of some request's slot list), so every page in
    /// it shows up exactly once as a slot with offset 0.
    pub fn free(&mut self, slots: &[SlotId]) {
        debug_assert!(slots.first().is_none_or(|&s| s as usize % PAGE_SIZE == 0), "freeing slots that don't start a page");
        for &s in slots.iter().filter(|&&s| s as usize % PAGE_SIZE == 0) {
            debug_assert!((s as usize) < self.capacity());
            self.free.push_back(s / PAGE_SIZE as u32);
        }
        debug_assert!(self.free.len() <= self.pages, "double free of KV pages");
    }
}
