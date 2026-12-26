//! Thread-safe, byte-bounded O(1) LRU cache for decoded DICOM slices.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use log::warn;

use crate::domain::{CacheKey, DecodedSlice};

struct Node {
    key: CacheKey,
    value: Arc<DecodedSlice>,
    byte_size: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct LruInner {
    map: HashMap<CacheKey, usize>,
    nodes: Vec<Option<Node>>,
    free_list: Vec<usize>,
    /// Most-recently-used node index.
    head: Option<usize>,
    /// Least-recently-used node index.
    tail: Option<usize>,
    used_bytes: usize,
    max_bytes: usize,
}

impl LruInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            nodes: Vec::new(),
            free_list: Vec::new(),
            head: None,
            tail: None,
            used_bytes: 0,
            max_bytes,
        }
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let node = self.nodes[idx].as_ref().expect("node exists");
            (node.prev, node.next)
        };

        match prev {
            Some(p) => {
                self.nodes[p].as_mut().expect("prev exists").next = next;
            }
            None => self.head = next,
        }

        match next {
            Some(n) => {
                self.nodes[n].as_mut().expect("next exists").prev = prev;
            }
            None => self.tail = prev,
        }

        let node = self.nodes[idx].as_mut().expect("node exists");
        node.prev = None;
        node.next = None;
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        {
            let node = self.nodes[idx].as_mut().expect("node exists");
            node.prev = None;
            node.next = old_head;
        }
        match old_head {
            Some(h) => {
                self.nodes[h].as_mut().expect("head exists").prev = Some(idx);
            }
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    fn remove_idx(&mut self, idx: usize) -> Option<Node> {
        self.detach(idx);
        let node = self.nodes[idx].take()?;
        self.map.remove(&node.key);
        self.used_bytes = self.used_bytes.saturating_sub(node.byte_size);
        self.free_list.push(idx);
        Some(node)
    }

    fn evict_lru(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        self.remove_idx(tail_idx).is_some()
    }

    fn alloc_node(&mut self, node: Node) -> usize {
        if let Some(slot) = self.free_list.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        }
    }
}

/// Thread-safe byte-bounded LRU cache mapping [`SliceKey`] to `Arc<DecodedSlice>`.
pub struct SliceCache {
    inner: Mutex<LruInner>,
}

impl SliceCache {
    /// Creates a new cache capped at `max_bytes` of decoded pixel data.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(LruInner::new(max_bytes)),
        }
    }

    /// Retrieves a cached slice and marks it as most recently used.
    pub fn get(&self, key: &CacheKey) -> Option<Arc<DecodedSlice>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let idx = *inner.map.get(key)?;
        inner.detach(idx);
        inner.push_front(idx);
        inner.nodes[idx].as_ref().map(|n| Arc::clone(&n.value))
    }

    /// Inserts or replaces a slice, evicting least-recently-used entries until
    /// `used_bytes + slice.byte_size() <= max_bytes`.
    ///
    /// If a single slice exceeds `max_bytes`, any previous entry for `key` is removed
    /// and the oversized slice is skipped cleanly without panicking or looping.
    pub fn insert(&self, key: CacheKey, slice: Arc<DecodedSlice>) {
        let size = slice.byte_size();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());

        if let Some(existing_idx) = inner.map.get(&key).copied() {
            inner.remove_idx(existing_idx);
        }

        if size > inner.max_bytes {
            warn!(
                "SliceCache: skipping oversized slice ({} bytes > max {} bytes)",
                size, inner.max_bytes
            );
            return;
        }

        while inner.used_bytes.saturating_add(size) > inner.max_bytes {
            if !inner.evict_lru() {
                break;
            }
        }

        let node = Node {
            key: key.clone(),
            value: slice,
            byte_size: size,
            prev: None,
            next: None,
        };
        let idx = inner.alloc_node(node);
        inner.map.insert(key, idx);
        inner.push_front(idx);
        inner.used_bytes += size;
    }

    /// Returns `true` if `key` is currently resident (does not change LRU order).
    #[allow(dead_code)]
    pub fn contains(&self, key: &CacheKey) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.contains_key(key)
    }

    /// Number of cached slices.
    pub fn len(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.len()
    }

    /// Returns `true` when the cache holds no slices.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current resident pixel memory in bytes.
    pub fn used_bytes(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.used_bytes
    }

    /// Configured maximum capacity in bytes.
    #[allow(dead_code)]
    pub fn max_bytes(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.max_bytes
    }

    /// Drops all cached slices and resets `used_bytes` to zero.
    #[allow(dead_code)]
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.clear();
        inner.nodes.clear();
        inner.free_list.clear();
        inner.head = None;
        inner.tail = None;
        inner.used_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SliceKey;

    fn make_slice(num_f32: usize, marker: f32) -> Arc<DecodedSlice> {
        Arc::new(DecodedSlice {
            width: num_f32 as u32,
            height: 1,
            pixels: Arc::from(vec![marker; num_f32]),
            min_val: marker,
            max_val: marker,
            default_window_width: 1.0,
            default_window_level: marker,
            invert_monochrome: false,
            modality: "CT".to_string(),
            instance_number: marker as i32,
            slice_location: None,
            pixel_spacing: None,
        })
    }

    #[test]
    fn evicts_least_recently_used_entry() {
        // Each slice with 10 f32s = 40 bytes. Max = 100 bytes (fits 2 slices).
        let cache = SliceCache::new(100);
        let k0 = SliceKey::new("S1", 0);
        let k1 = SliceKey::new("S1", 1);
        let k2 = SliceKey::new("S1", 2);

        cache.insert(k0.clone(), make_slice(10, 0.0));
        cache.insert(k1.clone(), make_slice(10, 1.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 80);

        // Touch k0 so k1 becomes the least recently used.
        assert_eq!(cache.get(&k0).unwrap().pixels[0], 0.0);

        cache.insert(k2.clone(), make_slice(10, 2.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 80);
        assert!(cache.contains(&k0));
        assert!(!cache.contains(&k1));
        assert!(cache.contains(&k2));
    }

    #[test]
    fn overwrite_updates_byte_accounting_accurately() {
        let cache = SliceCache::new(120);
        let k0 = SliceKey::new("S1", 0);
        let k1 = SliceKey::new("S1", 1);

        cache.insert(k0.clone(), make_slice(10, 1.0)); // 40 bytes
        cache.insert(k1.clone(), make_slice(10, 2.0)); // 40 bytes
        assert_eq!(cache.used_bytes(), 80);

        // Replace k0 with an 80-byte slice -> 40 (k1) + 80 (new k0) == 120, both fit.
        cache.insert(k0.clone(), make_slice(20, 9.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.used_bytes(), 120);
        assert_eq!(cache.get(&k0).unwrap().pixels[0], 9.0);
        assert!(cache.contains(&k1));

        // Replace k0 with a 100-byte slice -> 40 (k1) + 100 > 120, must evict k1.
        cache.insert(k0.clone(), make_slice(25, 11.0));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used_bytes(), 100);
        assert_eq!(cache.get(&k0).unwrap().pixels[0], 11.0);
        assert!(!cache.contains(&k1));

        // Shrink k0 to 4 bytes.
        cache.insert(k0.clone(), make_slice(1, 5.0));
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(cache.len(), 1);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.max_bytes(), 120);
    }

    #[test]
    fn handles_oversized_entry_without_panic_or_loop() {
        let cache = SliceCache::new(40);
        let k0 = SliceKey::new("S1", 0);
        let big = SliceKey::new("S1", 99);

        cache.insert(k0.clone(), make_slice(5, 1.0)); // 20 bytes
        assert_eq!(cache.used_bytes(), 20);

        // 100 bytes > 40 max_bytes -> skipped cleanly, k0 retained.
        cache.insert(big.clone(), make_slice(25, 99.0));
        assert!(!cache.contains(&big));
        assert!(cache.contains(&k0));
        assert_eq!(cache.used_bytes(), 20);

        // Overwriting existing key with oversized value removes the old entry cleanly.
        cache.insert(k0.clone(), make_slice(25, 100.0));
        assert!(!cache.contains(&k0));
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.is_empty());

        // Zero-capacity cache skips non-empty slices safely.
        let zero = SliceCache::new(0);
        zero.insert(k0, make_slice(1, 0.0));
        assert!(zero.is_empty());
        assert_eq!(zero.used_bytes(), 0);
    }
}
