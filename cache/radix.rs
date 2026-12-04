use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::cache::{PAGE_SIZE, SlotId};
use crate::engine::request::CacheHandle;
use crate::engine::scheduler::{InsertResult, PrefixCache};


type NodeId = usize;
const ROOT: NodeId = 0;
const P: usize = PAGE_SIZE;

// Page-aligned radix tree: every node's key is a whole number of pages, a node's
// children are keyed by their first PAGE (not first token), and splits only
// happen at page boundaries. So a shared prefix is always whole pages, and two
// requests never share a half-written page.

#[derive(Debug, Default)]
struct Node {
    parent: NodeId,
    children: HashMap<Vec<u32>, NodeId>, // first page of the child's key -> child
    key: Vec<u32>,
    value: Vec<SlotId>,
    depth: usize,
    lock_ref: usize,
    last_access: u64,
}

pub struct RadixCache {
    nodes: Vec<Node>,
    free_ids: Vec<NodeId>,
    tick: u64,
    evictable: usize,
    protected: usize,
}

impl Default for RadixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixCache {
    pub fn new() -> Self {
        let root = Node {
            lock_ref: 1,
            ..Node::default()
        };
        Self {
            nodes: vec![root],
            free_ids: Vec::new(),
            tick: 0,
            evictable: 0,
            protected: 0,
        }
    }

    fn touch(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn new_node(&mut self, node: Node) -> NodeId {
        match self.free_ids.pop() {
            Some(id) => {
                self.nodes[id] = node;
                id
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        }
    }

    fn split(&mut self, id: NodeId, at: usize) -> NodeId {
        let n = &mut self.nodes[id];
        let key_head: Vec<u32> = n.key.drain(..at).collect();
        let value_head: Vec<SlotId> = n.value.drain(..at).collect();
        let head = Node {
            parent: n.parent,
            children: HashMap::from([(n.key[..P].to_vec(), id)]),
            depth: n.depth - n.key.len(),
            lock_ref: n.lock_ref,
            last_access: n.last_access,
            key: key_head,
            value: value_head,
        };
        let (parent, first) = (head.parent, head.key[..P].to_vec());
        let mid = self.new_node(head);
        self.nodes[id].parent = mid;
        self.nodes[parent].children.insert(first, mid);
        mid
    }

    //walking down untill token match.
    fn walk(&mut self, tokens: &[u32], ts: u64) -> (NodeId, usize) {
      let mut cur = ROOT;
      let mut i = 0;
      self.nodes[ROOT].last_access = ts;
      while i + P <= tokens.len() {
        let Some(&child) = self.nodes[cur].children.get(&tokens[i..i + P]) else {break;};
        // whole pages only (>= 1: the first page matched)
        let common = common_prefix(&self.nodes[child].key, &tokens[i..]) / P * P;
        let child = if common < self.nodes[child].key.len() {
            self.split(child, common)
        }
        else {
            child
        };
        self.nodes[child].last_access = ts;
        cur = child;
        i += common;
      }
    (cur, i)
    }

    fn handle(&self, id: NodeId) -> CacheHandle {
        CacheHandle {id: id as u64, cached_len: self.nodes[id].depth}
    }

    pub fn check(&self) -> Result<(), String> {
       let (mut ev, mut pr) = (0, 0);
       for (id, n) in self.nodes.iter().enumerate() {
        if id == ROOT || n.key.is_empty() {
            continue;
        }
        if n.key.len() % P != 0 {
            return Err(format!("node {id}: key is not whole pages"));
        }
        if n.key.len() != n.value.len() {
            return Err(format!("node {id}: key/value length mismatch"));
        }
        if n.depth != self.nodes[n.parent].depth + n.key.len() {
            return Err(format!("node {id}: bad depth"));
        }
        if n.lock_ref == 0 { ev += n.key.len() } else { pr += n.key.len()}
       }
       if (ev, pr) != (self.evictable, self.protected) {
        return Err(format!(
            "size mismatch: counted ({ev}, {pr}) vs tracked ({}, {})",
                self.evictable, self.protected
        ));
       }
       Ok(())
    }
}

impl PrefixCache for RadixCache {
    fn match_prefix(&mut self, tokens: &[u32]) -> CacheHandle {
        let ts = self.touch();
        let(id, _) = self.walk(tokens, ts);
        self.handle(id)
    }
    fn lock(&mut self, handle: CacheHandle) {
        let mut id = handle.id as usize;
        while id != ROOT {
            let n = &mut self.nodes[id];
            if n.lock_ref == 0 {
                self.evictable -= n.key.len();
                self.protected += n.key.len();
            }
            n.lock_ref += 1;
            id = n.parent;
        }
    }

    fn unlock(&mut self, handle: CacheHandle) {
        let mut id = handle.id as usize;
        while id != ROOT {
            let n = &mut self.nodes[id];
            assert!(n.lock_ref > 0, "unlock of unlocked node {id}");
            n.lock_ref -= 1;
            if n.lock_ref == 0 {
                self.evictable += n.key.len();
                self.protected -= n.key.len();
            }
            id = n.parent;
        }
    }

    fn insert_prefix(&mut self, tokens: &[u32], slots: &[SlotId]) -> InsertResult {
        assert_eq!(tokens.len(), slots.len(), "insert_prefix: tokens/slots mismatch");
        assert!(tokens.len() % P == 0, "insert_prefix: {} tokens is not whole pages", tokens.len());
        let ts = self.touch();
        let (cur, matched) = self.walk(tokens, ts);
        let id = if matched < tokens.len() {
            let leaf = Node {
                parent: cur,
                children: HashMap::new(),
                key: tokens[matched..].to_vec(),
                value: slots[matched..].to_vec(),
                depth: tokens.len(),
                lock_ref: 0,
                last_access: ts,
            };
            self.evictable += tokens.len() - matched;
            let leaf_id = self.new_node(leaf);
            self.nodes[cur].children.insert(tokens[matched..matched + P].to_vec(), leaf_id);
            leaf_id
        } else {
            cur
        };
        InsertResult { already_cached: matched, handle: self.handle(id)}
    }

    fn slots(&self, handle: CacheHandle) -> Vec<SlotId> {
        let mut chain = Vec::new();
        let mut id = handle.id as usize;
        while id != ROOT {
            chain.push(id);
            id = self.nodes[id].parent;
        }
        let mut out = Vec::with_capacity(handle.cached_len);
        for &id in chain.iter().rev() {
            out.extend_from_slice(&self.nodes[id].value);
        }
        debug_assert_eq!(out.len(), handle.cached_len, "stale cache handle");
        out
    }

    //LRU eviction
    fn evict(&mut self, n_tokens: usize) -> Vec<SlotId> {
      let mut heap: BinaryHeap<Reverse<(u64, NodeId)>> = self.nodes.iter().enumerate().filter(|(id, n)| {
        *id != ROOT && !n.key.is_empty() && n.children.is_empty() && n.lock_ref == 0
      }).map(|(id, n)| Reverse((n.last_access, id))).collect();

      let mut out = Vec::new();
      while out.len() < n_tokens {
        let Some(Reverse((_, id))) = heap.pop() else {break };
        let node = std::mem::take(&mut self.nodes[id]);
        let parent = node.parent;
        self.evictable -= node.key.len();
        self.nodes[parent].children.remove(&node.key[..P]);
        out.extend(node.value);
        self.free_ids.push(id);

        let p = &self.nodes[parent];
        if parent != ROOT && p.children.is_empty() && p.lock_ref == 0 {
            heap.push(Reverse((p.last_access, parent)));
        }
      }
      out
    }

    fn evictable_size(&self) -> usize {
        self.evictable
    }

    fn total_size(&self) -> usize {
        self.evictable + self.protected
    }

    fn check(&self) -> Result<(), String> {
        RadixCache::check(self)
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

