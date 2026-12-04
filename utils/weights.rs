//! Memory-mapped safetensors checkpoint (one file or a directory of shards).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
}

impl DType {
    pub fn size_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// A borrowed view of one tensor's bytes inside the mmap.
#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl Tensor<'_> {
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let d = self.data;
        match self.dtype {
            DType::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            DType::BF16 => d.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
            DType::F16 => d.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        }
    }
}

struct Entry {
    shard: usize,
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Weights {
    shards: Vec<Mmap>,
    table: HashMap<String, Entry>,
}

impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut files: Vec<PathBuf> = if path.is_dir() {
            std::fs::read_dir(path)
                .with_context(|| format!("reading {}", path.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                .collect()
        } else {
            vec![path.to_path_buf()]
        };
        files.sort();
        anyhow::ensure!(!files.is_empty(), "{}: no .safetensors files", path.display());

        let mut shards = Vec::new();
        let mut table = HashMap::new();
        for file in files {
            let f = File::open(&file).with_context(|| format!("opening {}", file.display()))?;
            // SAFETY: the checkpoint must not be modified while mapped.
            let mmap = unsafe { Mmap::map(&f) }?;
            let (header_len, meta) =
                SafeTensors::read_metadata(&mmap).with_context(|| format!("bad safetensors file {}", file.display()))?;
            // file layout: 8-byte header length, JSON header, then data
            let base = 8 + header_len;
            for (name, info) in meta.tensors() {
                let dtype = match info.dtype {
                    Dtype::F32 => DType::F32,
                    Dtype::F16 => DType::F16,
                    Dtype::BF16 => DType::BF16,
                    other => bail!("{name}: unsupported dtype {other:?}"),
                };
                let (start, end) = (base + info.data_offsets.0, base + info.data_offsets.1);
                table.insert(name, Entry { shard: shards.len(), dtype, shape: info.shape.clone(), start, end });
            }
            shards.push(mmap);
        }
        Ok(Self { shards, table })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.table.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let e = self.table.get(name).with_context(|| format!("tensor not found: {name}"))?;
        Ok(Tensor { dtype: e.dtype, shape: &e.shape, data: &self.shards[e.shard][e.start..e.end] })
    }
}
