//! V2 stores a bounded JSON directory followed by dense, little-endian binary tensors.
//! A SHA-256 trailer checks the directory and tensor bytes together.
//! V1 (JSON weights under a SHA-256 prefix) remains readable through its typed streaming parser.
use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    FttsPack, MicrodecoderHotPack, PACK_FORMAT_VERSION, PACK_MAGIC, PackError, PackKey,
    PackedTensor, PersistedKernelPlan, TileLayout,
};

// Fits the talker plus microdecoder Q8 cache. Bounds apply before payload allocation.
const MAX_FILE: u64 = 1 << 30;
const MAX_DIRECTORY: usize = 1 << 20;
const PREFIX: u64 = 20;

fn invalid(message: &str) -> PackError {
    PackError::CorruptHeader(message.into())
}

impl From<io::Error> for PackError {
    fn from(error: io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

struct HashIo<T> {
    inner: T,
    digest: Sha256,
}

impl<T> HashIo<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            digest: Sha256::new(),
        }
    }
}

impl<R: Read> Read for HashIo<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.digest.update(&buf[..n]);
        Ok(n)
    }
}

impl<W: Write> Write for HashIo<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.digest.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[derive(Serialize, Deserialize)]
struct Shape {
    name: String,
    rows: usize,
    cols: usize,
    layout: TileLayout,
}

impl Shape {
    fn data_len(&self) -> Result<usize, PackError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(invalid("zero-sized tensor"));
        }
        let cols = match self.layout {
            TileLayout::TileQ4Packed => self.cols.div_ceil(2),
            TileLayout::Tile4x16Sdot | TileLayout::Tile4x32Vnni => {
                let tile = if self.layout == TileLayout::Tile4x16Sdot {
                    16
                } else {
                    32
                };
                if !self.rows.is_multiple_of(4) || !self.cols.is_multiple_of(tile) {
                    return Err(invalid("tensor shape is incompatible with its tile layout"));
                }
                self.cols
            }
            TileLayout::RowMajor => self.cols,
        };
        self.rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("tensor shape overflow"))
    }

    fn payload_len(&self) -> Result<usize, PackError> {
        let data = self.data_len()?;
        self.rows
            .checked_mul(4)
            .and_then(|n| n.checked_add(data))
            .ok_or_else(|| invalid("tensor payload overflow"))
    }

    fn for_tensor(tensor: &PackedTensor) -> Result<Self, PackError> {
        let shape = Self {
            name: tensor.name.clone(),
            rows: tensor.rows,
            cols: tensor.cols,
            layout: tensor.layout,
        };
        if tensor.data.len() != shape.data_len()? || tensor.scales.len() != shape.rows {
            return Err(invalid(
                "tensor data or scale count does not match its shape",
            ));
        }
        validate_scales(&tensor.scales)?;
        Ok(shape)
    }

    fn read(self, reader: &mut impl Read) -> Result<PackedTensor, PackError> {
        let mut scales = vec![0_f32; self.rows];
        reader.read_exact(bytemuck::cast_slice_mut(&mut scales))?;
        #[cfg(target_endian = "big")]
        for s in &mut scales {
            *s = f32::from_bits(u32::from_le(s.to_bits()));
        }
        validate_scales(&scales)?;
        let mut data = vec![0_i8; self.data_len()?];
        reader.read_exact(bytemuck::cast_slice_mut(&mut data))?;
        Ok(PackedTensor {
            name: self.name,
            rows: self.rows,
            cols: self.cols,
            layout: self.layout,
            scales,
            data,
        })
    }
}

fn validate_scales(scales: &[f32]) -> Result<(), PackError> {
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(invalid("quantization scales must be finite and positive"));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct Directory {
    key: PackKey,
    plan: PersistedKernelPlan,
    footprint_bytes: usize,
    body: Vec<Shape>,
    heads: Vec<Shape>,
    embeddings: Vec<Shape>,
    talker: Vec<Shape>,
}

impl Directory {
    fn for_pack(pack: &FttsPack) -> Result<Self, PackError> {
        let hot = &pack.microdecoder_hot_pack;
        let shapes =
            |ts: &[PackedTensor]| ts.iter().map(Shape::for_tensor).collect::<Result<_, _>>();
        Ok(Self {
            key: pack.key.clone(),
            plan: pack.plan.clone(),
            footprint_bytes: hot.footprint_bytes,
            body: shapes(&hot.body_layers)?,
            heads: shapes(&hot.per_depth_heads)?,
            embeddings: shapes(&hot.per_depth_embeddings)?,
            talker: shapes(&pack.talker_tensors)?,
        })
    }

    fn file_len(&self, directory_len: usize) -> Result<u64, PackError> {
        let base = PREFIX + 32 + directory_len as u64;
        let size = self
            .body
            .iter()
            .chain(&self.heads)
            .chain(&self.embeddings)
            .chain(&self.talker)
            .try_fold(base, |size, shape| {
                size.checked_add(shape.payload_len()? as u64)
                    .ok_or_else(|| invalid("pack length overflow"))
            })?;
        if size > MAX_FILE {
            return Err(invalid("pack exceeds the size limit"));
        }
        Ok(size)
    }
}

pub(super) fn validate(pack: &FttsPack) -> Result<(), PackError> {
    Directory::for_pack(pack)?.file_len(0)?;
    Ok(())
}

pub(super) fn write(pack: &FttsPack, mut writer: impl Write) -> Result<(), PackError> {
    let directory = Directory::for_pack(pack)?;
    let json =
        serde_json::to_vec(&directory).map_err(|e| PackError::CorruptHeader(e.to_string()))?;
    if json.len() > MAX_DIRECTORY {
        return Err(invalid("pack directory exceeds size limit"));
    }
    directory.file_len(json.len())?;
    writer.write_all(PACK_MAGIC)?;
    writer.write_all(&PACK_FORMAT_VERSION.to_le_bytes())?;
    writer.write_all(&(json.len() as u64).to_le_bytes())?;
    let mut writer = HashIo::new(writer);
    writer.write_all(&json)?;
    let hot = &pack.microdecoder_hot_pack;
    for tensor in hot
        .body_layers
        .iter()
        .chain(&hot.per_depth_heads)
        .chain(&hot.per_depth_embeddings)
        .chain(&pack.talker_tensors)
    {
        #[cfg(target_endian = "little")]
        writer.write_all(bytemuck::cast_slice(&tensor.scales))?;
        #[cfg(target_endian = "big")]
        for scale in &tensor.scales {
            writer.write_all(&scale.to_le_bytes())?;
        }
        writer.write_all(bytemuck::cast_slice(&tensor.data))?;
    }
    writer.inner.write_all(&writer.digest.finalize())?;
    Ok(())
}

fn verify_key(key: &PackKey, expected: Option<&PackKey>) -> Result<(), PackError> {
    if let Some(expected) = expected
        && !key.matches(expected)
    {
        return Err(PackError::KeyMismatch {
            expected: expected.compute_cache_key(),
            actual: key.compute_cache_key(),
        });
    }
    Ok(())
}

pub(super) fn read(
    mut reader: impl Read,
    file_len: u64,
    key: Option<&PackKey>,
) -> Result<FttsPack, PackError> {
    if file_len < PREFIX {
        return Err(PackError::TruncatedPayload {
            expected_bytes: PREFIX as usize,
            actual_bytes: file_len as usize,
        });
    }
    if file_len > MAX_FILE {
        return Err(invalid("pack exceeds the size limit"));
    }
    let mut prefix = [0; PREFIX as usize];
    reader.read_exact(&mut prefix)?;
    let magic: [u8; 8] = prefix[..8].try_into().unwrap();
    if &magic != PACK_MAGIC {
        return Err(PackError::BadMagic(magic));
    }
    let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    let length = u64::from_le_bytes(prefix[12..20].try_into().unwrap());
    if version == 1 {
        if length.checked_add(84) != Some(file_len) {
            return Err(invalid("invalid v1 payload length"));
        }
        let mut expected = [0; 64];
        reader.read_exact(&mut expected)?;
        let mut input = HashIo::new(reader.take(length));
        let pack: FttsPack = serde_json::from_reader(io::BufReader::new(&mut input))
            .map_err(|e| PackError::CorruptHeader(e.to_string()))?;
        let actual = format!("{:x}", input.digest.finalize());
        if actual.as_bytes() != expected {
            return Err(PackError::ChecksumMismatch {
                expected: String::from_utf8_lossy(&expected).into_owned(),
                actual,
            });
        }
        validate(&pack)?;
        verify_key(&pack.key, key)?;
        return Ok(pack);
    }
    if version != PACK_FORMAT_VERSION {
        return Err(PackError::UnsupportedVersion(version));
    }
    if length > MAX_DIRECTORY as u64 || PREFIX + length + 32 > file_len {
        return Err(invalid("invalid binary directory length"));
    }
    let mut input = HashIo::new(reader);
    let mut json = vec![0; length as usize];
    input.read_exact(&mut json)?;
    let directory: Directory =
        serde_json::from_slice(&json).map_err(|e| PackError::CorruptHeader(e.to_string()))?;
    if directory.file_len(json.len())? != file_len {
        return Err(invalid("tensor sizes do not match the file length"));
    }
    verify_key(&directory.key, key)?;
    let mut tensors = |shapes: Vec<Shape>| {
        shapes
            .into_iter()
            .map(|s| s.read(&mut input))
            .collect::<Result<Vec<_>, _>>()
    };
    let hot = MicrodecoderHotPack {
        body_layers: tensors(directory.body)?,
        per_depth_heads: tensors(directory.heads)?,
        per_depth_embeddings: tensors(directory.embeddings)?,
        footprint_bytes: directory.footprint_bytes,
    };
    let talker_tensors = tensors(directory.talker)?;
    let mut expected = [0_u8; 32];
    input.inner.read_exact(&mut expected)?;
    let digest = input.digest.finalize();
    if digest[..] != expected {
        return Err(PackError::ChecksumMismatch {
            expected: crate::sha256::to_hex(&expected),
            actual: format!("{digest:x}"),
        });
    }
    Ok(FttsPack {
        key: directory.key,
        plan: directory.plan,
        microdecoder_hot_pack: hot,
        talker_tensors,
    })
}
