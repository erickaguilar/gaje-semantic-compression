// =============================================================================
// reader — GGUFReader: apertura, parseo de metadatos/tensores y lectura
// =============================================================================
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read};

use crate::io::gguf::types::{GGMLType, GGUFTensorInfo, GGUFValue};

pub enum GGUFStorage {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for GGUFStorage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            GGUFStorage::Mmap(m) => m,
            GGUFStorage::Owned(v) => v,
        }
    }
}

pub struct GGUFReader {
    pub metadata: HashMap<String, GGUFValue>,
    pub tensors: HashMap<String, GGUFTensorInfo>,
    storage: GGUFStorage,
    data_offset: u64,
}

impl GGUFReader {
    pub fn open(path: &str) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let (metadata, tensors, data_offset) = Self::parse_header(&mmap)?;
        Ok(GGUFReader {
            metadata,
            tensors,
            storage: GGUFStorage::Mmap(mmap),
            data_offset,
        })
    }

    /// Abre un GGUF desde un buffer en memoria (útil para pruebas y roundtrips).
    pub fn open_from_bytes(bytes: &[u8]) -> std::io::Result<Self> {
        let (metadata, tensors, data_offset) = Self::parse_header(bytes)?;
        Ok(GGUFReader {
            metadata,
            tensors,
            storage: GGUFStorage::Owned(bytes.to_vec()),
            data_offset,
        })
    }

    fn parse_header(
        bytes: &[u8],
    ) -> std::io::Result<(
        HashMap<String, GGUFValue>,
        HashMap<String, GGUFTensorInfo>,
        u64,
    )> {
        let mut reader = Cursor::new(bytes);

        // 1. Magic
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Not a GGUF file",
            ));
        }

        // 2. Version
        let version = Self::read_u32(&mut reader)?;
        if version != 2 && version != 3 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported GGUF version: {}", version),
            ));
        }

        // 3. Counts
        let tensor_count = Self::read_u64(&mut reader)?;
        let metadata_kv_count = Self::read_u64(&mut reader)?;

        // 4. Metadata
        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = Self::read_string(&mut reader)?;
            let val_type = Self::read_u32(&mut reader)?;
            let value = Self::read_value(&mut reader, val_type)?;
            metadata.insert(key, value);
        }

        // 5. Tensor Infos
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = Self::read_string(&mut reader)?;
            let n_dims = Self::read_u32(&mut reader)?;
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                shape.push(Self::read_u64(&mut reader)?);
            }
            let tensor_type_id = Self::read_u32(&mut reader)?;
            let tensor_type = match tensor_type_id {
                0 => GGMLType::F32,
                1 => GGMLType::F16,
                2 => GGMLType::Q4_0,
                3 => GGMLType::Q4_1,
                6 => GGMLType::Q5_0,
                7 => GGMLType::Q5_1,
                8 => GGMLType::Q8_0,
                9 => GGMLType::Q8_1,
                10 => GGMLType::Q2_K,
                11 => GGMLType::Q3_K,
                12 => GGMLType::Q4_K,
                13 => GGMLType::Q5_K,
                14 => GGMLType::Q6_K,
                15 => GGMLType::Q8_K,
                30 => GGMLType::BF16,
                35 => GGMLType::TQ2_0,
                36 => GGMLType::I2_S,
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Unsupported tensor type: {}", tensor_type_id),
                    ))
                }
            };
            let offset = Self::read_u64(&mut reader)?;

            tensors.insert(
                name.clone(),
                GGUFTensorInfo {
                    name,
                    n_dims,
                    shape,
                    tensor_type,
                    offset,
                },
            );
        }

        let current_pos = reader.position();
        // GGUF alignment (usually 32 bytes)
        let alignment = if let Some(GGUFValue::Uint32(a)) = metadata.get("general.alignment") {
            *a as u64
        } else {
            32u64
        };

        let data_offset = (current_pos + alignment - 1) / alignment * alignment;

        Ok((metadata, tensors, data_offset))
    }

    pub fn get_tensor_data(&self, name: &str) -> std::io::Result<&[u8]> {
        let info = self.tensors.get(name).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Tensor not found: {}", name),
            )
        })?;

        let size = tensor_size_bytes(info);
        let start = (self.data_offset + info.offset) as usize;
        let end = start + size;

        if end > self.storage.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Tensor offset out of bounds",
            ));
        }

        Ok(&self.storage[start..end])
    }

    #[allow(dead_code)]
    fn get_tensor_size_bytes(&self, info: &GGUFTensorInfo) -> usize {
        tensor_size_bytes(info)
    }

    // Helper functions for reading binary types
    fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_string<R: Read>(r: &mut R) -> std::io::Result<String> {
        let len = Self::read_u64(r)?;
        let mut buf = vec![0u8; len as usize];
        r.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    fn read_value<R: Read>(r: &mut R, val_type: u32) -> std::io::Result<GGUFValue> {
        match val_type {
            0 => {
                // Uint8
                let mut buf = [0u8; 1];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Uint8(buf[0]))
            }
            1 => {
                // Int8
                let mut buf = [0u8; 1];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Int8(buf[0] as i8))
            }
            2 => {
                // Uint16
                let mut buf = [0u8; 2];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Uint16(u16::from_le_bytes(buf)))
            }
            3 => {
                // Int16
                let mut buf = [0u8; 2];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Int16(i16::from_le_bytes(buf)))
            }
            4 => Ok(GGUFValue::Uint32(Self::read_u32(r)?)),
            5 => {
                // Int32
                let mut buf = [0u8; 4];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Int32(i32::from_le_bytes(buf)))
            }
            6 => {
                // Float32
                let mut buf = [0u8; 4];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Float32(f32::from_le_bytes(buf)))
            }
            7 => {
                // Bool
                let mut buf = [0u8; 1];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Bool(buf[0] != 0))
            }
            8 => Ok(GGUFValue::String(Self::read_string(r)?)),
            9 => {
                // Array
                let item_type = Self::read_u32(r)?;
                let len = Self::read_u64(r)?;
                let mut items = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    items.push(Self::read_value(r, item_type)?);
                }
                Ok(GGUFValue::Array(items))
            }
            10 => Ok(GGUFValue::Uint64(Self::read_u64(r)?)),
            11 => Ok(GGUFValue::Int64(Self::read_u64(r)? as i64)),
            12 => {
                // Float64
                let mut buf = [0u8; 8];
                r.read_exact(&mut buf)?;
                Ok(GGUFValue::Float64(f64::from_le_bytes(buf)))
            }
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported metadata value type: {}", val_type),
            )),
        }
    }
}

/// Tamaño en bytes del bloque de datos de un tensor, según su tipo. Compartido
/// entre el reader y el writer (`pub(crate)`) para calcular offsets.
pub(crate) fn tensor_size_bytes(info: &GGUFTensorInfo) -> usize {
    let n_elements: u64 = info.shape.iter().product();
    match info.tensor_type {
        GGMLType::F32 => (n_elements * 4) as usize,
        GGMLType::F16 => (n_elements * 2) as usize,
        GGMLType::Q4_0 => {
            // Q4_0: bloques de 32 elementos. Cada bloque: 1 f16 delta (2 bytes) + 16 bytes nibbles = 18 bytes.
            ((n_elements + 31) / 32 * 18) as usize
        }
        GGMLType::Q4_1 => {
            // Q4_1: bloques de 32 elementos. Cada bloque: 2 f16 (4 bytes) + 16 bytes nibbles = 20 bytes.
            ((n_elements + 31) / 32 * 20) as usize
        }
        GGMLType::Q5_0 => {
            // Q5_0: bloques de 32 elementos = 22 bytes.
            ((n_elements + 31) / 32 * 22) as usize
        }
        GGMLType::Q5_1 => {
            // Q5_1: bloques de 32 elementos = 24 bytes.
            ((n_elements + 31) / 32 * 24) as usize
        }
        GGMLType::Q8_0 => {
            // Q8_0: bloques de 32 elementos. Cada bloque: 1 f16 delta + 32 i8 weights = 34 bytes.
            ((n_elements + 31) / 32 * 34) as usize
        }
        GGMLType::Q8_1 => {
            // Q8_1: bloques de 32 elementos = 36 bytes.
            ((n_elements + 31) / 32 * 36) as usize
        }
        GGMLType::Q4_K => {
            // Q4_K: superbloques de 256 elementos = 144 bytes.
            ((n_elements + 255) / 256 * 144) as usize
        }
        GGMLType::Q5_K => {
            // Q5_K: superbloques de 256 elementos = 176 bytes.
            ((n_elements + 255) / 256 * 176) as usize
        }
        GGMLType::Q6_K => {
            // Q6_K: superbloques de 256 elementos = 210 bytes.
            ((n_elements + 255) / 256 * 210) as usize
        }
        GGMLType::BF16 => (n_elements * 2) as usize,
        GGMLType::TQ2_0 => {
            // TQ2_0: bloques de 256 trits = 64 bytes qs + 2 bytes f16 scale = 66 bytes.
            ((n_elements + 255) / 256 * 66) as usize
        }
        GGMLType::I2_S => {
            // bitnet.cpp I2_S: 2 bits/peso empaquetados + cola de 32 bytes con escala f32.
            ((n_elements + 3) / 4 + 32) as usize
        }
        _ => 0, // Fallback
    }
}
