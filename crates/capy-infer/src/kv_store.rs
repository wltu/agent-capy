use crate::config::{LayerType, MuseGlimmerConfig};
use crate::kv_cache::{FullKvCache, LayerCache, ModelCache, SlidingKvCache};
use anyhow::{Context, Result};
use mlx_rs::{Array, Dtype, ops::indexing::IndexOp};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Plain `Send` host-memory snapshot of contiguous KV tensors ready for pure-Rust safetensors
/// serialization on a background I/O thread (zero cross-thread MLX FFI or Metal stream access).
pub struct PreparedKvTensors {
    tensors: Vec<PreparedTensor>,
}

struct PreparedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<i32>,
    bytes: Vec<u8>,
}

fn safetensors_dtype_str(dtype: Dtype) -> Result<&'static str> {
    match dtype {
        Dtype::Bool => Ok("BOOL"),
        Dtype::Uint8 => Ok("U8"),
        Dtype::Uint16 => Ok("U16"),
        Dtype::Uint32 => Ok("U32"),
        Dtype::Uint64 => Ok("U64"),
        Dtype::Int8 => Ok("I8"),
        Dtype::Int16 => Ok("I16"),
        Dtype::Int32 => Ok("I32"),
        Dtype::Int64 => Ok("I64"),
        Dtype::Float16 => Ok("F16"),
        Dtype::Bfloat16 => Ok("BF16"),
        Dtype::Float32 => Ok("F32"),
        other => anyhow::bail!("unsupported KV tensor dtype for safetensors: {other:?}"),
    }
}

fn write_safetensors_file(
    path: &Path,
    tensors: &[PreparedTensor],
    metadata: &HashMap<String, String>,
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        let sorted_meta: BTreeMap<&str, &str> = metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        for (k, v) in sorted_meta {
            meta_obj.insert(k.to_string(), serde_json::Value::String(v.to_string()));
        }
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(meta_obj),
        );
    }

    let mut offset = 0usize;
    for t in tensors {
        let end = offset + t.bytes.len();
        header_map.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let header_len = header_bytes.len() as u64;

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("creating temp safetensors {}", path.display()))?;
    let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    for t in tensors {
        writer.write_all(&t.bytes)?;
    }
    writer.flush()?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskKvManifest {
    capy_infer_version: String,
    model_hash: String,
    token_ids_hash: String,
    num_tokens: usize,
    sliding_window: usize,
    tokens: Vec<u32>,
}

/// Disk-persisted KV cache store (NG3.7) for instant `--resume`.
///
/// Saves each session as `<session_id>.safetensors` + `<session_id>.meta.json` under
/// `$XDG_CACHE_HOME/capy-infer/kv/`, tagged with `model_hash` and `token_ids_hash`,
/// and enforces `--kv-disk-budget-gb` LRU pruning.
pub struct KvDiskStore {
    dir: PathBuf,
    budget_bytes: usize,
    model_hash: String,
    layer_types: Vec<LayerType>,
    sliding_window: usize,
}

impl KvDiskStore {
    pub fn new(
        dir: impl AsRef<Path>,
        budget_bytes: usize,
        model_hash: String,
        config: &MuseGlimmerConfig,
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        if budget_bytes > 0 {
            if let Ok(meta) = std::fs::symlink_metadata(&dir) {
                anyhow::ensure!(
                    !meta.file_type().is_symlink() && meta.is_dir(),
                    "KV disk cache path {} must be a real directory (not a symlink)",
                    dir.display()
                );
            } else {
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("creating KV disk cache dir {}", dir.display()))?;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
            }
        }
        Ok(Self {
            dir,
            budget_bytes,
            model_hash,
            layer_types: config.layer_types.clone(),
            sliding_window: config.sliding_window,
        })
    }

    /// Compute a stable SHA-256 fingerprint for a model directory (`config.json`,
    /// `tokenizer.json`, shard index, and each weight shard's size, mtime, and safetensors header).
    pub fn compute_model_hash(model_dir: impl AsRef<Path>) -> Result<String> {
        let dir = model_dir.as_ref();
        let mut hasher = Sha256::new();
        for fname in [
            "config.json",
            "tokenizer.json",
            "model.safetensors.index.json",
        ] {
            let p = dir.join(fname);
            if p.exists() {
                hasher.update(fname.as_bytes());
                hasher.update(std::fs::read(&p)?);
            }
        }
        let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        for shard in shards {
            if let Some(name) = shard.file_name().and_then(|n| n.to_str()) {
                hasher.update(name.as_bytes());
            }
            if let Ok(meta) = std::fs::metadata(&shard) {
                hasher.update(meta.len().to_le_bytes());
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                hasher.update(mtime_ns.to_le_bytes());
            }
            // Hash the safetensors JSON header (cheap <1 MiB read) to detect re-quantized/modified weights.
            if let Ok(mut f) = std::fs::File::open(&shard) {
                let mut len_buf = [0u8; 8];
                if f.read_exact(&mut len_buf).is_ok() {
                    hasher.update(len_buf);
                    let hdr_len = (u64::from_le_bytes(len_buf) as usize).min(4 * 1024 * 1024);
                    let mut hdr = vec![0u8; hdr_len];
                    if f.read_exact(&mut hdr).is_ok() {
                        hasher.update(&hdr);
                    }
                }
            }
        }
        Ok(hex_encode(&hasher.finalize()))
    }

    /// Extract, materialize contiguous views on the GPU thread, and copy raw bytes into a plain
    /// `Send` buffer so the background I/O thread writes `.safetensors` with zero MLX FFI calls.
    pub fn prepare_save_tensors(
        &self,
        session_id: &str,
        tokens: &[u32],
        cache: &ModelCache,
    ) -> Result<Option<PreparedKvTensors>> {
        if self.budget_bytes == 0 || tokens.is_empty() || cache.offset() as usize != tokens.len() {
            return Ok(None);
        }

        let mut raw_entries: Vec<(String, &'static str, Vec<i32>, Array)> =
            Vec::with_capacity(cache.layers.len() * 2);
        let mut serialized_bytes = 0usize;
        for (i, lc) in cache.layers.iter().enumerate() {
            let (k, v) = match lc {
                LayerCache::Full(fc) => {
                    if fc.is_empty() {
                        continue;
                    }
                    fc.keys_and_values()?
                }
                LayerCache::Sliding(sc) => {
                    let Some((k, v)) = sc.keys_and_values_temporal()? else {
                        continue;
                    };
                    (k, v)
                }
            };
            for (suffix, arr) in [("k", k), ("v", v)] {
                let dtype_str = safetensors_dtype_str(arr.dtype())?;
                let shape = arr.shape().to_vec();
                let nbytes = arr.nbytes();
                serialized_bytes = serialized_bytes.saturating_add(nbytes);
                let byte_view = arr.contiguous()?.reshape(&[-1])?.view_dtype(Dtype::Uint8)?;
                raw_entries.push((format!("l{i}.{suffix}"), dtype_str, shape, byte_view));
            }
        }
        if serialized_bytes > self.budget_bytes {
            tracing::warn!(
                session_id,
                serialized_bytes,
                budget_bytes = self.budget_bytes,
                "skipping disk KV save: serialized tensors exceed disk budget"
            );
            return Ok(None);
        }
        mlx_rs::transforms::eval(raw_entries.iter().map(|(_, _, _, a)| a))?;

        let mut prepared = Vec::with_capacity(raw_entries.len());
        for (name, dtype, shape, byte_view) in raw_entries {
            prepared.push(PreparedTensor {
                name,
                dtype,
                shape,
                bytes: byte_view.as_slice::<u8>().to_vec(),
            });
        }
        Ok(Some(PreparedKvTensors { tensors: prepared }))
    }

    /// Write already-copied KV tensor buffers + manifest atomically to disk and prune LRU entries.
    /// Pure Rust I/O: completely safe to run on a background thread off `capy-infer-gpu`.
    pub fn write_prepared_tensors(
        &self,
        session_id: &str,
        tokens: &[u32],
        prepared: &PreparedKvTensors,
    ) -> Result<()> {
        let stem = session_file_stem(session_id);
        let nonce = uuid::Uuid::now_v7();
        let st_path = self.dir.join(format!("{stem}.safetensors"));
        let st_tmp = self.dir.join(format!(".{stem}.{nonce}.tmp.safetensors"));
        let meta_path = self.dir.join(format!("{stem}.meta.json"));
        let meta_tmp = self.dir.join(format!(".{stem}.{nonce}.tmp.meta.json"));

        let token_ids_hash = hash_tokens(tokens);
        let mut st_meta: HashMap<String, String> = HashMap::new();
        st_meta.insert("model_hash".into(), self.model_hash.clone());
        st_meta.insert("token_ids_hash".into(), token_ids_hash.clone());
        st_meta.insert("num_tokens".into(), tokens.len().to_string());
        st_meta.insert(
            "capy_infer_version".into(),
            env!("CARGO_PKG_VERSION").into(),
        );

        // Atomic write for both `.safetensors` and `.meta.json` with 0600 permissions.
        if let Err(e) = write_safetensors_file(&st_tmp, &prepared.tensors, &st_meta) {
            let _ = std::fs::remove_file(&st_tmp);
            return Err(e).with_context(|| format!("saving KV safetensors {}", st_tmp.display()));
        }
        if let Err(e) = std::fs::rename(&st_tmp, &st_path) {
            let _ = std::fs::remove_file(&st_tmp);
            return Err(e.into());
        }

        let manifest = DiskKvManifest {
            capy_infer_version: env!("CARGO_PKG_VERSION").to_string(),
            model_hash: self.model_hash.clone(),
            token_ids_hash,
            num_tokens: tokens.len(),
            sliding_window: self.sliding_window,
            tokens: tokens.to_vec(),
        };
        let meta_bytes = serde_json::to_vec(&manifest)?;
        if let Err(e) = write_private_atomic(&meta_tmp, &meta_path, &meta_bytes) {
            let _ = std::fs::remove_file(&meta_tmp);
            return Err(e);
        }

        self.prune_to_budget()?;
        Ok(())
    }

    pub fn save(&self, session_id: &str, tokens: &[u32], cache: &ModelCache) -> Result<()> {
        let Some(tensors) = self.prepare_save_tensors(session_id, tokens, cache)? else {
            return Ok(());
        };
        self.write_prepared_tensors(session_id, tokens, &tensors)
    }

    /// Try restoring a persisted session cache for `prompt_tokens`.
    /// Verifies exact `model_hash`, `token_ids_hash`, tensor shapes, and longest safe prefix match.
    /// Treats corrupt/truncated disk entries as a cache miss (unlinking the corrupt pair) so a
    /// partial write never bricks a session.
    pub fn load(
        &self,
        session_id: &str,
        prompt_tokens: &[u32],
    ) -> Result<Option<(ModelCache, usize)>> {
        if self.budget_bytes == 0 || prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        let stem = session_file_stem(session_id);
        let st_path = self.dir.join(format!("{stem}.safetensors"));
        let meta_path = self.dir.join(format!("{stem}.meta.json"));
        let (Ok(st_lmeta), Ok(meta_lmeta)) = (
            std::fs::symlink_metadata(&st_path),
            std::fs::symlink_metadata(&meta_path),
        ) else {
            return Ok(None);
        };
        if st_lmeta.file_type().is_symlink() || meta_lmeta.file_type().is_symlink() {
            tracing::warn!(session_id, "refusing symlinked disk KV cache files");
            return Ok(None);
        }

        let manifest: DiskKvManifest = match std::fs::read(&meta_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        {
            Some(m) => m,
            None => {
                tracing::warn!(session_id, "removing corrupt disk KV manifest");
                let _ = std::fs::remove_file(&st_path);
                let _ = std::fs::remove_file(&meta_path);
                return Ok(None);
            }
        };
        if manifest.model_hash != self.model_hash
            || manifest.sliding_window != self.sliding_window
            || manifest.num_tokens != manifest.tokens.len()
            || hash_tokens(&manifest.tokens) != manifest.token_ids_hash
        {
            tracing::warn!(session_id, "ignoring stale/mismatched disk KV cache");
            return Ok(None);
        }

        let max_reuse = prompt_tokens.len() - 1;
        let lcp = manifest
            .tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_reuse);
        if lcp == 0 {
            return Ok(None);
        }
        // If rewinding past saved length while saved length > sliding_window, skip safely.
        if lcp < manifest.num_tokens && manifest.num_tokens > self.sliding_window {
            return Ok(None);
        }

        let (mut tensors, st_meta) = match Array::load_safetensors_with_metadata(&st_path) {
            Ok(loaded) => loaded,
            Err(e) => {
                tracing::warn!(session_id, error = %e, "removing corrupt disk KV safetensors");
                let _ = std::fs::remove_file(&st_path);
                let _ = std::fs::remove_file(&meta_path);
                return Ok(None);
            }
        };
        if st_meta.get("model_hash").map(String::as_str) != Some(self.model_hash.as_str())
            || st_meta.get("token_ids_hash").map(String::as_str)
                != Some(manifest.token_ids_hash.as_str())
        {
            return Ok(None);
        }

        let mut layers = Vec::with_capacity(self.layer_types.len());
        for (i, &lt) in self.layer_types.iter().enumerate() {
            let (Some(mut k), Some(mut v)) = (
                tensors.remove(&format!("l{i}.k")),
                tensors.remove(&format!("l{i}.v")),
            ) else {
                return Ok(None);
            };
            let expected_len = match lt {
                LayerType::FullAttention => manifest.num_tokens as i32,
                LayerType::SlidingAttention => manifest.num_tokens.min(self.sliding_window) as i32,
            };
            if k.ndim() != 4
                || v.ndim() != 4
                || k.shape()[2] != expected_len
                || v.shape()[2] != expected_len
            {
                tracing::warn!(
                    session_id,
                    layer = i,
                    "removing disk KV cache with invalid tensor shape"
                );
                let _ = std::fs::remove_file(&st_path);
                let _ = std::fs::remove_file(&meta_path);
                return Ok(None);
            }
            if lcp < manifest.num_tokens {
                let end = lcp as i32;
                k = k.index((.., .., ..end, ..));
                v = v.index((.., .., ..end, ..));
            }
            match lt {
                LayerType::FullAttention => {
                    layers.push(LayerCache::Full(FullKvCache::from_kv(k, v)));
                }
                LayerType::SlidingAttention => {
                    layers.push(LayerCache::Sliding(SlidingKvCache::from_temporal_kv(
                        k,
                        v,
                        lcp as i32,
                        self.sliding_window,
                    )));
                }
            }
        }

        Ok(Some((
            ModelCache {
                layers,
                sliding_window: self.sliding_window as i32,
            },
            lcp,
        )))
    }

    fn prune_to_budget(&self) -> Result<()> {
        let mut entries: Vec<(PathBuf, PathBuf, u64, u64)> = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.ends_with(".meta.json")
                && !name.starts_with('.')
            {
                let stem = name.trim_end_matches(".meta.json");
                if !self.dir.join(format!("{stem}.safetensors")).exists() {
                    let _ = std::fs::remove_file(&path);
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
                continue;
            }
            let meta = entry.metadata()?;
            let meta_path = path.with_extension("meta.json");
            let meta_size = std::fs::metadata(&meta_path).map(|m| m.len()).unwrap_or(0);
            let pair_size = meta.len().saturating_add(meta_size);
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            total_bytes = total_bytes.saturating_add(pair_size);
            entries.push((path, meta_path, pair_size, mtime));
        }

        if total_bytes as usize <= self.budget_bytes {
            return Ok(());
        }
        // Oldest mtime first
        entries.sort_by_key(|(_, _, _, mtime)| *mtime);
        for (st_path, meta_path, pair_size, _) in entries {
            if total_bytes as usize <= self.budget_bytes {
                break;
            }
            let _ = std::fs::remove_file(&st_path);
            let _ = std::fs::remove_file(&meta_path);
            total_bytes = total_bytes.saturating_sub(pair_size);
        }
        Ok(())
    }
}

fn write_private_atomic(tmp_path: &Path, final_path: &Path, bytes: &[u8]) -> Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(tmp_path)
        .with_context(|| format!("creating temp file {}", tmp_path.display()))?;
    f.write_all(bytes)?;
    f.flush()?;
    drop(f);
    std::fs::rename(tmp_path, final_path)?;
    Ok(())
}

fn session_file_stem(id: &str) -> String {
    hex_encode(&Sha256::digest(id.as_bytes()))
}

fn hash_tokens(tokens: &[u32]) -> String {
    let mut hasher = Sha256::new();
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    hex_encode(&hasher.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MuseGlimmer;
    use mlx_rs::{Dtype, ops};

    #[test]
    fn disk_kv_save_restore_matches_cold_greedy_and_rejects_wrong_model_hash() {
        let tmp = tempfile::tempdir().unwrap();
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        // 11 tokens > sliding_window (8) to verify both full + rotating layers round-trip!
        let prompt_t1: Vec<u32> = vec![1, 5, 11, 17, 23, 29, 31, 37, 41, 43, 47];
        let prompt_t2: Vec<u32> = [prompt_t1.as_slice(), &[53, 59]].concat();

        // Cold reference on turn 2
        let mut cold_c = model.make_cache();
        let x_cold: Vec<i32> = prompt_t2.iter().map(|&t| t as i32).collect();
        let cold_logits = model
            .forward(
                &Array::from_slice(&x_cold, &[1, x_cold.len() as i32]),
                &mut cold_c,
            )
            .unwrap();
        cold_logits.eval().unwrap();
        let cold_last = cold_logits.index((0, (prompt_t2.len() - 1) as i32, ..));
        let cold_tok: u32 = ops::indexing::argmax(&cold_last, None).unwrap().item_cast();

        // Save turn 1 to disk
        let store =
            KvDiskStore::new(tmp.path(), 64 * 1024 * 1024, "hash-A".into(), &model.config).unwrap();
        let mut c1 = model.make_cache();
        let x1: Vec<i32> = prompt_t1.iter().map(|&t| t as i32).collect();
        let _ = model
            .forward(&Array::from_slice(&x1, &[1, x1.len() as i32]), &mut c1)
            .unwrap();
        store.save("resume-sess-1", &prompt_t1, &c1).unwrap();

        // Wrong model hash must reject cleanly
        let wrong_store =
            KvDiskStore::new(tmp.path(), 64 * 1024 * 1024, "hash-B".into(), &model.config).unwrap();
        assert!(
            wrong_store
                .load("resume-sess-1", &prompt_t2)
                .unwrap()
                .is_none()
        );

        // Restore with matching hash and prefill only suffix [53, 59]
        let (mut restored, hit) = store
            .load("resume-sess-1", &prompt_t2)
            .unwrap()
            .expect("disk cache hit");
        assert_eq!(hit, prompt_t1.len());
        let suffix: Vec<i32> = prompt_t2[hit..].iter().map(|&t| t as i32).collect();
        let warm_logits = model
            .forward(
                &Array::from_slice(&suffix, &[1, suffix.len() as i32]),
                &mut restored,
            )
            .unwrap();
        warm_logits.eval().unwrap();
        let warm_last = warm_logits.index((0, (suffix.len() - 1) as i32, ..));
        let warm_tok: u32 = ops::indexing::argmax(&warm_last, None).unwrap().item_cast();

        assert_eq!(
            cold_tok, warm_tok,
            "disk-restored greedy output must match cold"
        );
    }

    #[test]
    fn disk_kv_store_prunes_oldest_files_under_disk_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let make = |toks: &[u32]| {
            let mut c = model.make_cache();
            let x: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            let _ = model
                .forward(&Array::from_slice(&x, &[1, x.len() as i32]), &mut c)
                .unwrap();
            c
        };

        let t1 = vec![1, 2, 3, 4];
        let t2 = vec![5, 6, 7, 8];
        let c1 = make(&t1);
        let c2 = make(&t2);

        // Save first file to measure exact on-disk size
        let probe =
            KvDiskStore::new(tmp.path(), 64 * 1024 * 1024, "h".into(), &model.config).unwrap();
        probe.save("s1", &t1, &c1).unwrap();
        let s1_st = tmp
            .path()
            .join(format!("{}.safetensors", session_file_stem("s1")));
        let s1_meta = tmp
            .path()
            .join(format!("{}.meta.json", session_file_stem("s1")));
        let s2_st = tmp
            .path()
            .join(format!("{}.safetensors", session_file_stem("s2")));
        let pair_size = (std::fs::metadata(&s1_st).unwrap().len()
            + std::fs::metadata(&s1_meta).unwrap().len()) as usize;

        // Re-create store with budget fitting ONLY 1 pair
        let tight =
            KvDiskStore::new(tmp.path(), pair_size + 512, "h".into(), &model.config).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        tight.save("s2", &t2, &c2).unwrap();

        assert!(!s1_st.exists(), "oldest session should be pruned");
        assert!(s2_st.exists(), "newest session should remain");
    }

    #[test]
    fn disk_kv_handles_corrupt_meta_distinct_session_ids_and_weight_hash_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let store =
            KvDiskStore::new(tmp.path(), 64 * 1024 * 1024, "h".into(), &model.config).unwrap();

        let t1 = vec![1, 2, 3, 4];
        let mut c1 = model.make_cache();
        let _ = model
            .forward(&Array::from_slice(&[1i32, 2, 3, 4], &[1, 4]), &mut c1)
            .unwrap();

        // Distinct session IDs that previously collided (`a/b` vs `a_b`) and 300-char IDs work cleanly.
        store.save("a/b", &t1, &c1).unwrap();
        store.save("a_b", &t1, &c1).unwrap();
        let long_id = "x".repeat(300);
        store.save(&long_id, &t1, &c1).unwrap();
        assert_ne!(session_file_stem("a/b"), session_file_stem("a_b"));
        assert!(store.load(&long_id, &[1, 2, 3, 4, 5]).unwrap().is_some());

        // Truncated .meta.json returns Ok(None) and unlinks corrupt pair instead of erroring.
        let meta_path = tmp
            .path()
            .join(format!("{}.meta.json", session_file_stem("a/b")));
        std::fs::write(&meta_path, b"{truncated").unwrap();
        assert!(store.load("a/b", &[1, 2, 3, 4, 5]).unwrap().is_none());
        assert!(!meta_path.exists());

        // `compute_model_hash` detects single-shard `model.safetensors` changes.
        let mdir = tempfile::tempdir().unwrap();
        std::fs::write(mdir.path().join("config.json"), b"{}").unwrap();
        std::fs::write(
            mdir.path().join("model.safetensors"),
            b"\x02\0\0\0\0\0\0\0{}",
        )
        .unwrap();
        let h1 = KvDiskStore::compute_model_hash(mdir.path()).unwrap();
        std::fs::write(
            mdir.path().join("model.safetensors"),
            b"\x04\0\0\0\0\0\0\0{\"a\"}",
        )
        .unwrap();
        let h2 = KvDiskStore::compute_model_hash(mdir.path()).unwrap();
        assert_ne!(h1, h2);
    }
}
