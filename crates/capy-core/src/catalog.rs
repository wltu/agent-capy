use crate::config::{ModelPrice, ProviderKind, user_data_dir};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const CATALOG_CACHE_FILE: &str = "catalog.json";
pub const DEFAULT_CATALOG_TTL_SECS: u64 = 24 * 60 * 60;

/// Small offline fallback catalog of popular cloud models so pricing and
/// context windows work immediately on air-gapped or first-run machines.
const BUNDLED_MODELS_DEV_JSON: &str = r#"{
  "anthropic": {
    "models": {
      "claude-sonnet-4-6": {
        "name": "Claude Sonnet 4.6",
        "cost": { "input": 3.0, "output": 15.0 },
        "limit": { "context": 200000, "output": 64000 }
      },
      "claude-opus-4-6": {
        "name": "Claude Opus 4.6",
        "cost": { "input": 15.0, "output": 75.0 },
        "limit": { "context": 200000, "output": 32000 }
      },
      "claude-haiku-4-5": {
        "name": "Claude Haiku 4.5",
        "cost": { "input": 0.8, "output": 4.0 },
        "limit": { "context": 200000, "output": 8192 }
      },
      "claude-sonnet-4-5": {
        "name": "Claude Sonnet 4.5",
        "cost": { "input": 3.0, "output": 15.0 },
        "limit": { "context": 200000, "output": 64000 }
      }
    }
  },
  "openai": {
    "models": {
      "gpt-5": {
        "name": "GPT-5",
        "cost": { "input": 1.25, "output": 10.0 },
        "limit": { "context": 400000, "output": 128000 }
      },
      "gpt-5-mini": {
        "name": "GPT-5 mini",
        "cost": { "input": 0.25, "output": 2.0 },
        "limit": { "context": 400000, "output": 128000 }
      },
      "gpt-4.1": {
        "name": "GPT-4.1",
        "cost": { "input": 2.0, "output": 8.0 },
        "limit": { "context": 1047576, "output": 32768 }
      },
      "gpt-4o": {
        "name": "GPT-4o",
        "cost": { "input": 2.5, "output": 10.0 },
        "limit": { "context": 128000, "output": 16384 }
      },
      "o3": {
        "name": "o3",
        "cost": { "input": 2.0, "output": 8.0 },
        "limit": { "context": 200000, "output": 100000 }
      }
    }
  },
  "google": {
    "models": {
      "gemini-2.5-pro": {
        "name": "Gemini 2.5 Pro",
        "cost": { "input": 1.25, "output": 10.0 },
        "limit": { "context": 1048576, "output": 65536 }
      },
      "gemini-2.5-flash": {
        "name": "Gemini 2.5 Flash",
        "cost": { "input": 0.30, "output": 2.50 },
        "limit": { "context": 1048576, "output": 65536 }
      }
    }
  }
}"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogSource {
    Bundled,
    Cached,
    Live,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub provider: ProviderKind,
    pub id: String,
    pub name: String,
    pub context_window: Option<u32>,
    pub max_output: Option<u32>,
    pub price: Option<ModelPrice>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelCatalog {
    pub source: CatalogSource,
    pub fetched_at_unix: Option<u64>,
    pub models: Vec<CatalogModel>,
}

impl Default for ModelCatalog {
    fn default() -> Self {
        Self::bundled()
    }
}

impl ModelCatalog {
    pub fn bundled() -> Self {
        let models = parse_models_dev_json(BUNDLED_MODELS_DEV_JSON)
            .expect("bundled models.dev JSON snapshot must be valid");
        Self {
            source: CatalogSource::Bundled,
            fetched_at_unix: None,
            models,
        }
    }

    pub fn from_models_dev_json(
        raw: &str,
        source: CatalogSource,
        fetched_at_unix: Option<u64>,
    ) -> Result<Self, String> {
        let models = parse_models_dev_json(raw)?;
        if models.is_empty() {
            return Err("models.dev payload contained no supported provider models".into());
        }
        Ok(Self {
            source,
            fetched_at_unix,
            models,
        })
    }

    /// Loads the cached `models.dev` snapshot from `$XDG_DATA_HOME/capy/catalog.json`
    /// if present and valid, otherwise falls back to the compiled-in bundled snapshot.
    ///
    /// Caches the parsed catalog in-process keyed by `(path, mtime)` so repeated lookups
    /// during startup/UI commands avoid re-reading and re-parsing the multi-MB JSON file.
    pub fn load_best() -> Self {
        let Some(path) = catalog_cache_path() else {
            return Self::bundled();
        };
        Self::load_best_from_path(&path)
    }

    pub fn load_best_from_path(path: &Path) -> Self {
        use std::sync::{Mutex, OnceLock};

        #[derive(Clone, PartialEq, Eq)]
        struct FileStamp {
            mtime: Option<std::time::SystemTime>,
            len: u64,
            #[cfg(unix)]
            dev_ino: (u64, u64),
        }

        fn stat_file(path: &Path) -> Option<FileStamp> {
            let meta = fs::metadata(path).ok()?;
            #[cfg(unix)]
            let dev_ino = {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino())
            };
            Some(FileStamp {
                mtime: meta.modified().ok(),
                len: meta.len(),
                #[cfg(unix)]
                dev_ino,
            })
        }

        type CacheSlot = Option<(PathBuf, Option<FileStamp>, ModelCatalog)>;
        static CACHE: OnceLock<Mutex<CacheSlot>> = OnceLock::new();

        let cur_stamp = stat_file(path);
        let cache = CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cache.lock()
            && let Some((cached_path, cached_stamp, catalog)) = guard.as_ref()
            && cached_path == path
            && *cached_stamp == cur_stamp
        {
            return catalog.clone();
        }

        let (loaded, should_cache) = match fs::read_to_string(path) {
            Ok(raw) => {
                let fetched_at_unix = cur_stamp
                    .as_ref()
                    .and_then(|s| s.mtime)
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs());
                let cat = Self::from_models_dev_json(&raw, CatalogSource::Cached, fetched_at_unix)
                    .unwrap_or_default();
                (cat, true)
            }
            // Only cache a miss when the file truly does not exist; do not poison the cache
            // on transient EACCES/IO errors where metadata succeeded.
            Err(_) => (Self::bundled(), cur_stamp.is_none()),
        };
        if should_cache && let Ok(mut guard) = cache.lock() {
            *guard = Some((path.to_path_buf(), cur_stamp, loaded.clone()));
        }
        loaded
    }

    pub fn models_for(&self, provider: ProviderKind) -> Vec<&CatalogModel> {
        self.models
            .iter()
            .filter(|m| m.provider == provider)
            .collect()
    }

    /// Looks up a model entry: exact match first, then longest snapshot/tag prefix match
    /// (e.g. `claude-sonnet-4-6-20260101`, `gpt-4o-latest`, `gemini-2.5-pro@001`).
    pub fn find(&self, provider: ProviderKind, model: &str) -> Option<&CatalogModel> {
        let needle = model.trim();
        let needle = if provider == ProviderKind::Gemini {
            needle.strip_prefix("models/").unwrap_or(needle)
        } else {
            needle
        };
        if needle.is_empty() {
            return None;
        }
        if let Some(exact) = self
            .models
            .iter()
            .find(|m| m.provider == provider && m.id == needle)
        {
            return Some(exact);
        }
        self.models
            .iter()
            .filter(|m| {
                m.provider == provider
                    && !m.id.is_empty()
                    && needle
                        .strip_prefix(&m.id)
                        .is_some_and(is_snapshot_or_tag_suffix)
            })
            .max_by_key(|m| m.id.len())
    }

    pub fn price_for(&self, provider: ProviderKind, model: &str) -> Option<ModelPrice> {
        self.find(provider, model).and_then(|m| m.price)
    }

    pub fn context_window_for(&self, provider: ProviderKind, model: &str) -> Option<u32> {
        self.find(provider, model).and_then(|m| m.context_window)
    }

    pub fn age_label(&self) -> String {
        match (self.source, self.fetched_at_unix) {
            (CatalogSource::Bundled, _) => "bundled offline snapshot".into(),
            (CatalogSource::Live, _) => "just refreshed from models.dev".into(),
            (CatalogSource::Cached, Some(ts)) => {
                let now = now_unix_secs();
                let age = now.saturating_sub(ts);
                if age < 60 {
                    "cached <1m ago (models.dev)".into()
                } else if age < 3_600 {
                    format!("cached {}m ago (models.dev)", age / 60)
                } else if age < 86_400 {
                    format!("cached {}h ago (models.dev)", age / 3_600)
                } else {
                    format!("cached {}d ago (models.dev)", age / 86_400)
                }
            }
            (CatalogSource::Cached, None) => "cached (models.dev)".into(),
        }
    }
}

pub fn catalog_cache_path() -> Option<PathBuf> {
    user_data_dir().map(|dir| dir.join(CATALOG_CACHE_FILE))
}

pub fn is_cache_stale(ttl: Duration) -> bool {
    let Some(path) = catalog_cache_path() else {
        return false;
    };
    is_cache_stale_at(&path, ttl)
}

pub fn is_cache_stale_at(path: &Path, ttl: Duration) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return true;
    };
    let Ok(modified) = meta.modified() else {
        return true;
    };
    match SystemTime::now().duration_since(modified) {
        Ok(elapsed) => elapsed >= ttl,
        Err(_) => false,
    }
}

/// Validates a raw `models.dev/api.json` payload and writes it atomically to the cache path.
pub fn save_raw_cache(raw_json: &str) -> Result<ModelCatalog, String> {
    let catalog =
        ModelCatalog::from_models_dev_json(raw_json, CatalogSource::Live, Some(now_unix_secs()))?;
    if let Some(path) = catalog_cache_path() {
        save_raw_cache_to_path(&path, raw_json).map_err(|e| e.to_string())?;
    }
    Ok(catalog)
}

pub fn save_raw_cache_to_path(path: &Path, raw_json: &str) -> io::Result<()> {
    crate::write_file_atomic(path, raw_json.as_bytes(), false)
}

pub(crate) fn is_snapshot_or_tag_suffix(suffix: &str) -> bool {
    if suffix == "-latest" || suffix.starts_with('@') || suffix.starts_with(':') {
        return true;
    }
    suffix
        .strip_prefix('-')
        .and_then(|rest| rest.as_bytes().first())
        .is_some_and(u8::is_ascii_digit)
}

/// Parses `https://models.dev/api.json` into normalized `CatalogModel` entries for
/// providers supported by `capy`.
pub fn parse_models_dev_json(raw: &str) -> Result<Vec<CatalogModel>, String> {
    let root: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid models.dev JSON: {e}"))?;
    let Some(obj) = root.as_object() else {
        return Err("models.dev JSON root must be an object".into());
    };

    let mut out = Vec::new();
    for (slug, kind) in [
        ("anthropic", ProviderKind::Anthropic),
        ("openai", ProviderKind::OpenAi),
        ("google", ProviderKind::Gemini),
        ("ollama", ProviderKind::Ollama),
    ] {
        let Some(provider_val) = obj.get(slug) else {
            continue;
        };
        let Some(models_map) = provider_val.get("models").and_then(Value::as_object) else {
            continue;
        };
        for (id, entry) in models_map {
            let trimmed_id = id.trim();
            if trimmed_id.is_empty() {
                continue;
            }
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(trimmed_id)
                .to_string();

            let context_window = entry
                .get("limit")
                .and_then(|l| l.get("context"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v >= 1_024);

            let max_output = entry
                .get("limit")
                .and_then(|l| l.get("output"))
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0);

            let price = entry.get("cost").and_then(|c| {
                let input = c.get("input").and_then(Value::as_f64)?;
                let output = c.get("output").and_then(Value::as_f64)?;
                if input.is_finite() && input >= 0.0 && output.is_finite() && output >= 0.0 {
                    Some(ModelPrice {
                        input_per_million: input,
                        output_per_million: output,
                    })
                } else {
                    None
                }
            });

            out.push(CatalogModel {
                provider: kind,
                id: trimmed_id.to_string(),
                name,
                context_window,
                max_output,
                price,
            });
        }
    }

    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn bundled_catalog_parses_and_resolves_known_models() {
        let cat = ModelCatalog::bundled();
        assert!(!cat.models.is_empty());

        let sonnet = cat
            .find(ProviderKind::Anthropic, "claude-sonnet-4-6-20260101")
            .expect("prefix match for dated sonnet");
        assert_eq!(sonnet.id, "claude-sonnet-4-6");
        assert_eq!(sonnet.context_window, Some(200_000));
        assert_eq!(
            sonnet.price,
            Some(ModelPrice {
                input_per_million: 3.0,
                output_per_million: 15.0,
            })
        );

        let gemini = cat
            .find(ProviderKind::Gemini, "models/gemini-2.5-pro")
            .expect("strips models/ prefix for Gemini");
        assert_eq!(gemini.id, "gemini-2.5-pro");
        assert_eq!(gemini.context_window, Some(1_048_576));
    }

    #[test]
    fn parses_models_dev_payload_and_persists_cache() {
        let raw = r#"{
            "anthropic": {
                "id": "anthropic",
                "models": {
                    "claude-test": {
                        "name": "Claude Test",
                        "cost": { "input": 1.5, "output": 7.5 },
                        "limit": { "context": 128000, "output": 8192 }
                    }
                }
            },
            "unrelated_provider": {
                "models": { "ignored": { "name": "Ignored" } }
            }
        }"#;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("catalog.json");
        assert!(is_cache_stale_at(&path, Duration::from_secs(86_400)));

        save_raw_cache_to_path(&path, raw).unwrap();
        assert!(!is_cache_stale_at(&path, Duration::from_secs(86_400)));

        let loaded = ModelCatalog::load_best_from_path(&path);
        assert_eq!(loaded.source, CatalogSource::Cached);
        assert_eq!(loaded.models.len(), 1);
        assert_eq!(
            loaded.price_for(ProviderKind::Anthropic, "claude-test"),
            Some(ModelPrice {
                input_per_million: 1.5,
                output_per_million: 7.5,
            })
        );
    }

    #[test]
    fn corrupt_cache_falls_back_to_bundled() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("catalog.json");
        fs::write(&path, "{not valid json").unwrap();
        let loaded = ModelCatalog::load_best_from_path(&path);
        assert_eq!(loaded.source, CatalogSource::Bundled);
        assert!(loaded.price_for(ProviderKind::OpenAi, "gpt-4o").is_some());
    }

    #[test]
    fn prefix_lookup_only_matches_snapshot_or_tag_suffixes() {
        let catalog = ModelCatalog::bundled();
        // Snapshot date / -latest suffixes resolve to their base model.
        assert_eq!(
            catalog
                .find(ProviderKind::Anthropic, "claude-sonnet-4-6-20260101")
                .map(|m| m.id.as_str()),
            Some("claude-sonnet-4-6")
        );
        assert_eq!(
            catalog
                .find(ProviderKind::OpenAi, "gpt-4o-2024-08-06")
                .map(|m| m.id.as_str()),
            Some("gpt-4o")
        );
        // Distinct variants not in bundled catalog must NOT alias to cheaper/pricier base models.
        assert_eq!(catalog.find(ProviderKind::OpenAi, "o3-pro"), None);
        assert_eq!(catalog.find(ProviderKind::OpenAi, "gpt-4o-mini"), None);
        assert_eq!(catalog.find(ProviderKind::OpenAi, "gpt-5-nano"), None);
        assert_eq!(catalog.find(ProviderKind::OpenAi, "gpt-50"), None);
    }

    #[test]
    fn load_best_from_path_cache_reloads_on_same_tick_atomic_replace_and_permission_recovery() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("catalog.json");

        // Missing file -> bundled, then creating file reloads immediately.
        assert_eq!(
            ModelCatalog::load_best_from_path(&path).source,
            CatalogSource::Bundled
        );

        let v1 = r#"{"anthropic":{"models":{"claude-v1":{"name":"V1","cost":{"input":1.0,"output":2.0}}}}}"#;
        let v2 = r#"{"anthropic":{"models":{"claude-v2":{"name":"V2","cost":{"input":3.0,"output":4.0}}}}}"#;
        save_raw_cache_to_path(&path, v1).unwrap();
        let c1 = ModelCatalog::load_best_from_path(&path);
        assert!(c1.find(ProviderKind::Anthropic, "claude-v1").is_some());

        // Atomic replacement within the same mtime tick gets a new inode -> must reload.
        save_raw_cache_to_path(&path, v2).unwrap();
        let c2 = ModelCatalog::load_best_from_path(&path);
        assert!(c2.find(ProviderKind::Anthropic, "claude-v2").is_some());
        assert!(c2.find(ProviderKind::Anthropic, "claude-v1").is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perm_path = dir.path().join("perm_catalog.json");
            save_raw_cache_to_path(&perm_path, v1).unwrap();
            fs::set_permissions(&perm_path, fs::Permissions::from_mode(0o000)).unwrap();
            // Transient EACCES must fall back to bundled without poisoning the cache.
            if fs::read_to_string(&perm_path).is_err() {
                assert_eq!(
                    ModelCatalog::load_best_from_path(&perm_path).source,
                    CatalogSource::Bundled
                );
                fs::set_permissions(&perm_path, fs::Permissions::from_mode(0o644)).unwrap();
                let recovered = ModelCatalog::load_best_from_path(&perm_path);
                assert_eq!(recovered.source, CatalogSource::Cached);
                assert!(
                    recovered
                        .find(ProviderKind::Anthropic, "claude-v1")
                        .is_some()
                );
            } else {
                fs::set_permissions(&perm_path, fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
    }
}
